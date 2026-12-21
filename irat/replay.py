import time
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from irat import config as C
from irat import demo as D
from irat import geo

CLASS_ORDER = ("arterial", "sub_arterial", "other")
DRIVES = (C.DEMO_DRIVE,) + tuple(C.DEMO_EXTRA_DRIVES)
STRONG_BGR = (9, 83, 180)
WEAK_BGR = (128, 114, 107)
BAND_BGR = (136, 128, 120)


def k44_dir():
    return C.DEMO_DIR / "kaggle_44" / "phase8_44"


def data_files(drives=DRIVES):
    files = [C.DEMO_ROADS]
    for d in drives:
        files += [k44_dir() / f"frames_44_drive{d}.csv", k44_dir() / f"boxes_44_drive{d}.csv", C.DEMO_DIR / f"pvs{d}_track.csv.gz"]
    return files


def video_candidates(drive=C.DEMO_DRIVE):
    return [C.DEMO_DIR / "pvs" / f"drive_{drive}" / C.DEMO_VIDEO_NAME, C.PVS_RAW / str(drive) / C.DEMO_VIDEO_NAME]


def video_path(drive=C.DEMO_DRIVE):
    for p in video_candidates(drive):
        if p.exists():
            return p
    return None


def shown_path(p):
    return str(p.relative_to(C.ROOT)) if C.ROOT in p.parents else str(p)


def missing_inputs(drives=DRIVES):
    gone = [p for p in data_files(drives) if not p.exists() or (p.suffix == ".csv" and p.stat().st_size < 100)]
    out = [shown_path(p) for p in gone]
    if video_path(drives[0]) is None:
        out.append(shown_path(video_candidates(drives[0])[0]))
    return out


def load_drive(d):
    k = k44_dir()
    return pd.read_csv(k / f"frames_44_drive{d}.csv"), pd.read_csv(k / f"boxes_44_drive{d}.csv"), pd.read_csv(C.DEMO_DIR / f"pvs{d}_track.csv.gz")


def process_drive(d, fr, bx, fx):
    shift = C.PVS_SHIFT_S[d]
    frames = D.pothole_frames(fr, bx, C.YOLO_CONF)
    tracks = D.run_tracker(frames, C.YOLO_CONF, C.DEMO_TRACK_MAX_LOST, C.DEMO_TRACK_INSIDE)
    table = D.track_table(tracks, fr["frame"], fr["t"], d)
    placed = D.place_tracks(table, fx, shift, C.DEMO_GPS_MAX_GAP_S)
    sensor = fr["t"].to_numpy(dtype=float) + shift
    lat, lon, inside, gap, ok = D.interpolate_track(fx["fix_s"], fx["lat"], fx["lon"], sensor, C.DEMO_GPS_MAX_GAP_S)
    cells = np.full(len(placed), None, dtype=object)
    if placed["in_span"].any():
        cells[placed["in_span"].to_numpy()] = geo.hex_cells(placed.loc[placed["in_span"], "lat"], placed.loc[placed["in_span"], "lon"], C.H3_RESOLUTION)
    placed["cell"] = cells
    pos = pd.DataFrame({"frame": fr["frame"], "video_s": fr["t"], "sensor_s": sensor, "lat": lat, "lon": lon, "in_span": inside, "gps_ok": ok})
    first, last = float(sensor[inside].min()), float(sensor[inside].max())
    plat, plon = D.drive_polyline(fx, first, last)
    pla, plo, pln = D.cut_pieces(plat, plon, C.SIM_STEP_M)
    km = D.cell_km(pla, plo, pln, C.H3_RESOLUTION)
    return dict(drive=d, shift=shift, tracks=placed, positions=pos, km=km, pieces=(pla, plo, pln), polyline_km=D.track_length_km(plat, plon),
                window=(first, last), fixes=fx)


def frame_index_at(frame_s, t):
    frame_s = np.asarray(frame_s, dtype=float)
    if len(frame_s) == 0:
        raise ValueError("no frame times")
    return int(np.clip(np.searchsorted(frame_s, t, side="right") - 1, 0, len(frame_s) - 1))


def video_time(elapsed_s, speed, end_s):
    if speed <= 0:
        raise ValueError("speed must be positive")
    return float(min(max(elapsed_s, 0.0) * speed, end_s))


def band_rows(height):
    lo, hi = int(height * C.DEMO_CROP[0]), int(height * C.DEMO_CROP[1])
    if hi <= lo:
        raise ValueError(f"picture height {height} is too small for the crop")
    return lo, hi


def boxes_by_frame(boxes):
    pot = boxes[boxes["cls"] == "pothole"]
    out = {}
    for f, c, x1, y1, x2, y2 in zip(pot["frame"], pot["conf"], pot["x1"], pot["y1"], pot["x2"], pot["y2"]):
        out.setdefault(int(f), []).append((float(c), float(x1), float(y1), float(x2), float(y2)))
    return out


def draw_boxes(img, boxes, y0, y1, scale=1.0):
    import cv2
    out = img.copy()
    cv2.rectangle(out, (0, y0), (out.shape[1] - 1, y1), BAND_BGR, 1)
    for conf, x1, y1_, x2, y2 in sorted(boxes):
        strong = conf >= C.YOLO_CONF
        cv2.rectangle(out, (int(round(x1)), int(round(y1_)) + y0), (int(round(x2)), int(round(y2)) + y0), STRONG_BGR if strong else WEAK_BGR, 3 if strong else 1)
    if scale != 1.0:
        out = cv2.resize(out, (int(out.shape[1] * scale), int(out.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return out


class FrameReader:
    def __init__(self, path):
        import cv2
        self.cv2 = cv2
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise ValueError(f"cannot open {self.path}")
        self.pos = 0
        self.last = None
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def read_to(self, idx):
        if idx == self.pos - 1 and self.last is not None:
            return self.last
        if idx < self.pos:
            self.cap.release()
            self.cap = self.cv2.VideoCapture(self.path)
            self.pos = 0
        while self.pos < idx:
            if not self.cap.grab():
                return None
            self.pos += 1
        ok, img = self.cap.read()
        if not ok:
            return None
        self.pos += 1
        self.last = img
        return img

    def close(self):
        self.cap.release()


def video_problems(reader, frames):
    out = []
    if reader.n != len(frames):
        out.append(f"the video has {reader.n} frames, the frame table {len(frames)}")
    wanted_w = int(frames["band_w"].iloc[0]) if "band_w" in frames.columns else reader.w
    if reader.w != wanted_w:
        out.append(f"the video is {reader.w} px wide, the saved boxes use {wanted_w}")
    lo, hi = band_rows(reader.h)
    if "band_h" in frames.columns and hi - lo != int(frames["band_h"].iloc[0]):
        out.append(f"the road band is {hi - lo} rows here, {int(frames['band_h'].iloc[0])} in the saved boxes")
    return out


class Replay:
    def __init__(self, runs, roads, drive=C.DEMO_DRIVE, frames=None, boxes=None):
        self.runs = runs
        self.drive = drive
        self.frames = frames
        self.frame_s = frames["t"].to_numpy(dtype=float) if frames is not None else runs[drive]["positions"]["video_s"].to_numpy(dtype=float)
        self.end_s = float(self.frame_s[-1])
        self.by_frame = boxes_by_frame(boxes) if boxes is not None else {}
        self.cells = sorted(set().union(*[set(r["km"].index) for r in runs.values()]))
        self.all_tracks = pd.concat([r["tracks"] for r in runs.values()], ignore_index=True)
        road_cells = geo.hex_cells(roads["lat"], roads["lon"], C.H3_RESOLUTION)
        dl = np.concatenate([r["pieces"][0] for r in runs.values()])
        dn = np.concatenate([r["pieces"][1] for r in runs.values()])
        rc = D.main_road_class(roads["lat"].to_numpy(), roads["lon"].to_numpy(), roads["length_m"].to_numpy(), roads["road_class"].to_numpy(),
                               dl, dn, road_cells, C.TIER4_SNAP_MAX_M, CLASS_ORDER)
        self.road_class = rc[rc.index.isin(self.cells)]
        centres = [h3.cell_to_latlng(c) for c in self.cells]
        self.cell_xy = pd.DataFrame({"cell": self.cells, "lat": [c[0] for c in centres], "lon": [c[1] for c in centres]})

    @classmethod
    def load(cls, drives=DRIVES):
        runs, first = {}, None
        for d in drives:
            fr, bx, fx = load_drive(d)
            runs[d] = process_drive(d, fr, bx, fx)
            if first is None:
                first = (fr, bx)
        roads = pd.read_csv(C.DEMO_ROADS)
        return cls(runs, roads, drive=drives[0], frames=first[0], boxes=first[1])

    def km_until(self, d, sensor_s):
        r = self.runs[d]
        first, last = r["window"]
        if sensor_s >= last:
            return r["km"]
        if sensor_s <= first:
            return pd.Series(dtype=float)
        lat, lon = D.drive_polyline(r["fixes"], first, float(sensor_s))
        pla, plo, pln = D.cut_pieces(lat, lon, C.SIM_STEP_M)
        if len(pln) == 0:
            return pd.Series(dtype=float)
        return D.cell_km(pla, plo, pln, C.H3_RESOLUTION)

    def boxes_at(self, frame):
        return self.by_frame.get(int(frame), [])

    def position_at(self, frame):
        p = self.runs[self.drive]["positions"].iloc[int(frame)]
        return float(p["lat"]), float(p["lon"]), bool(p["in_span"])

    def state(self, t):
        d = self.drive
        r = self.runs[d]
        t = float(min(max(t, 0.0), self.end_s))
        sensor = t + r["shift"]
        km = self.km_until(d, sensor)
        tr = r["tracks"]
        shown = tr[tr["t1"] <= t]
        post, _ = D.run_map(self.cells, [(f"d{d}", km, set(shown["cell"].dropna()))], C.SIM_DETECT_PER_PASS, C.SIM_FA_PER_KM, C.MAP_PRIOR,
                            C.MAP_Q_FLOOR, C.MAP_ODDS_CLIP)
        p = pd.Series(post[f"d{d}"].to_numpy(), index=self.cells)
        flagged = [c for c in self.cells if p[c] >= C.MATCH_FA_THRESHOLD]
        prio = D.priority_table(self.cells, p, shown, self.road_class, C.DEMO_S_GRADE, C.MATCH_FA_THRESHOLD)
        rep, info = D.repair_list(prio, C.BUDGET_CENTRAL, C.DEMO_COST_RS, C.CREW_CENTRAL, C.CPSAT_TIME_S)
        return dict(t=t, sensor_s=sensor, post=p, flagged=flagged, tracks=shown, priority=prio, repairs=rep, info=info,
                    km_so_far=float(km.sum()) if len(km) else 0.0)

    def final(self):
        passes = [(f"d{d}", r["km"], set(r["tracks"]["cell"].dropna())) for d, r in self.runs.items()]
        post, n_pass = D.run_map(self.cells, passes, C.SIM_DETECT_PER_PASS, C.SIM_FA_PER_KM, C.MAP_PRIOR, C.MAP_Q_FLOOR, C.MAP_ODDS_CLIP)
        last = post[f"d{list(self.runs)[-1]}"]
        flagged = [c for c in self.cells if last[c] >= C.MATCH_FA_THRESHOLD]
        prio = D.priority_table(self.cells, last, self.all_tracks, self.road_class, C.DEMO_S_GRADE, C.MATCH_FA_THRESHOLD)
        rep, info = D.repair_list(prio, C.BUDGET_CENTRAL, C.DEMO_COST_RS, C.CREW_CENTRAL, C.CPSAT_TIME_S)
        rows = self.cell_xy.set_index("cell").copy()
        for d, r in self.runs.items():
            rows[f"km_d{d}"] = r["km"].reindex(self.cells).fillna(0.0)
            rows[f"tracks_d{d}"] = r["tracks"].dropna(subset=["cell"]).groupby("cell").size().reindex(self.cells).fillna(0).astype(int)
            rows[f"post_after_d{d}"] = post[f"d{d}"]
        rows["passes"] = n_pass
        rows["flagged"] = [c in set(flagged) for c in self.cells]
        rows["road_class"] = [self.road_class.get(c, "none") for c in self.cells]
        return dict(post=post, flagged=flagged, cells=rows.reset_index(), priority=prio, repairs=rep, info=info, tracks=self.all_tracks)


def play(rep, reader, speed, show_fps=C.DEMO_SHOW_FPS, refresh_s=C.DEMO_REFRESH_S, clock=time.perf_counter, sleep=time.sleep):
    if speed <= 0 or show_fps <= 0 or refresh_s <= 0:
        raise ValueError("speed, show_fps and refresh_s must be positive")
    y0, y1 = band_rows(reader.h)
    start = clock()
    shown, last_k, done = -1, -1, False
    while not done:
        tick = clock()
        t = video_time(tick - start, speed, rep.end_s)
        idx = frame_index_at(rep.frame_s, t)
        done = t >= rep.end_s
        event = dict(t=t, frame=idx, image=None, state=None, done=done, position=None)
        if idx != shown:
            img = reader.read_to(idx)
            if img is not None:
                event["image"] = draw_boxes(img, rep.boxes_at(idx), y0, y1, C.DEMO_DISPLAY_W / reader.w)
            event["position"] = rep.position_at(idx)
            shown = idx
        k = int(t // refresh_s)
        if k != last_k or done:
            event["state"] = rep.state(t)
            last_k = k
        yield event
        if not done:
            sleep(max(0.0, 1.0 / show_fps - (clock() - tick)))


def differs_from_saved(final, saved_dir=None):
    saved = Path(saved_dir) if saved_dir is not None else C.DEMO_RESULTS_45
    out = []
    for name in ("tracks", "cells", "priority", "repairs"):
        path = saved / f"{name}.csv"
        if not path.exists():
            out.append(f"{name}.csv is missing")
            continue
        want = pd.read_csv(path)
        got = final[name].reset_index(drop=True)
        if list(got.columns) != list(want.columns):
            out.append(f"{name}: columns differ")
            continue
        try:
            pd.testing.assert_frame_equal(got, want, check_dtype=False, rtol=1e-9, atol=1e-12)
        except AssertionError as e:
            out.append(f"{name}: " + str(e).splitlines()[0])
    return out

# ---------------------------------------------------------------------------
# IRAT major project | Phase 4 (simulator and map), step 0 | Tier 1 -> Tier 2 | script 06f
#
# WHAT IT DOES
#   Makes eye-check sheets for the only 3 tracks that script 12 found on the
#   good-road candidate sessions (88: tracks 5 and 7; 92: track 11; 100 has none).
#   They decide the false alarm rate per km used by the Phase 4 map (script 16).
#   1. Each video is downloaded by Google Drive id (gdown), read IN ORDER with its
#      stored frame times (never seek) and turned upright as in 06d/11. Only a
#      downloaded copy is deleted afterwards (/kaggle/input is read-only).
#   2. For each track: tiles every 0.25 s from 1.5 s before the track to 1.0 s
#      after it (context), plus EVERY frame of the track with its YOLO11s box
#      drawn (boxes copied from detections_11.csv, conf >= 0.30). Road band 38% to
#      83% of the height, as in 06c/06d/11. 6 tiles per sheet.
#   3. Checks: every box frame found at its stored time (within 0.025 s), frame
#      times never go backwards, frames 2160 x 3840 after turning.
#   Video frames are not cleared for print (RoadSens-4M videos have no stated
#   licence): the sheets are for the eye check only.
#
# DECISION RULE (fixed 16 Dec 2026, before the sheets were seen)
#   Each track gets one verdict in data/reference/goodroad_track_checks.csv:
#     false  = the box is on something the pothole rule (plan.md, rules 1-9) does
#              not count: patch, crack with no hole, manhole, speed bump, shadow,
#              road marking, puddle on unbroken road, vehicle, kerb, dirt;
#     sure   = a real pothole by the rule (then it is not a false alarm);
#     unsure = cannot tell (blur, water, distance).
#   Script 16 counts "false" as false alarms; "unsure" is reported both ways.
#
# HOW TO RUN (Kaggle)
#   New notebook, accelerator None (CPU only), Internet on. No inputs, except
#   when Google Drive refuses a video: upload it as a private dataset file named
#   <session>.mp4 (e.g. 88.mp4) and add it. Save Version > Save & Run All.
#   Estimate 5 to 10 min [Assumed: 2 downloads of about 1 to 2 GB, 3,500 frames read].
#
# EXPECTED
#   2 videos read, 3 tracks, 11 box frames found (88-5: 3, 88-7: 2, 92-11: 6),
#   0 frame times going backwards, then ALL CHECKS PASSED.
#   Output: /kaggle/working/phase4_06f/ (goodroad_sheets.zip, tracks_06f.csv,
#   summary_06f.json). Download the zip to data\processed\roadsens4m_check\06f\.
#
# PASTE BACK
#   Everything from "SUMMARY" to the end. Then open the sheets (or send them)
#   and fill one verdict per track.
# ---------------------------------------------------------------------------
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

# ---------------- settings (environment variables are only for testing) ----------------
TESTING = os.environ.get("IRAT_TEST") == "1"
WORK = Path(os.environ.get("IRAT_WORK", "/kaggle/working"))
TMP = Path(os.environ.get("IRAT_TMP", "/tmp/irat"))
VIDEO_DIR = os.environ.get("IRAT_VIDEO_DIR")
INPUT = Path(os.environ.get("IRAT_INPUT", "/kaggle/input"))
OUT = WORK / "phase4_06f"

ROAD_TOP, ROAD_BOTTOM = 0.38, 0.83          # road band, as in 06c, 06d, 11
SIDE_FRACTION = 0.15                        # as in 06d
STEP_S = 0.25                               # context tiles, 4 per second
BEFORE_S, AFTER_S = 1.5, 1.0                # context around each track [Assumed]
TIME_TOL_S = 0.025                          # box frame time vs stored time (under one frame at 30 fps)
TILE_W, COLUMNS, ROWS = 640, 2, 3
EXPECT_W, EXPECT_H = 2160, 3840
MIN_MB = 200
VERDICTS = ("false", "sure", "unsure")

DRIVE_ID = {88: "1QjGxlgIVwW3tevJUZj-larH7OjwmFliq", 92: "1YjjHosPv9Z3VLCx7OA8xt651cFWMEUq3"}
# Boxes behind the 3 tracks [Measured: data/processed/roadsens4m_check/11/phase3_11/detections_11.csv,
# conf >= 0.30; tracks from results/phase3_12_tracks/tracks_12.csv]. Band pixels (band 2160 x 1728).
# (session, track, frame, t, conf, x1, y1, x2, y2)
BOXES = [
    (88, 5, 2161, 72.016, 0.3110, 1304.0, 903.9, 1470.8, 1018.9),
    (88, 5, 2162, 72.050, 0.4421, 1312.9, 917.6, 1471.9, 1026.1),
    (88, 5, 2164, 72.116, 0.3506, 1326.2, 917.6, 1505.5, 1045.6),
    (88, 7, 2465, 82.147, 0.3965, 0.0, 1013.9, 242.4, 1203.1),
    (88, 7, 2466, 82.181, 0.3485, 0.0, 1016.3, 232.4, 1208.2),
    (92, 11, 899, 29.959, 0.4685, 1018.9, 1042.4, 1418.2, 1202.7),
    (92, 11, 900, 29.992, 0.4192, 1010.9, 1050.8, 1437.9, 1230.6),
    (92, 11, 901, 30.025, 0.5590, 1007.5, 1091.4, 1455.9, 1263.5),
    (92, 11, 902, 30.059, 0.5085, 1004.3, 1109.8, 1459.9, 1292.9),
    (92, 11, 903, 30.092, 0.5830, 994.4, 1121.8, 1471.5, 1326.3),
    (92, 11, 904, 30.125, 0.5543, 973.4, 1130.2, 1487.1, 1355.5),
]
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


# ---------------- pure functions (tested in tests/test_goodroad_tracks.py) ----------------
def tracks_from_boxes(boxes):
    """{(session, track): {"t0", "t1", "frames": {frame: box_row}}} from the BOXES rows."""
    out = {}
    for b in boxes:
        k = (b[0], b[1])
        e = out.setdefault(k, {"t0": b[3], "t1": b[3], "frames": {}})
        e["t0"], e["t1"] = min(e["t0"], b[3]), max(e["t1"], b[3])
        if b[2] in e["frames"]:
            raise ValueError(f"frame {b[2]} twice in track {k}")
        e["frames"][b[2]] = b
    return out


def window(t0, t1, before=BEFORE_S, after=AFTER_S):
    """Seconds to read for one track; never before 0."""
    if t1 < t0:
        raise ValueError("track ends before it starts")
    return max(0.0, t0 - before), t1 + after


def context_slot(t, start, end, step=STEP_S):
    """Index of the quarter second that frame time t falls in, or None outside [start, end)."""
    if t < start - 1e-9 or t >= end - 1e-9:
        return None
    return int((t - start + 1e-9) // step)


def scale_box(box, band_w, tile_w=TILE_W):
    """Band-pixel box (x1, y1, x2, y2) -> tile pixels (integers)."""
    if band_w <= 0:
        raise ValueError("band width must be positive")
    f = tile_w / band_w
    return tuple(int(round(v * f)) for v in box)


def turn_for(width, height, left_mean, right_mean):
    """As in 06d and 11: 'none' for portrait; a sideways frame turns its brighter side (sky) to the top."""
    if height >= width:
        return "none"
    if left_mean == right_mean:
        raise ValueError("cannot tell which side is the sky")
    return "cw" if left_mean > right_mean else "ccw"


def road_rows(h, top=ROAD_TOP, bottom=ROAD_BOTTOM):
    if not 0 <= top < bottom <= 1:
        raise ValueError("road band must satisfy 0 <= top < bottom <= 1")
    return int(round(h * top)), int(round(h * bottom))


# ---------------- video ----------------
def upright(frame, turn):
    import cv2
    if turn == "none":
        return frame
    return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE if turn == "cw" else cv2.ROTATE_90_COUNTERCLOCKWISE)


def get_video(session):
    if VIDEO_DIR:
        return Path(VIDEO_DIR) / f"{session}.mp4", "testing"
    if INPUT.exists():
        for dp, _, fs in os.walk(INPUT, followlinks=True):
            if f"{session}.mp4" in fs:
                return Path(dp) / f"{session}.mp4", "Kaggle input"
    TMP.mkdir(parents=True, exist_ok=True)
    path = TMP / f"{session}.mp4"
    try:
        import gdown
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
        import gdown
    print(f"downloading session {session} video from Google Drive ...")
    try:
        gdown.download(id=DRIVE_ID[session], output=str(path), quiet=True)
    except Exception as e:
        print(f"gdown failed: {type(e).__name__}: {str(e)[:300]}")
    mb = path.stat().st_size / 1e6 if path.exists() else 0
    if mb < MIN_MB:
        return None, f"download failed ({mb:.1f} MB on disk)"
    return path, "Google Drive (gdown)"


def delete_if_downloaded(video, source):
    """Delete only a copy this script downloaded; attached datasets are read-only."""
    if source == "Google Drive (gdown)":
        video.unlink(missing_ok=True)


def make_tile(band, label, box=None, colour=(0, 0, 255)):
    import cv2
    h, w = band.shape[:2]
    th = max(1, round(h * TILE_W / w))
    tile = cv2.resize(band, (TILE_W, th), interpolation=cv2.INTER_AREA)
    if box is not None:
        x1, y1, x2, y2 = scale_box(box, w)
        cv2.rectangle(tile, (x1, y1), (x2, y2), colour, 2)
    cv2.rectangle(tile, (0, 0), (TILE_W, 30), (0, 0, 0), -1)
    cv2.putText(tile, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    return tile


def make_sheet(tiles, title, path):
    import cv2
    import numpy as np
    th = tiles[0].shape[0]
    imgs = [cv2.resize(i, (TILE_W, th)) if i.shape[0] != th else i for i in tiles]
    while len(imgs) % COLUMNS:
        imgs.append(np.zeros_like(imgs[0]))
    rows = [np.hstack(imgs[r:r + COLUMNS]) for r in range(0, len(imgs), COLUMNS)]
    head = np.zeros((40, rows[0].shape[1], 3), np.uint8)
    cv2.putText(head, title, (6, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([head] + rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def read_session(session, video, tracks):
    """Read in order; returns {track: [(t, tile, is_box)]} and reading info."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    info = dict(opened=cap.isOpened(), read=0, backwards=0, bad_frames=0, found={})
    out = {k: [] for k in tracks}
    if not info["opened"]:
        return out, info
    wins = {k: window(v["t0"], v["t1"]) for k, v in tracks.items()}
    seen = {k: set() for k in tracks}
    stop = max(b for _, b in wins.values())
    n, last = 0, -1.0
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if t < last:
            info["backwards"] += 1
        last = t
        if t >= stop:
            break
        jobs = []
        for k, (a, b) in wins.items():
            box = tracks[k]["frames"].get(n)
            slot = context_slot(t, a, b)
            if box is not None:
                jobs.append((k, box))
            elif slot is not None and slot not in seen[k]:
                seen[k].add(slot)
                jobs.append((k, None))
        if jobs:
            ok, frame = cap.retrieve()
            if not ok:
                info["bad_frames"] += 1
            else:
                if "turn" not in info:
                    w = frame.shape[1]
                    s = max(1, int(w * SIDE_FRACTION))
                    info["turn"] = turn_for(w, frame.shape[0], float(frame[:, :s].mean()), float(frame[:, -s:].mean()))
                frame = upright(frame, info["turn"])
                info.setdefault("shape", [frame.shape[1], frame.shape[0]])
                y0, y1 = road_rows(frame.shape[0])
                band = frame[y0:y1]
                for k, box in jobs:
                    if box is not None:
                        info["found"][(k, n)] = abs(t - box[3])
                        label = f"s{session} T{k[1]} BOX conf {box[4]:.2f}  video {t:7.3f} s"
                        out[k].append((t, make_tile(band, label, box[5:9]), True))
                    else:
                        out[k].append((t, make_tile(band, f"s{session} T{k[1]} context  video {t:7.3f} s"), False))
        n += 1
    info["read"] = n
    cap.release()
    return out, info


# ---------------- main ----------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sheets = OUT / "sheets"
    sheets.mkdir(exist_ok=True)
    import cv2
    tracks = tracks_from_boxes(BOXES)
    check(len(tracks) == 3 and len(BOXES) == 11, f"{len(tracks)} tracks, {len(BOXES)} boxes (3 and 11 expected)")
    rows, n_sheets = [], 0
    for session in sorted({k[0] for k in tracks}):
        mine = {k: v for k, v in tracks.items() if k[0] == session}
        video, source = get_video(session)
        if video is None:
            check(False, f"session {session}: video {source}")
            continue
        tiles, info = read_session(session, video, mine)
        delete_if_downloaded(video, source)
        shape = tuple(info.get("shape", (0, 0)))
        print(f"session {session}: {source}, turned {info.get('turn', '-')}, used {shape[0]} x {shape[1]}, "
              f"{info['read']} frames read")
        check(info["opened"], f"session {session}: OpenCV opened the video")
        check(TESTING or shape == (EXPECT_W, EXPECT_H), f"session {session}: frames {shape[0]} x {shape[1]}")
        check(info["backwards"] == 0, f"session {session}: {info['backwards']} frame times going backwards")
        check(info["bad_frames"] == 0, f"session {session}: {info['bad_frames']} bad frames")
        for k, v in mine.items():
            found = {f: d for (kk, f), d in info["found"].items() if kk == k}
            worst = max(found.values(), default=99.0)
            check(len(found) == len(v["frames"]) and worst <= TIME_TOL_S,
                  f"track {session}-{k[1]}: {len(found)} of {len(v['frames'])} box frames found, "
                  f"largest time gap {worst:.3f} s (limit {TIME_TOL_S})")
            ts = sorted(tiles[k], key=lambda x: x[0])
            for i in range(0, len(ts), COLUMNS * ROWS):
                part = [x[1] for x in ts[i:i + COLUMNS * ROWS]]
                j = i // (COLUMNS * ROWS) + 1
                make_sheet(part, f"session {session} track {k[1]}  sheet {j}  red box = YOLO11s track", sheets / f"s{session}_t{k[1]}_{j:02d}.jpg")
                n_sheets += 1
            rows.append(dict(session=session, track=k[1], t0=v["t0"], t1=v["t1"], box_frames=len(v["frames"]),
                             found=len(found), tiles=len(ts), verdict="", what=""))
    import csv
    with open(OUT / "tracks_06f.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["session", "track", "t0", "t1", "box_frames", "found", "tiles", "verdict", "what"])
        wr.writeheader()
        wr.writerows(rows)
    z = OUT / "goodroad_sheets.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zf:
        for p in sorted(sheets.glob("*.jpg")):
            zf.write(p, p.name)
        zf.write(OUT / "tracks_06f.csv", "tracks_06f.csv")
    shutil.rmtree(sheets)
    (OUT / "summary_06f.json").write_text(json.dumps(dict(tracks=rows, sheets=n_sheets, opencv=cv2.__version__,
                                                          problems=problems, rule="see DECISION RULE in the script header",
                                                          labels="frame times and boxes Measured; context window Assumed"), indent=2))
    print("\nSUMMARY (06f)  [RoadSens-4M; video frames not cleared for print]")
    for r in rows:
        print(f"session {r['session']} track {r['track']}: {r['t0']:.3f}-{r['t1']:.3f} s, "
              f"{r['found']}/{r['box_frames']} box frames, {r['tiles']} tiles")
    print(f"sheets {n_sheets} in {z.name}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

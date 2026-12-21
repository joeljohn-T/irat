import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

EARTH_R_M = 6371008.8
SURFACES = ("asphalt", "cobblestone", "dirt")
SURFACE_COLUMNS = ("asphalt_road", "cobblestone_road", "dirt_road")
QUALITIES = ("good", "regular", "bad")
QUALITY_COLUMNS = ("good_road_left", "regular_road_left", "bad_road_left")
BUMPS = ("none", "asphalt", "cobblestone")
BUMP_COLUMNS = ("no_speed_bump", "speed_bump_asphalt", "speed_bump_cobblestone")
GPS_COLUMNS = ["timestamp", "timestamp_gps", "latitude", "longitude", "speed"]


def drive_dir(raw_root, drive):
    return Path(raw_root) / f"drive {drive}"


def extract_member(zip_path, member, dest):
    zip_path, dest = Path(zip_path), Path(dest)
    with zipfile.ZipFile(zip_path) as z:
        info = z.getinfo(member)
        if dest.exists() and dest.stat().st_size == info.file_size:
            return dest, False
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with z.open(info) as src, open(tmp, "wb") as out:
            shutil.copyfileobj(src, out, 1 << 20)
    tmp.replace(dest)
    return dest, True


def one_hot_choice(frame, columns, names):
    m = frame[list(columns)].to_numpy()
    total = m.sum(axis=1)
    pick = np.asarray(names, dtype=object)[m.argmax(axis=1)]
    return pick, total


def decode_labels(labels):
    surface, s_total = one_hot_choice(labels, SURFACE_COLUMNS, SURFACES)
    quality, q_total = one_hot_choice(labels, QUALITY_COLUMNS, QUALITIES)
    bumps = labels[["speed_bump_asphalt", "speed_bump_cobblestone"]].to_numpy()
    any_bump = bumps.sum(axis=1) > 0
    bump = np.where(any_bump, np.asarray(["asphalt", "cobblestone"], dtype=object)[bumps.argmax(axis=1)], "none").astype(object)
    none_flag = labels["no_speed_bump"].to_numpy() == 1
    conflict = int((any_bump & none_flag).sum())
    paved_ok = bool(((labels["asphalt_road"] + labels["cobblestone_road"]) == labels["paved_road"]).all()) and bool((labels["dirt_road"] == labels["unpaved_road"]).all())
    flags = dict(surface_one_per_row=bool((s_total == 1).all()), quality_one_per_row=bool((q_total == 1).all()),
                 bump_one_type_at_most=bool((bumps.sum(axis=1) <= 1).all()), bump_or_none_in_every_row=bool((any_bump | none_flag).all()),
                 paved_consistent=paved_ok)
    return pd.DataFrame({"surface": surface, "quality": quality, "bump": bump}), flags, dict(bump_and_none_rows=conflict)


def gps_fixes(gps):
    t0 = float(gps["timestamp"].iloc[0])
    fixes = gps.drop_duplicates("timestamp_gps", keep="first")
    out = pd.DataFrame({
        "fix_s": fixes["timestamp_gps"].to_numpy() - t0,
        "lat": fixes["latitude"].to_numpy(), "lon": fixes["longitude"].to_numpy(),
        "row": fixes.index.to_numpy()})
    return out.sort_values("fix_s").reset_index(drop=True), t0


def interpolate_track(fix_s, fix_lat, fix_lon, t, max_gap_s):
    fix_s = np.asarray(fix_s, dtype=float)
    t = np.asarray(t, dtype=float)
    if len(fix_s) < 2:
        raise ValueError("need at least two GPS fixes")
    if not (np.diff(fix_s) > 0).all():
        raise ValueError("GPS fix times must increase")
    inside = (t >= fix_s[0]) & (t <= fix_s[-1])
    lat = np.where(inside, np.interp(t, fix_s, fix_lat), np.nan)
    lon = np.where(inside, np.interp(t, fix_s, fix_lon), np.nan)
    hi = np.clip(np.searchsorted(fix_s, t, side="left"), 1, len(fix_s) - 1)
    gap = np.where(inside, fix_s[hi] - fix_s[hi - 1], np.nan)
    ok = inside & (gap <= max_gap_s)
    return lat, lon, inside, gap, ok


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(np.asarray(lon2) - np.asarray(lon1)) / 2) ** 2
    return 2 * EARTH_R_M * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def track_length_km(lat, lon):
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    if len(lat) < 2:
        return 0.0
    return float(haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:]).sum() / 1000.0)


def local_xy_m(lat, lon, lat0, lon0):
    x = np.radians(np.asarray(lon) - lon0) * np.cos(np.radians(lat0)) * EARTH_R_M
    y = np.radians(np.asarray(lat) - lat0) * EARTH_R_M
    return np.column_stack([x, y])


def densify(xy, step_m):
    xy = np.asarray(xy, dtype=float)
    if len(xy) < 2:
        return xy
    out = [xy[:1]]
    for a, b in zip(xy[:-1], xy[1:]):
        d = float(np.hypot(*(b - a)))
        n = max(int(np.ceil(d / step_m)), 1)
        f = (np.arange(1, n + 1) / n)[:, None]
        out.append(a + (b - a) * f)
    return np.vstack(out)


def nearest_distance_m(points_xy, line_xy, step_m=5.0):
    line = densify(line_xy, step_m)
    points = np.asarray(points_xy, dtype=float)
    best = np.full(len(points), np.inf)
    for i in range(0, len(points), 500):
        block = points[i:i + 500]
        d = np.hypot(block[:, None, 0] - line[None, :, 0], block[:, None, 1] - line[None, :, 1])
        best[i:i + 500] = d.min(axis=1)
    return best


def route_share(track_lat, track_lon, ref_lat, ref_lon, within_m):
    lat0, lon0 = float(np.mean(ref_lat)), float(np.mean(ref_lon))
    d = nearest_distance_m(local_xy_m(track_lat, track_lon, lat0, lon0), local_xy_m(ref_lat, ref_lon, lat0, lon0))
    return float((d <= within_m).mean()), float(np.median(d))


def read_frame_times(cap, pos_msec_prop, limit=None):
    times = []
    while cap.grab():
        times.append(cap.get(pos_msec_prop) / 1000.0)
        if limit is not None and len(times) >= limit:
            break
    return np.asarray(times, dtype=float)


def only_member(zip_path, suffix):
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(suffix.lower()) and not n.endswith("/")]
    if len(names) != 1:
        raise ValueError(f"expected one {suffix} file in {Path(zip_path).name}, found {len(names)}")
    return names[0]


def read_times_and_frames(cap, pos_msec_prop, wanted):
    wanted = {int(i) for i in wanted}
    times, frames = [], {}
    while cap.grab():
        times.append(cap.get(pos_msec_prop) / 1000.0)
        i = len(times) - 1
        if i in wanted:
            ok, img = cap.retrieve()
            if ok:
                frames[i] = img
    return np.asarray(times, dtype=float), frames


def sample_indices(n_frames, fractions):
    if n_frames < 1:
        return []
    return sorted({min(int(n_frames * f), n_frames - 1) for f in fractions})


def white_share(img, level=240):
    a = np.asarray(img)
    if a.ndim == 2:
        return float((a >= level).mean())
    return float((a >= level).all(axis=2).mean())


def pyav_frame_times(video_path):
    try:
        import av
    except ImportError:
        return None
    vals = []
    try:
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            base = float(stream.time_base)
            for packet in container.demux(stream):
                if packet.pts is not None:
                    vals.append(packet.pts * base)
    except Exception:
        return None
    return np.sort(np.asarray(vals, dtype=float)) if vals else None


def ffprobe_frame_times(video_path):
    exe = shutil.which("ffprobe")
    if exe is None:
        return pyav_frame_times(video_path)
    cmd = [exe, "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(video_path)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return pyav_frame_times(video_path)
    vals = [float(x.split(",")[0]) for x in res.stdout.split() if x.strip() and x.split(",")[0] not in ("N/A", "")]
    return np.sort(np.asarray(vals, dtype=float))


def compare_frame_times(cv_times, probe_times, tol_s):
    if probe_times is None or len(probe_times) != len(cv_times):
        return None
    shift = float(np.median(probe_times - cv_times))
    return float(np.abs(probe_times - cv_times - shift).max()), shift


def frame_table(video_s, shift_s, row_s, row_speed, fix_table, labels, max_gap_s):
    video_s = np.asarray(video_s, dtype=float)
    sensor_s = video_s + shift_s
    row_s = np.asarray(row_s, dtype=float)
    in_rows = (sensor_s >= row_s[0]) & (sensor_s <= row_s[-1])
    hi = np.clip(np.searchsorted(row_s, sensor_s), 1, len(row_s) - 1)
    near = np.where(np.abs(row_s[hi] - sensor_s) < np.abs(row_s[hi - 1] - sensor_s), hi, hi - 1)
    lat, lon, in_span, gap, gps_ok = interpolate_track(fix_table["fix_s"], fix_table["lat"], fix_table["lon"], sensor_s, max_gap_s)
    speed = np.where(in_rows, np.interp(sensor_s, row_s, np.asarray(row_speed, dtype=float)), np.nan)
    out = pd.DataFrame({"frame": np.arange(len(video_s)), "video_s": video_s, "sensor_s": sensor_s, "lat": lat, "lon": lon,
                        "speed_ms": speed, "in_span": in_span & in_rows, "gps_gap_s": gap, "gps_ok": gps_ok & in_rows})
    for col in ("surface", "quality", "bump"):
        vals = labels[col].to_numpy(dtype=object)[near]
        out[col] = np.where(in_rows, vals, None)
    return out


def span_edges(in_span):
    a = np.asarray(in_span, dtype=bool)
    if not a.any():
        return len(a), 0, 0
    first = int(np.argmax(a))
    last = len(a) - 1 - int(np.argmax(a[::-1]))
    return first, len(a) - 1 - last, int((~a[first:last + 1]).sum())


def speed_ratio(fixes, gps_speed_at_fixes):
    d = haversine_m(fixes["lat"].to_numpy()[:-1], fixes["lon"].to_numpy()[:-1], fixes["lat"].to_numpy()[1:], fixes["lon"].to_numpy()[1:])
    dt = np.diff(fixes["fix_s"].to_numpy())
    v = d / dt
    ref = np.asarray(gps_speed_at_fixes, dtype=float)[1:]
    keep = (ref > 1.0) & (dt <= 1.5)
    if not keep.any():
        return float("nan")
    return float(np.median(v[keep] / ref[keep]))


def sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))


def pothole_frames(frames, boxes, conf):
    p = boxes[(boxes["cls"] == "pothole") & (boxes["conf"] >= conf)]
    by = {}
    for f, x1, y1, x2, y2, c in zip(p["frame"], p["x1"], p["y1"], p["x2"], p["y2"], p["conf"]):
        by.setdefault(int(f), []).append(((float(x1), float(y1), float(x2), float(y2)), float(c)))
    return [(int(f), float(t), by.get(int(f), [])) for f, t in zip(frames["frame"], frames["t"])]


def run_tracker(frames, conf, max_lost, inside_frac):
    from irat import tracking as tk
    kept = [(f, t, tk.drop_inside(d, inside_frac)) for f, t, d in frames]
    return tk.bytetrack(kept, high=conf, low=conf, max_lost=max_lost)


def track_table(tracks, frame_no, frame_s, drive):
    frame_no = np.asarray(frame_no, dtype=int)
    frame_s = np.asarray(frame_s, dtype=float)
    cols = ["drive", "track", "frame0", "frame1", "t0", "t1", "hits", "max_conf", "x1", "y1", "x2", "y2"]
    rows = []
    for tr in tracks:
        ends = []
        for t in (tr["t0"], tr["t1"]):
            i = int(np.searchsorted(frame_s, t))
            if i >= len(frame_s) or frame_s[i] != t:
                raise ValueError(f"track {tr['id']} has a time that is not a frame time: {t}")
            ends.append(i)
        x1, y1, x2, y2 = tr["boxes"][-1]
        rows.append([drive, int(tr["id"]), int(frame_no[ends[0]]), int(frame_no[ends[1]]), float(tr["t0"]), float(tr["t1"]),
                     int(tr["frames"]), float(tr["max_score"]), x1, y1, x2, y2])
    return pd.DataFrame(rows, columns=cols)


def place_tracks(table, fixes, shift_s, max_gap_s):
    out = table.copy()
    sensor = out["t1"].to_numpy(dtype=float) + shift_s
    lat, lon, inside, gap, ok = interpolate_track(fixes["fix_s"], fixes["lat"], fixes["lon"], sensor, max_gap_s)
    out["sensor_s"] = sensor
    out["lat"], out["lon"] = lat, lon
    out["in_span"], out["gps_gap_s"], out["gps_ok"] = inside, gap, ok
    out["surface"] = fixes["surface"].to_numpy(dtype=object)[nearest_index(fixes["fix_s"], sensor)] if len(out) else pd.Series(dtype=object)
    return out


def nearest_index(sorted_x, x):
    sorted_x = np.asarray(sorted_x, dtype=float)
    x = np.asarray(x, dtype=float)
    if len(sorted_x) == 0:
        raise ValueError("need at least one value to be nearest to")
    if len(sorted_x) == 1:
        return np.zeros(len(x), dtype=int)
    hi = np.clip(np.searchsorted(sorted_x, x), 1, len(sorted_x) - 1)
    return np.where(np.abs(sorted_x[hi] - x) < np.abs(sorted_x[hi - 1] - x), hi, hi - 1)


def rate_by_part(frame_s, parts):
    t = np.asarray(frame_s, dtype=float)
    if parts < 1 or len(t) < 2 or t[-1] <= t[0]:
        raise ValueError("need at least two increasing frame times and one part")
    edges = np.linspace(t[0], t[-1], parts + 1)
    return np.histogram(t, bins=edges)[0] / np.diff(edges)


def drive_polyline(fixes, first_s, last_s):
    fs = fixes["fix_s"].to_numpy(dtype=float)
    if not (fs[0] <= first_s <= last_s <= fs[-1]):
        raise ValueError("the drive window must lie inside the GPS span")
    ts = np.r_[first_s, fs[(fs > first_s) & (fs < last_s)], last_s]
    return np.interp(ts, fs, fixes["lat"].to_numpy(dtype=float)), np.interp(ts, fs, fixes["lon"].to_numpy(dtype=float))


def cut_pieces(lat, lon, step_m):
    from irat import geo
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    empty = (np.zeros(0), np.zeros(0), np.zeros(0))
    if len(lat) < 2:
        return empty
    seg = haversine_m(lat[:-1], lon[:-1], lat[1:], lon[1:])
    n = geo.n_pieces(seg, step_m)
    la, lo, ln = [], [], []
    for i in range(len(seg)):
        if n[i] == 0:
            continue
        f = (np.arange(n[i]) + 0.5) / n[i]
        la.append(lat[i] + (lat[i + 1] - lat[i]) * f)
        lo.append(lon[i] + (lon[i + 1] - lon[i]) * f)
        ln.append(np.full(n[i], seg[i] / n[i]))
    if not la:
        return empty
    return np.concatenate(la), np.concatenate(lo), np.concatenate(ln)


def cell_km(lat, lon, length_m, res):
    from irat import geo
    cells = geo.hex_cells(lat, lon, res)
    return pd.Series(np.asarray(length_m, dtype=float) / 1000.0).groupby(np.asarray(cells, dtype=object)).sum().astype(float)


def false_alarm_q(km, fa_per_km, q_floor):
    km = np.asarray(km, dtype=float)
    return np.clip(1.0 - np.exp(-fa_per_km * np.clip(km, 0.0, None)), q_floor, 1.0 - 1e-6)


def pass_update(logit, km, seen, d, fa_per_km, q_floor, odds_clip):
    if not 0 < d < 1:
        raise ValueError("d must be between 0 and 1")
    logit = np.asarray(logit, dtype=float)
    km = np.asarray(km, dtype=float)
    seen = np.asarray(seen, dtype=bool)
    driven = km > 0
    q = false_alarm_q(km, fa_per_km, q_floor)
    step = np.where(seen, np.log(d / q), np.log((1.0 - d) / (1.0 - q)))
    lim = np.log(odds_clip)
    return np.where(driven, np.clip(logit + step, -lim, lim), logit)


def posterior_of(logit):
    return 1.0 / (1.0 + np.exp(-np.asarray(logit, dtype=float)))


def run_map(cells, passes, d, fa_per_km, prior, q_floor, odds_clip):
    if not 0 < prior < 1:
        raise ValueError("prior must be between 0 and 1")
    cells = np.asarray(list(cells), dtype=object)
    logit = np.full(len(cells), np.log(prior / (1.0 - prior)))
    post, n_pass = {}, np.zeros(len(cells), dtype=int)
    for name, km, seen in passes:
        k = km.reindex(cells).fillna(0.0).to_numpy(dtype=float)
        s = np.isin(cells, list(seen)) & (k > 0)
        logit = pass_update(logit, k, s, d, fa_per_km, q_floor, odds_clip)
        n_pass += (k > 0).astype(int)
        post[name] = posterior_of(logit)
    return pd.DataFrame(post, index=cells), n_pass


def main_road_class(road_lat, road_lon, road_len, road_class, drive_lat, drive_lon, road_cells, max_dist_m, order):
    from scipy.spatial import cKDTree
    if len(road_lat) == 0 or len(drive_lat) == 0:
        return pd.Series(dtype=object)
    lat0, lon0 = float(np.mean(drive_lat)), float(np.mean(drive_lon))
    drive_xy = local_xy_m(drive_lat, drive_lon, lat0, lon0)
    dist, _ = cKDTree(drive_xy).query(local_xy_m(road_lat, road_lon, lat0, lon0))
    keep = dist <= max_dist_m
    frame = pd.DataFrame({"cell": np.asarray(road_cells, dtype=object)[keep], "cls": np.asarray(road_class, dtype=object)[keep],
                          "len": np.asarray(road_len, dtype=float)[keep]})
    if frame.empty:
        return pd.Series(dtype=object)
    tot = frame.groupby(["cell", "cls"])["len"].sum().reset_index()
    tot["rank"] = tot["cls"].map({c: i for i, c in enumerate(order)})
    tot = tot.sort_values(["cell", "len", "rank"], ascending=[True, False, True])
    return tot.drop_duplicates("cell").set_index("cell")["cls"]


def priority_table(cells, post, tracks, road_class, s_grade, threshold):
    from irat import ahp
    from irat import config as C
    cols = ["cell", "tracks", "potholes", "surface", "road_class", "road_matched", "severity_grade", "S", "T", "C", "score", "band"]
    flagged = [c for c in cells if post[c] >= threshold]
    if not flagged:
        return pd.DataFrame(columns=cols)
    per = tracks.dropna(subset=["cell"]).groupby("cell")
    n_tr = per.size()
    n_pot = tracks.dropna(subset=["cell"]).groupby(["cell", "drive"]).size().groupby("cell").max()
    surf = per["surface"].agg(lambda s: s.value_counts().sort_index().idxmax())
    matched = [c in road_class.index for c in flagged]
    cls = [road_class[c] if m else "other" for c, m in zip(flagged, matched)]
    zones = pd.DataFrame({"avg_severity": [s_grade] * len(flagged), "traffic_density": [C.TIER4_ROAD_VALUE[k] for k in cls],
                          "zone_confidence": [float(post[c]) for c in flagged]})
    x = ahp.criteria(zones)
    score = x @ np.asarray(C.AHP_WEIGHTS, dtype=float)
    out = pd.DataFrame({"cell": flagged, "tracks": [int(n_tr.get(c, 0)) for c in flagged],
                        "potholes": [int(n_pot.get(c, 0)) for c in flagged], "surface": [surf.get(c, "") for c in flagged],
                        "road_class": cls, "road_matched": matched, "severity_grade": s_grade, "S": x[:, 0], "T": x[:, 1], "C": x[:, 2],
                        "score": score, "band": [ahp.label(v) for v in score]})
    return out.sort_values(["score", "cell"], ascending=[False, True]).reset_index(drop=True)


def repair_list(priority, share, cost_rs, cap, time_s):
    from irat import schedule as S
    n = len(priority)
    if n == 0:
        return priority.assign(cost_rs=[], selected=[]), dict(budget=0, total_cost=0, spent=0, status="EMPTY", objective=0, ranked_objective=0, greedy_objective=0)
    cost = S.to_int_costs(priority["potholes"].to_numpy(dtype=float) * cost_rs)
    score = S.to_int_scores(priority["score"].to_numpy(dtype=float))
    ids = priority["cell"].to_numpy(dtype=object)
    total = int(cost.sum())
    budget = S.budget_from_share(total, share)
    sel, info = S.cpsat_solve(score, cost, budget, cap, time_s=time_s)
    ranked = S.ranked_list(score, cost, ids, budget, cap)
    greedy = S.greedy_ratio(score, cost, ids, budget, cap)
    out = priority.assign(cost_rs=cost, selected=sel)
    info = dict(info, budget=int(budget), total_cost=total, spent=int(cost[sel].sum()),
                ranked_objective=int(score[ranked].sum()), greedy_objective=int(score[greedy].sum()),
                ranked_spent=int(cost[ranked].sum()), greedy_spent=int(cost[greedy].sum()))
    return out, info

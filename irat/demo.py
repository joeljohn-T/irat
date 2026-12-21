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

import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

TESTING = os.environ.get("IRAT_TEST") == "1"
WORK = Path(os.environ.get("IRAT_WORK", "/kaggle/working"))
TMP = Path(os.environ.get("IRAT_TMP", "/tmp/irat"))
VIDEO_DIR = os.environ.get("IRAT_VIDEO_DIR")
INPUT = Path(os.environ.get("IRAT_INPUT", "/kaggle/input"))
OUT = WORK / "random_54"

TOTAL_S = 720.0
FIRST_LENGTH_S = 60.0
LENGTH_STEP_S = 5.0
WINDOW_S = 30.0
GAP_S = 5.0
END_MARGIN_S = 1.0
GRID_S = 0.5
CONTEXT_S = 3.0
SEED = 42
RESERVED = [94, 98]
SIDE_FRACTION = 0.15
ROAD_TOP, ROAD_BOTTOM = 0.38, 0.83
STEP_S = 0.25
TILE_W, COLUMNS, ROWS = 640, 2, 3
EXPECT_W, EXPECT_H = 2160, 3840
LENGTH_TOLERANCE_S = 3.0
MIN_MB = 200

SESSION_LENGTH = {88: 148.6, 89: 244.0, 91: 199.4, 92: 111.5, 93: 164.9, 95: 259.9, 96: 100.8, 100: 187.6, 102: 238.4, 103: 132.3}
TAKEN = {89: [(114.5, 174.5)], 91: [(139.0, 199.0)], 95: [(30.5, 90.5)], 96: [(0.0, 60.0)], 100: [(36.5, 96.5)], 102: [(124.0, 184.0)], 103: [(72.0, 132.0)]}
DRIVE_ID = {88: "1QjGxlgIVwW3tevJUZj-larH7OjwmFliq", 89: "1Lkj66X1OJafV7RLXc5sJuh8IhhKOV5r8", 91: "1I24cFOnSFLy80GKoC_fwPkzm8EU3rQA3",
            92: "1YjjHosPv9Z3VLCx7OA8xt651cFWMEUq3", 93: "1iwRboI6NxJWXyct0fdFcUcojouddp7Jj", 95: "1BwuV4D54VZ5ZueBWZktiGKVo8XNHLZkm",
            96: "1_OyRC4PdNx5x_aT8EooxPJXcfJ38VCNX", 100: "1AzlZL04jkHa59iSXX35yArbkDk8qgvjl", 102: "1AqDkaVHaZNPESzmi5krE3h9hGxUVSFK5",
            103: "1pJ5df6DOzDvBahvz-0_bS-gColVG0ZPA"}
VIDEO_END = {88: 148.298, 89: 243.743, 91: 199.087, 92: 111.174, 93: 164.595, 95: 259.672, 96: 100.511, 100: 187.323, 102: 238.045, 103: 132.002}
CLIPS = [
    ("R01", 88, "random", 10.0, 40.0),
    ("R02", 88, "random", 80.0, 110.0),
    ("R03", 88, "random", 115.0, 145.0),
    ("R04", 89, "random", 1.5, 31.5),
    ("R05", 89, "random", 36.5, 66.5),
    ("R06", 89, "random", 71.5, 101.5),
    ("R07", 89, "random", 181.0, 211.0),
    ("R08", 91, "random", 17.5, 47.5),
    ("R09", 92, "random", 3.5, 33.5),
    ("R10", 92, "random", 38.5, 68.5),
    ("R11", 92, "random", 73.5, 103.5),
    ("R12", 93, "random", 7.0, 37.0),
    ("R13", 93, "random", 42.0, 72.0),
    ("R14", 93, "random", 77.0, 107.0),
    ("R15", 93, "random", 112.0, 142.0),
    ("R16", 95, "random", 134.5, 164.5),
    ("R17", 95, "random", 169.5, 199.5),
    ("R18", 96, "random", 65.5, 95.5),
    ("R19", 100, "random", 120.0, 150.0),
    ("R20", 100, "random", 155.0, 185.0),
    ("R21", 102, "random", 13.5, 43.5),
    ("R22", 102, "random", 190.0, 220.0),
    ("R23", 103, "random", 0.0, 30.0),
    ("R24", 103, "random", 35.0, 65.0),
]
RUN_SESSIONS = [int(x) for x in os.environ.get("IRAT_SESSIONS", "88,89,91,92,93,95,96,100,102,103").split(",")]
KNOWN_TURN = {88: "none", 89: "cw", 91: "cw", 92: "none", 93: "none", 95: "cw", 96: "none", 100: "cw", 102: "none", 103: "none"}
LABEL_FIELDS = ["clip", "session", "pothole_id", "first_s", "last_s", "place", "water", "sure", "note"]
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def slot_times(start, end, step=STEP_S):
    if step <= 0 or end <= start:
        raise ValueError("bad clip or step")
    n = int(math.ceil((end - start) / step - 1e-9))
    return [round(start + i * step, 3) for i in range(n)]


def slot_of(t, start, end, step=STEP_S):
    if t < start - 1e-9 or t >= end - 1e-9:
        return None
    return int((t - start + 1e-9) // step)


def turn_for(width, height, left_mean, right_mean):
    if height >= width:
        return "none"
    if left_mean == right_mean:
        raise ValueError("cannot tell which side is the sky")
    return "cw" if left_mean > right_mean else "ccw"


def upright(frame, turn):
    import cv2
    if turn == "none":
        return frame
    return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE if turn == "cw" else cv2.ROTATE_90_COUNTERCLOCKWISE)


def road_rows(h, top=ROAD_TOP, bottom=ROAD_BOTTOM):
    if not 0 <= top < bottom <= 1:
        raise ValueError("road band must satisfy 0 <= top < bottom <= 1")
    return int(round(h * top)), int(round(h * bottom))


def sheet_groups(n_tiles, per_sheet=COLUMNS * ROWS):
    if per_sheet < 1:
        raise ValueError("per_sheet must be at least 1")
    return [(i, min(i + per_sheet, n_tiles)) for i in range(0, n_tiles, per_sheet)]


def clips_by_session(clips):
    out = {}
    for c in clips:
        out.setdefault(c[1], []).append(c)
    return {s: sorted(v, key=lambda c: c[3]) for s, v in sorted(out.items())}


def free_pieces(lengths, taken, gap=GAP_S, end_margin=END_MARGIN_S):
    out = []
    for s in sorted(lengths):
        start = 0.0
        for a, b in sorted(taken.get(s, [])):
            if a - gap > start:
                out.append((s, start, a - gap))
            start = max(start, b + gap)
        if lengths[s] - end_margin > start:
            out.append((s, start, round(lengths[s] - end_margin, 3)))
    return out


def places_in(seconds, length, gap=GAP_S):
    if length <= 0 or gap < 0:
        raise ValueError("length must be positive and gap not negative")
    return max(0, int(math.floor((seconds + gap) / (length + gap) + 1e-9)))


def longest_length(pieces, first=FIRST_LENGTH_S, step=LENGTH_STEP_S):
    sessions = {s for s, _, _ in pieces}
    length = first
    while length > 0:
        if {s for s, a, b in pieces if places_in(b - a, length)} == sessions:
            return length
        length -= step
    raise ValueError("no length fits every drive")


def lay_places(pieces, length, rng, gap=GAP_S, grid=GRID_S):
    out = []
    for s, a, b in pieces:
        n = places_in(b - a, length, gap)
        if not n:
            continue
        spare = (b - a) - (n * length + (n - 1) * gap)
        start = a + rng.randint(0, int(math.floor(spare / grid + 1e-9))) * grid
        out += [(s, round(start + i * (length + gap), 3), round(start + i * (length + gap) + length, 3)) for i in range(n)]
    return out


def draw_windows(lengths=None, taken=None, total=TOTAL_S, seed=SEED):
    pieces = free_pieces(SESSION_LENGTH if lengths is None else lengths, TAKEN if taken is None else taken)
    length = longest_length(pieces)
    n = int(round(total / length))
    rng = random.Random(seed)
    places = lay_places(pieces, length, rng)
    if n > len(places):
        raise ValueError(f"{n} windows wanted, {len(places)} places")
    return [(f"R{i:02d}", s, "random", a, b) for i, (s, a, b) in enumerate(sorted(rng.sample(places, n)), 1)]


def longer(start, end, video_end, extra=CONTEXT_S, step=STEP_S):
    if not 0 <= start < end <= video_end or extra < 0:
        raise ValueError("window must lie inside the video")
    first = max(0.0, start - extra)
    last = min(end + extra, first + math.floor((video_end - first) / step + 1e-9) * step)
    return round(first, 3), round(last, 3)


def in_window(t, start, end):
    return start - 1e-9 <= t < end - 1e-9


def mark_tile(tile, text, context):
    import cv2
    out = tile.copy()
    cv2.rectangle(out, (0, 0), (TILE_W, 30), (0, 0, 160) if context else (0, 0, 0), -1)
    cv2.putText(out, text + ("  CONTEXT" if context else ""), (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    if context:
        cv2.rectangle(out, (2, 32), (TILE_W - 3, out.shape[0] - 3), (0, 0, 255), 5)
    return out


def failed_help(sessions):
    lines = ["", f"MISSING VIDEOS: {sessions}. Do this:"]
    lines.append(f'1. In this cell find the line that starts with  RUN_SESSIONS =  and replace that whole line by:  RUN_SESSIONS = {sessions}')
    lines.append("2. Save Version > Save & Run All. Google Drive often works on a second try.")
    lines.append("3. If it fails again, open each link in a browser and download the video:")
    lines += [f"   session {s}: https://drive.google.com/file/d/{DRIVE_ID[s]}/view   rename the file to  {s}.mp4" for s in sessions]
    lines.append("4. kaggle.com > Create > New Dataset, drop the renamed file(s) in, keep Visibility on Private, Create.")
    lines.append("5. In this notebook: Add Input > Your Datasets > pick it, keep the line from step 1, then Save Version > Save & Run All.")
    return "\n".join(lines)


def check_windows(clips, lengths, taken, drive_ids, gap=GAP_S, reserved=RESERVED):
    bad = []
    if len({c[0] for c in clips}) != len(clips):
        bad.append("window names repeat")
    for name, s, _, a, b in clips:
        if s in reserved:
            bad.append(f"{name}: session {s} is reserved")
        if s not in drive_ids:
            bad.append(f"{name}: no Drive id for session {s}")
        if not 0 <= a < b <= lengths.get(s, -1):
            bad.append(f"{name}: {a}-{b} s is outside session {s}")
        if any(a < y + gap - 1e-9 and b > x - gap + 1e-9 for x, y in taken.get(s, [])):
            bad.append(f"{name}: closer than {gap} s to an earlier clip")
    for cs in clips_by_session(clips).values():
        for c1, c2 in zip(cs, cs[1:]):
            if c2[3] < c1[4] + gap - 1e-9:
                bad.append(f"{c1[0]} and {c2[0]} are closer than {gap} s")
    return bad


def write_csv(path, rows, fields=None):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        fields = fields or (list(rows[0]) if rows else [])
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)


def get_video(session):
    if VIDEO_DIR:
        return Path(VIDEO_DIR) / f"{session}.mp4", "testing"
    have = [p for p in (Path(dp) / f for dp, _, fs in os.walk(INPUT, followlinks=True) for f in fs)
            if p.name == f"{session}.mp4"] if INPUT.exists() else []
    if have:
        return have[0], "Kaggle input"
    TMP.mkdir(parents=True, exist_ok=True)
    path = TMP / f"{session}.mp4"
    try:
        import gdown
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
        import gdown
    print(f"downloading session {session} video from Google Drive ...")
    t = time.time()
    try:
        gdown.download(id=DRIVE_ID[session], output=str(path), quiet=True)
    except Exception as e:
        print(f"gdown failed: {type(e).__name__}: {str(e)[:300]}")
    mb = path.stat().st_size / 1e6 if path.exists() else 0
    if mb < MIN_MB:
        return None, f"download failed ({mb:.1f} MB on disk)"
    print(f"downloaded {mb:.0f} MB in {time.time() - t:.0f} s")
    return path, "Google Drive (gdown)"


def make_tile(band, label):
    import cv2
    h, w = band.shape[:2]
    th = max(1, round(h * TILE_W / w))
    tile = cv2.resize(band, (TILE_W, th), interpolation=cv2.INTER_AREA)
    cv2.rectangle(tile, (0, 0), (TILE_W, 30), (0, 0, 0), -1)
    cv2.putText(tile, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    for x in (TILE_W // 3, 2 * TILE_W // 3):
        cv2.line(tile, (x, th - 14), (x, th - 1), (0, 255, 255), 2)
    return tile


def make_sheet(tiles, title, path):
    import cv2
    import numpy as np
    th = tiles[0].shape[0]
    imgs = [cv2.resize(i, (TILE_W, th)) if i.shape[0] != th else i for i in tiles]
    while len(imgs) % COLUMNS:
        imgs.append(np.zeros_like(imgs[0]))
    rows = [np.hstack(imgs[r:r + COLUMNS]) for r in range(0, len(imgs), COLUMNS)]
    sep = lambda r: np.vstack([r, np.full((4, r.shape[1], 3), 80, np.uint8)])
    head = np.zeros((40, rows[0].shape[1], 3), np.uint8)
    cv2.putText(head, title, (6, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([head] + [sep(r) for r in rows]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def read_session(session, video, clips):
    import cv2
    cap = cv2.VideoCapture(str(video))
    info = dict(opened=cap.isOpened(), read=0, backwards=0, bad_frames=0, last_t=-1.0)
    tiles = {c[0]: {} for c in clips}
    times = {c[0]: [] for c in clips}
    if not info["opened"]:
        return tiles, times, info
    info.update(fps=cap.get(cv2.CAP_PROP_FPS), frames_header=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    stop = max(c[4] for c in clips)
    n, last, t0 = 0, -1.0, time.time()
    while True:
        if not cap.grab():
            info["ended"] = True
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if t < last:
            info["backwards"] += 1
        last = t
        if t >= stop:
            break
        inside = [(c, slot_of(t, c[3], c[4])) for c in clips]
        inside = [(c, s) for c, s in inside if s is not None]
        if inside:
            for c, s in inside:
                times[c[0]].append((n, round(t, 3)))
            need = [(c, s) for c, s in inside if s not in tiles[c[0]]]
            if need:
                ok, frame = cap.retrieve()
                if not ok:
                    info["bad_frames"] += 1
                else:
                    if "turn" not in info:
                        w = frame.shape[1]
                        k = max(1, int(w * SIDE_FRACTION))
                        info["turn"] = turn_for(w, frame.shape[0], float(frame[:, :k].mean()), float(frame[:, -k:].mean()))
                        info["decoded"] = [frame.shape[1], frame.shape[0]]
                    frame = upright(frame, info["turn"])
                    info.setdefault("shape", list(frame.shape))
                    y0, y1 = road_rows(frame.shape[0])
                    band = frame[y0:y1]
                    for c, s in need:
                        label = f"{c[0]} s{session}  clip {t - c[3]:6.2f} s  video {t:7.2f} s"
                        tiles[c[0]][s] = (round(t, 3), make_tile(band, label))
                    del frame, band
        n += 1
        if n % 2000 == 0:
            print(f"  {n} frames, video time {t:.0f} s, {time.time() - t0:.0f} s so far")
    info.update(read=n, last_t=round(last, 3), wall_s=round(time.time() - t0, 1))
    cap.release()
    return tiles, times, info


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sheets_dir = OUT / "sheets"
    sheets_dir.mkdir(exist_ok=True)
    import cv2
    print(f"opencv {cv2.__version__}")
    bad = check_windows(CLIPS, SESSION_LENGTH, TAKEN, DRIVE_ID)
    check(not bad, f"window list: {len(CLIPS)} windows, {len({c[1] for c in CLIPS})} sessions" + ("" if not bad else " - " + "; ".join(bad)))
    check(TESTING or draw_windows() == CLIPS, "window list equals the seeded draw")
    stretches = {c[0]: longer(c[3], c[4], VIDEO_END[c[1]]) for c in CLIPS}

    clip_rows, frame_rows, session_rows, missing = [], [], [], []
    t_all = time.time()
    run = {s: cs for s, cs in clips_by_session(CLIPS).items() if s in RUN_SESSIONS}
    check(sorted(run) == sorted(RUN_SESSIONS), f"sessions to run: {sorted(run)}")
    for session, cs in run.items():
        print(f"\nsession {session}: windows {', '.join(c[0] for c in cs)}")
        video, source = get_video(session)
        if video is None:
            check(False, f"session {session}: video {source}")
            missing.append(session)
            for c in cs:
                clip_rows.append(dict(clip=c[0], session=session, use=c[2], start_s=c[3], end_s=c[4], status=source))
            continue
        mb = video.stat().st_size / 1e6
        tiles, times, info = read_session(session, video, [(*c[:3], *stretches[c[0]]) for c in cs])
        if source.startswith("Google Drive"):
            video.unlink(missing_ok=True)
        dur = info.get("frames_header", 0) / info["fps"] if info.get("fps") else 0.0
        shape = info.get("shape", [0, 0, 0])
        dec = info.get("decoded", [0, 0])
        turn = info.get("turn", "-")
        print(f"  {source}: {mb:.0f} MB, header {info.get('fps', 0):.2f} fps, {info.get('frames_header', 0)} frames (about {dur:.1f} s), decoded {dec[0]} x {dec[1]}, turned {turn}, used {shape[1]} x {shape[0]}, {info['read']} frames read in {info.get('wall_s', 0):.0f} s")
        check(info["opened"], f"session {session}: OpenCV opened the video")
        check(TESTING or (shape[1], shape[0]) == (EXPECT_W, EXPECT_H), f"session {session}: frames are {shape[1]} x {shape[0]} (portrait {EXPECT_W} x {EXPECT_H} expected)")
        check(TESTING or turn == KNOWN_TURN.get(session, turn) and turn in ("none", "cw"), f"session {session}: turn {turn}, as in script 11")
        check(info["backwards"] == 0, f"session {session}: {info['backwards']} frame times going backwards")
        check(info["bad_frames"] == 0, f"session {session}: {info['bad_frames']} frames that would not decode")
        gap = dur - SESSION_LENGTH[session]
        check(TESTING or abs(gap) <= LENGTH_TOLERANCE_S, f"session {session}: video {dur:.1f} s vs sensors {SESSION_LENGTH[session]:.1f} s (difference {gap:+.1f} s, limit {LENGTH_TOLERANCE_S:.0f} s)")
        session_rows.append(dict(session=session, source=source, mb=round(mb), fps_header=round(info.get("fps", 0), 3), frames_header=info.get("frames_header", 0), video_s_header=round(dur, 2),
                                 sensor_s=SESSION_LENGTH[session], frames_read=info["read"], last_t=info["last_t"], backwards=info["backwards"], bad_frames=info["bad_frames"],
                                 decoded_w=dec[0], decoded_h=dec[1], turn=turn, width=shape[1], height=shape[0], read_s=info.get("wall_s", 0)))
        for name, _, use, a, b in cs:
            lo, hi = stretches[name]
            want = slot_times(lo, hi)
            got = tiles[name]
            fr = times[name]
            max_gap = max((y[1] - x[1] for x, y in zip(fr, fr[1:])), default=0.0)
            late = max((got[s][0] - want[s] for s in got), default=0.0)
            ok_cover = len(got) == len(want) and bool(fr) and fr[0][1] - lo < 0.1 and hi - fr[-1][1] < 0.1
            check(ok_cover, f"{name}: {len(got)} of {len(want)} tiles, frames {fr[0][1] if fr else '-'} to {fr[-1][1] if fr else '-'} s cover {lo}-{hi} s")
            groups = sheet_groups(len(want))
            made = 0
            (sheets_dir / name).mkdir(exist_ok=True)
            for k, (i, j) in enumerate(groups, 1):
                tl = [mark_tile(got[s][1], f"{name} s{session}  window {got[s][0] - a:+6.2f} s  video {got[s][0]:7.2f} s", not in_window(got[s][0], a, b)) for s in range(i, j) if s in got]
                if not tl:
                    continue
                title = f"{name} session {session} ({use})  sheet {k}/{len(groups)}  video {want[i]:.2f}-{want[j - 1] + STEP_S:.2f} s  4 tiles/s, no boxes"
                make_sheet(tl, title, sheets_dir / name / f"{name}_s{session:03d}_{k:03d}.jpg")
                made += 1
            for n, t in fr:
                frame_rows.append(dict(clip=name, session=session, frame=n, t=t, part="window" if in_window(t, a, b) else "context"))
            clip_rows.append(dict(clip=name, session=session, use=use, start_s=a, end_s=b, context_start_s=lo, context_end_s=hi, status="done", frames=len(fr), first_t=fr[0][1] if fr else "", last_t=fr[-1][1] if fr else "",
                                  max_frame_gap_s=round(max_gap, 3), tiles=len(got), tiles_expected=len(want), max_tile_late_s=round(late, 3), sheets=made))
            print(f"  {name}: {len(fr)} frames, {len(got)} tiles, {made} sheets, largest frame gap {max_gap:.3f} s")
        del tiles

    write_csv(OUT / "windows_54.csv", clip_rows, ["clip", "session", "use", "start_s", "end_s", "context_start_s", "context_end_s", "status", "frames", "first_t", "last_t", "max_frame_gap_s", "tiles", "tiles_expected", "max_tile_late_s", "sheets"])
    write_csv(OUT / "sessions_54.csv", session_rows)
    write_csv(OUT / "frame_times_54.csv", frame_rows, ["clip", "session", "frame", "t", "part"])
    write_csv(OUT / "labels_template.csv", [], LABEL_FIELDS)
    zpath = OUT / "random_54_sheets.zip"
    n_jpg = 0
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
        for p in sorted(sheets_dir.rglob("*.jpg")):
            z.write(p, p.relative_to(OUT).as_posix())
            n_jpg += 1
        for p in ("windows_54.csv", "sessions_54.csv", "frame_times_54.csv", "labels_template.csv"):
            z.write(OUT / p, p)
    shutil.rmtree(sheets_dir)
    done = [r for r in clip_rows if r["status"] == "done"]
    planned = [c for c in CLIPS if c[1] in RUN_SESSIONS]
    expect_sheets = sum(len(sheet_groups(len(slot_times(*stretches[c[0]])))) for c in planned)
    check(n_jpg == expect_sheets, f"{n_jpg} sheets in the zip (expected {expect_sheets})")
    minutes = (time.time() - t_all) / 60
    zip_mb = zpath.stat().st_size / 1e6
    summary = dict(script="54", run_sessions=RUN_SESSIONS, windows=clip_rows, sessions=session_rows, window_s=WINDOW_S, context_s=CONTEXT_S, step_s=STEP_S, road_band=[ROAD_TOP, ROAD_BOTTOM], tile_w=TILE_W,
                   per_sheet=COLUMNS * ROWS, seed=SEED, opencv=cv2.__version__, wall_min=round(minutes, 1), zip_mb=round(zip_mb, 1), problems=problems,
                   labels="frame times and checks Measured; window length and gap Assumed")
    (OUT / "summary_54.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\n\nSUMMARY (54)  [RoadSens-4M random windows; video frames not cleared for print]")
    print(f"windows {len(done)} of {len(planned)} done, {len(session_rows)} videos read, {minutes:.1f} min, opencv {cv2.__version__}")
    print(f"{'win':<4} {'sess':>4} {'start-end s':>13} {'with context':>14} {'frames':>6} {'tiles':>7} {'sheets':>6} {'max gap s':>9}")
    for r in clip_rows:
        if r["status"] != "done":
            print(f"{r['clip']:<4} {r['session']:>4} {r['start_s']:>6}-{r['end_s']:<6} {r['status']}")
            continue
        print(f"{r['clip']:<4} {r['session']:>4} {r['start_s']:>6}-{r['end_s']:<6} {r['context_start_s']:>7}-{r['context_end_s']:<6} {r['frames']:>6} {r['tiles']:>3}/{r['tiles_expected']:<3} {r['sheets']:>6} {r['max_frame_gap_s']:>9}")
    print(f"\n{'sess':>4} {'MB':>5} {'fps':>6} {'video s':>8} {'sensor s':>8} {'diff s':>7} {'read':>6} {'read s':>6} {'turn':>5}")
    for r in session_rows:
        print(f"{r['session']:>4} {r['mb']:>5} {r['fps_header']:>6} {r['video_s_header']:>8} {r['sensor_s']:>8} {r['video_s_header'] - r['sensor_s']:>+7.1f} {r['frames_read']:>6} {r['read_s']:>6} {r['turn']:>5}")
    print(f"\nzip: {zpath.name}, {n_jpg} sheets, {zip_mb:.1f} MB")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print(f"Files saved in {OUT}")
    if missing:
        print(failed_help(missing))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# IRAT major project | Phase 2 (tracking) | Tier 1 | script 06d
#
# WHAT IT DOES
#   Makes the labelling sheets for the tracking test. No detector is run and
#   no boxes or dataset labels are drawn, so the hand labels are not steered
#   by the model or by the RoadSens-4M label stretches.
#   1. The clip list (2 tuning + 6 test + 1 good-road test clip, 60 s each) is
#      fixed in CLIPS below and in data/reference/tracking_clips.csv (agreed
#      13 Dec 2026, before any detector ran on these clips). pick_clips()
#      rebuilds it from the labels; tests/test_tracking_clips.py checks both.
#   2. For each of the 8 sessions: the video is downloaded from Google Drive
#      by id (gdown), read IN ORDER with its stored frame times (never seek),
#      and reading stops after the last clip of that session. The video is
#      deleted before the next one is downloaded (about 2 GB each).
#   3. Inside each clip, the first frame of every quarter second (4 per
#      second) is cut to the road band (38% to 83% of the height, as in 06c),
#      shrunk to 640 px wide and labelled with clip time and video time.
#      6 tiles per sheet (1.5 s), 2 columns.
#   4. Writes clips_06d.csv (per clip checks), frame_times.csv (every frame
#      time inside every clip, for script 06), labels_template.csv (columns
#      for the hand labels), summary_06d.json and phase2_06d_sheets.zip.
#   RoadSens-4M videos have no stated licence: the sheets are for labelling
#   only, never for the paper.
#
# HOW TO RUN (Kaggle)
#   New notebook, accelerator None (CPU only), Internet on. No inputs needed,
#   except when Google Drive refuses a video: then upload it as a private
#   dataset with the file named <session>.mp4 (e.g. 90.mp4) and add it.
#   Save Version > Save & Run All (about 30 to 45 min, estimate: 8 downloads
#   of about 2 GB and about 37,000 4K frames decoded).
#
# EXPECTED
#   8 videos read, 9 clips, 240 tiles and 40 sheets per clip (360 sheets),
#   0 frame times going backwards, 0 bad frames, every clip covered by its
#   video, video length within 3 s of the sensor length, then
#   ALL CHECKS PASSED.
#   Output: /kaggle/working/phase2_06d/. Download phase2_06d_sheets.zip and
#   the CSVs to data\processed\roadsens4m_check\06d\ on the laptop.
#
# PASTE BACK
#   Everything from "SUMMARY" to the end, or the first error with the 20
#   lines above it.
#
# VERSION 2 (13 Dec 2026, after Version 1 on Kaggle)
#   Version 1: sessions 89, 95 and 100 decode as 3840 x 2160 (portrait video
#   stored on its side: sky on the left, bonnet on the right), so the road
#   band was cut across a sideways frame; sessions 90 and 97 did not download
#   (0 MB from Google Drive). Fixes: a landscape frame is turned upright
#   (the brighter side, the sky, goes to the top; decided on the first frame
#   of each session and printed); RUN_SESSIONS limits a run to the sessions
#   that still need sheets; a video can also come from a Kaggle dataset file
#   named <session>.mp4 (e.g. 90.mp4) when Google Drive refuses it.
#   Sessions 90 and 97: their Google Drive files no longer exist (Drive page
#   "the file you have requested does not exist", 13 Dec 2026), so X2 and X5
#   were redrawn (agreed with Joel): random.Random(42).sample of the pool
#   sessions whose videos still exist (91, 94, 98, 102), 2 of them -> 91, 102.
#   X2 = session 91, X5 = session 102; the other clips are unchanged.
#   Output of version 2: /kaggle/working/phase2_06d_v2/.
# ---------------------------------------------------------------------------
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

# ---------------- settings (environment variables are only for testing) ----------------
TESTING = os.environ.get("IRAT_TEST") == "1"        # small fake videos on a CPU
WORK = Path(os.environ.get("IRAT_WORK", "/kaggle/working"))
TMP = Path(os.environ.get("IRAT_TMP", "/tmp/irat"))  # videos go here, not into the saved output
VIDEO_DIR = os.environ.get("IRAT_VIDEO_DIR")         # testing: <session>.mp4 files here
INPUT = Path(os.environ.get("IRAT_INPUT", "/kaggle/input"))
OUT = WORK / "phase2_06d_v2"

CLIP_S = 60.0                               # clip length [Assumed]
GRID_S = 0.5                                # clip starts tried every 0.5 s
SEED = 42
TEST_POOL = [89, 90, 91, 94, 95, 96, 97, 98, 102, 103]   # Drive videos with pothole events, not 101
GOOD_POOL = [88, 92, 100]                   # no pothole events; 93 is 74% bump, 99 has no sensor data
N_TEST = 6
TUNING_SESSION = 101
# Version 1 made good sheets for T1, T2 (101), X4 (96) and X6 (103); version 2 runs the rest.
RUN_SESSIONS = [int(x) for x in os.environ.get("IRAT_SESSIONS", "89,91,95,100,102").split(",")]
MISSING_VIDEO = [90, 97]                    # Drive files deleted (checked 13 Dec 2026)
SIDE_FRACTION = 0.15                        # strips compared to find the sky in a sideways frame

ROAD_TOP, ROAD_BOTTOM = 0.38, 0.83          # road band, fraction of the frame height (06c)
STEP_S = 0.25                               # 4 tiles per second
TILE_W, COLUMNS, ROWS = 640, 2, 3           # 6 tiles = 1.5 s per sheet
EXPECT_W, EXPECT_H = 2160, 3840             # portrait 4K (session 101)
LENGTH_TOLERANCE_S = 3.0                    # video length vs sensor length
MIN_MB = 200                                # a smaller download is an error page, not a video

# Sensor length per session [Measured, last seconds_elapsed in the combined CSVs, 13 Dec 2026].
SESSION_LENGTH = {88: 148.6, 89: 244.0, 90: 317.0, 91: 199.4, 92: 111.5, 93: 164.9, 94: 84.7,
                  95: 259.9, 96: 100.8, 97: 345.6, 98: 298.4, 100: 187.6, 101: 315.3, 102: 238.4,
                  103: 132.3}
# Google Drive file ids, from data/raw/roadsens4m/Video_Links.txt (sessions in the clip list).
DRIVE_ID = {89: "1Lkj66X1OJafV7RLXc5sJuh8IhhKOV5r8", 91: "1I24cFOnSFLy80GKoC_fwPkzm8EU3rQA3",
            95: "1BwuV4D54VZ5ZueBWZktiGKVo8XNHLZkm", 96: "1_OyRC4PdNx5x_aT8EooxPJXcfJ38VCNX",
            102: "1AqDkaVHaZNPESzmi5krE3h9hGxUVSFK5", 100: "1AzlZL04jkHa59iSXX35yArbkDk8qgvjl",
            101: "1Ax4RtNDLjs20YtPuVM3cw6CiPf2NjqIS", 103: "1pJ5df6DOzDvBahvz-0_bS-gColVG0ZPA"}
# The fixed clip list (= data/reference/tracking_clips.csv). (clip, session, use, start_s, end_s)
# X2 and X5 replaced 13 Dec 2026 (sessions 90 and 97 have no video any more; see version 2 above).
CLIPS = [("T1", 101, "tuning", 141.5, 201.5), ("T2", 101, "tuning", 226.5, 286.5),
         ("X1", 89, "test", 114.5, 174.5), ("X2", 91, "test", 139.0, 199.0),
         ("X3", 95, "test", 30.5, 90.5), ("X4", 96, "test", 0.0, 60.0),
         ("X5", 102, "test", 124.0, 184.0), ("X6", 103, "test", 72.0, 132.0),
         ("G1", 100, "test_good_road", 36.5, 96.5)]
LABEL_FIELDS = ["clip", "session", "pothole_id", "first_s", "last_s", "place", "water", "sure", "note"]
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


# ---------------- pure functions (tested in tests/test_tracking_clips.py) ----------------
def covered(events, a, b):
    """Seconds of [a, b] inside any of the (start, end) stretches (stretches do not overlap)."""
    if b < a:
        raise ValueError("window ends before it starts")
    return sum(max(0.0, min(e, b) - max(s, a)) for s, e in events)


def best_window(events, length, clip=CLIP_S, grid=GRID_S, most=True, avoid=()):
    """Start and end of the clip-long window inside [0, length] with the most (most=True) or the
    least labelled time; earliest start wins a tie; windows overlapping `avoid` are skipped.
    A session shorter than `clip` gives the whole session."""
    if length <= 0 or clip <= 0 or grid <= 0:
        raise ValueError("length, clip and grid must be positive")
    n = int(math.floor(max(0.0, length - clip) / grid + 1e-9))
    best = None
    for i in range(n + 1):
        a = round(i * grid, 3)
        b = round(min(a + clip, length), 3)
        if any(a < y and b > x for x, y in avoid):
            continue
        c = covered(events, a, b)
        key = c if most else -c
        if best is None or key > best[0] + 1e-9:
            best = (key, a, b)
    if best is None:
        raise ValueError("no window left")
    return best[1], best[2]


def pick_clips(potholes, bumps, lengths, seed=SEED, test_pool=TEST_POOL, good_pool=GOOD_POOL,
               n_test=N_TEST, tuning=TUNING_SESSION, missing=()):
    """The clip list. potholes/bumps: {session: [(start, end), ...]}. Two tuning clips from the
    tuning session (most pothole time, then the most among windows not overlapping the first);
    n_test test sessions drawn at random (fixed seed) from test_pool, one clip each (most pothole
    time); one good-road session drawn from good_pool with the same generator (least bump time).
    Drawn test sessions listed in `missing` (video gone) are replaced, keeping their clip slot, by a
    second draw random.Random(seed).sample(pool sessions not drawn and not missing, number missing),
    sorted and given to the missing slots in session order."""
    rng = random.Random(seed)
    test = sorted(rng.sample(sorted(test_pool), n_test))
    good = rng.choice(sorted(good_pool))
    gone = [s for s in test if s in missing]
    if gone:
        spare = sorted(s for s in test_pool if s not in test and s not in missing)
        new = sorted(random.Random(seed).sample(spare, len(gone)))
        test = [new[gone.index(s)] if s in gone else s for s in test]
    out = []
    a, b = best_window(potholes.get(tuning, []), lengths[tuning])
    out.append(("T1", tuning, "tuning", a, b))
    a2, b2 = best_window(potholes.get(tuning, []), lengths[tuning], avoid=[(a, b)])
    out.append(("T2", tuning, "tuning", a2, b2))
    for i, s in enumerate(test, 1):
        a, b = best_window(potholes.get(s, []), lengths[s])
        out.append((f"X{i}", s, "test", a, b))
    a, b = best_window(bumps.get(good, []), lengths[good], most=False)
    out.append(("G1", good, "test_good_road", a, b))
    return out


def slot_times(start, end, step=STEP_S):
    """Tile times start, start+step, ... below end."""
    if step <= 0 or end <= start:
        raise ValueError("bad clip or step")
    n = int(math.ceil((end - start) / step - 1e-9))
    return [round(start + i * step, 3) for i in range(n)]


def slot_of(t, start, end, step=STEP_S):
    """Tile index for frame time t inside [start, end), or None outside it."""
    if t < start - 1e-9 or t >= end - 1e-9:
        return None
    return int((t - start + 1e-9) // step)


def turn_for(width, height, left_mean, right_mean):
    """How to turn a decoded frame upright: 'none' for portrait; for a sideways (landscape) frame the
    brighter side is the sky and goes to the top: 'cw' if the sky is on the left, 'ccw' if on the right."""
    if height >= width:
        return "none"
    if left_mean == right_mean:
        raise ValueError("cannot tell which side is the sky")
    return "cw" if left_mean > right_mean else "ccw"


def upright(frame, turn):
    """Apply turn_for's answer to a frame."""
    import cv2
    if turn == "none":
        return frame
    return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE if turn == "cw" else cv2.ROTATE_90_COUNTERCLOCKWISE)


def road_rows(h, top=ROAD_TOP, bottom=ROAD_BOTTOM):
    """Pixel rows of the road band in a frame of height h."""
    if not 0 <= top < bottom <= 1:
        raise ValueError("road band must satisfy 0 <= top < bottom <= 1")
    return int(round(h * top)), int(round(h * bottom))


def sheet_groups(n_tiles, per_sheet=COLUMNS * ROWS):
    """[(first, last+1), ...] tile ranges, one per sheet."""
    if per_sheet < 1:
        raise ValueError("per_sheet must be at least 1")
    return [(i, min(i + per_sheet, n_tiles)) for i in range(0, n_tiles, per_sheet)]


def clips_by_session(clips):
    """{session: [clips sorted by start]}; the reader stops after the last clip end of a session."""
    out = {}
    for c in clips:
        out.setdefault(c[1], []).append(c)
    return {s: sorted(v, key=lambda c: c[3]) for s, v in sorted(out.items())}


def check_clip_list(clips, lengths, drive_ids):
    """List of problems with the clip list itself (empty = fine)."""
    bad = []
    names = [c[0] for c in clips]
    if len(set(names)) != len(names):
        bad.append("clip names repeat")
    tune = {c[1] for c in clips if c[2] == "tuning"}
    test = {c[1] for c in clips if c[2] != "tuning"}
    if tune & test:
        bad.append(f"session(s) {sorted(tune & test)} in both tuning and test")
    for name, s, use, a, b in clips:
        if s not in drive_ids:
            bad.append(f"{name}: no Drive id for session {s}")
        if not 0 <= a < b <= lengths.get(s, -1) + 1e-9:
            bad.append(f"{name}: {a}-{b} s is outside session {s}")
    for s, cs in clips_by_session(clips).items():
        for c1, c2 in zip(cs, cs[1:]):
            if c2[3] < c1[4]:
                bad.append(f"{c1[0]} and {c2[0]} overlap")
    return bad


# ---------------- files ----------------
def write_csv(path, rows, fields=None):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        fields = fields or (list(rows[0]) if rows else [])
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)


def get_video(session):
    """Path to the session's video: a test file, or a Google Drive download into TMP."""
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
    """Road band -> 640 px wide tile, a label bar on top and thirds marked at the bottom edge."""
    import cv2
    h, w = band.shape[:2]
    th = max(1, round(h * TILE_W / w))
    tile = cv2.resize(band, (TILE_W, th), interpolation=cv2.INTER_AREA)
    cv2.rectangle(tile, (0, 0), (TILE_W, 30), (0, 0, 0), -1)
    cv2.putText(tile, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    for x in (TILE_W // 3, 2 * TILE_W // 3):                     # left / centre / right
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


# ---------------- one session: read in order, never seek ----------------
def read_session(session, video, clips):
    """Reads the video in order up to the last clip end of the session. Returns per-clip tiles
    {clip: {slot: (t, tile)}}, frame times {clip: [(frame, t)]} and reading info."""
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
            need = [(c, s) for c, s in inside if s not in tiles[c[0]]]   # first frame of each quarter second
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


# ---------------- main ----------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sheets_dir = OUT / "sheets"
    sheets_dir.mkdir(exist_ok=True)
    import cv2
    print(f"opencv {cv2.__version__}")

    clips = CLIPS
    bad = check_clip_list(clips, SESSION_LENGTH, DRIVE_ID)
    check(not bad, f"clip list: {len(clips)} clips, {len({c[1] for c in clips})} sessions"
                   + ("" if not bad else " - " + "; ".join(bad)))
    check(sum(c[2] == "tuning" for c in clips) == 2 and sum(c[2] == "test" for c in clips) == 6
          and sum(c[2] == "test_good_road" for c in clips) == 1, "2 tuning + 6 test + 1 good-road clips")

    clip_rows, frame_rows, session_rows = [], [], []
    t_all = time.time()
    run = {s: cs for s, cs in clips_by_session(clips).items() if s in RUN_SESSIONS}
    check(sorted(run) == sorted(RUN_SESSIONS), f"sessions to run: {sorted(run)}")
    for session, cs in run.items():
        print(f"\nsession {session}: clips {', '.join(c[0] for c in cs)}")
        video, source = get_video(session)
        if video is None:
            check(False, f"session {session}: video {source}")
            for c in cs:
                clip_rows.append(dict(clip=c[0], session=session, use=c[2], start_s=c[3], end_s=c[4], status=source))
            continue
        mb = video.stat().st_size / 1e6
        tiles, times, info = read_session(session, video, cs)
        if not TESTING:
            video.unlink(missing_ok=True)                          # free the disk for the next video
        dur = info.get("frames_header", 0) / info["fps"] if info.get("fps") else 0.0
        shape = info.get("shape", [0, 0, 0])
        dec = info.get("decoded", [0, 0])
        print(f"  {source}: {mb:.0f} MB, header {info.get('fps', 0):.2f} fps, {info.get('frames_header', 0)} frames "
              f"(about {dur:.1f} s), decoded {dec[0]} x {dec[1]}, turned {info.get('turn', '-')}, "
              f"used {shape[1]} x {shape[0]}, {info['read']} frames read in "
              f"{info.get('wall_s', 0):.0f} s")
        check(info["opened"], f"session {session}: OpenCV opened the video")
        check(TESTING or (shape[1], shape[0]) == (EXPECT_W, EXPECT_H),
              f"session {session}: frames are {shape[1]} x {shape[0]} (portrait {EXPECT_W} x {EXPECT_H} expected)")
        check(info["backwards"] == 0, f"session {session}: {info['backwards']} frame times going backwards")
        check(info["bad_frames"] == 0, f"session {session}: {info['bad_frames']} frames that would not decode")
        gap = dur - SESSION_LENGTH[session]
        check(TESTING or abs(gap) <= LENGTH_TOLERANCE_S,
              f"session {session}: video {dur:.1f} s vs sensors {SESSION_LENGTH[session]:.1f} s "
              f"(difference {gap:+.1f} s, limit {LENGTH_TOLERANCE_S:.0f} s)")
        session_rows.append(dict(session=session, source=source, mb=round(mb), fps_header=round(info.get("fps", 0), 3),
                                 frames_header=info.get("frames_header", 0), video_s_header=round(dur, 2),
                                 sensor_s=SESSION_LENGTH[session], frames_read=info["read"], last_t=info["last_t"],
                                 backwards=info["backwards"], bad_frames=info["bad_frames"],
                                 decoded_w=dec[0], decoded_h=dec[1], turn=info.get("turn", ""),
                                 width=shape[1], height=shape[0], read_s=info.get("wall_s", 0)))

        for c in cs:
            name, _, use, a, b = c
            want = slot_times(a, b)
            got = tiles[name]
            fr = times[name]
            gaps = [y[1] - x[1] for x, y in zip(fr, fr[1:])]
            max_gap = max(gaps, default=0.0)
            late = max((got[s][0] - want[s] for s in got), default=0.0)     # tile frame after its slot time
            ok_cover = len(got) == len(want) and bool(fr) and fr[0][1] - a < 0.1 and b - fr[-1][1] < 0.1
            check(ok_cover, f"{name}: {len(got)} of {len(want)} tiles, frames {fr[0][1] if fr else '-'} to "
                            f"{fr[-1][1] if fr else '-'} s cover {a}-{b} s")
            groups = sheet_groups(len(want))
            made = 0
            (sheets_dir / name).mkdir(exist_ok=True)
            for k, (i, j) in enumerate(groups, 1):
                tl = [got[s][1] for s in range(i, j) if s in got]
                if not tl:
                    continue
                title = (f"{name} session {session} ({use})  sheet {k}/{len(groups)}  video {want[i]:.2f}-"
                         f"{want[j - 1] + STEP_S:.2f} s  4 tiles/s, no boxes")
                make_sheet(tl, title, sheets_dir / name / f"{name}_s{session:03d}_{k:03d}.jpg")
                made += 1
            for n, t in fr:
                frame_rows.append(dict(clip=name, session=session, frame=n, t=t))
            clip_rows.append(dict(clip=name, session=session, use=use, start_s=a, end_s=b, status="done",
                                  frames=len(fr), first_t=fr[0][1] if fr else "", last_t=fr[-1][1] if fr else "",
                                  max_frame_gap_s=round(max_gap, 3), tiles=len(got), tiles_expected=len(want),
                                  max_tile_late_s=round(late, 3), sheets=made))
            print(f"  {name}: {len(fr)} frames, {len(got)} tiles, {made} sheets, largest frame gap {max_gap:.3f} s")
        del tiles

    # ---- outputs
    write_csv(OUT / "clips_06d.csv", clip_rows,
              ["clip", "session", "use", "start_s", "end_s", "status", "frames", "first_t", "last_t",
               "max_frame_gap_s", "tiles", "tiles_expected", "max_tile_late_s", "sheets"])
    write_csv(OUT / "sessions_06d.csv", session_rows)
    write_csv(OUT / "frame_times.csv", frame_rows, ["clip", "session", "frame", "t"])
    write_csv(OUT / "labels_template.csv", [], LABEL_FIELDS)
    zpath = OUT / "phase2_06d_sheets.zip"
    n_jpg = 0
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
        for p in sorted(sheets_dir.rglob("*.jpg")):
            z.write(p, p.relative_to(OUT).as_posix())
            n_jpg += 1
        for p in ("clips_06d.csv", "sessions_06d.csv", "frame_times.csv", "labels_template.csv"):
            z.write(OUT / p, p)
    shutil.rmtree(sheets_dir)                                  # the zip holds them; one copy in the output
    done = [r for r in clip_rows if r["status"] == "done"]
    expect_sheets = sum(len(sheet_groups(len(slot_times(c[3], c[4])))) for c in clips if c[1] in RUN_SESSIONS)
    check(n_jpg == expect_sheets, f"{n_jpg} sheets in the zip (expected {expect_sheets})")
    summary = dict(version=2, run_sessions=RUN_SESSIONS, clips=clip_rows, sessions=session_rows, clip_s=CLIP_S, step_s=STEP_S, road_band=[ROAD_TOP, ROAD_BOTTOM],
                   tile_w=TILE_W, per_sheet=COLUMNS * ROWS, seed=SEED, opencv=cv2.__version__,
                   wall_min=round((time.time() - t_all) / 60, 1), zip_mb=round(zpath.stat().st_size / 1e6, 1),
                   problems=problems, labels="frame times and checks Measured; clip length Assumed")
    (OUT / "summary_06d.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\n\nSUMMARY (06d)  [RoadSens-4M; labels CC BY 4.0; video frames not cleared for print]")
    print(f"clips {len(done)} of {sum(c[1] in RUN_SESSIONS for c in clips)} run this time done, {len(session_rows)} videos read, {(time.time() - t_all) / 60:.1f} min, "
          f"opencv {cv2.__version__}")
    print(f"{'clip':<4} {'sess':>4} {'use':<15} {'start-end s':>13} {'frames':>6} {'tiles':>7} {'sheets':>6} {'max gap s':>9}")
    for r in clip_rows:
        if r["status"] != "done":
            print(f"{r['clip']:<4} {r['session']:>4} {r['use']:<15} {r['start_s']:>6}-{r['end_s']:<6} {r['status']}")
            continue
        print(f"{r['clip']:<4} {r['session']:>4} {r['use']:<15} {r['start_s']:>6}-{r['end_s']:<6} {r['frames']:>6} "
              f"{r['tiles']:>3}/{r['tiles_expected']:<3} {r['sheets']:>6} {r['max_frame_gap_s']:>9}")
    print(f"\n{'sess':>4} {'MB':>5} {'fps':>6} {'video s':>8} {'sensor s':>8} {'diff s':>7} {'read':>6} {'read s':>6} {'turn':>5}")
    for r in session_rows:
        print(f"{r['session']:>4} {r['mb']:>5} {r['fps_header']:>6} {r['video_s_header']:>8} {r['sensor_s']:>8} "
              f"{r['video_s_header'] - r['sensor_s']:>+7.1f} {r['frames_read']:>6} {r['read_s']:>6} {r['turn']:>5}")
    print(f"\nzip: {zpath.name}, {n_jpg} sheets, {zpath.stat().st_size / 1e6:.1f} MB")
    print(f"PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print(f"Files saved in {OUT}")
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

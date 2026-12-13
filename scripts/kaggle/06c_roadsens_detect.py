# ---------------------------------------------------------------------------
# IRAT major project | Phase 2 (tracking) | Tier 1 | script 06c
#
# WHAT IT DOES
#   1. Runs the tracking detector (YOLO11s, conf 0.30, imgsz 640, weights from
#      notebook irat-04-train-yolo11s, SHA-256 checked against its summary
#      json) on EVERY frame of RoadSens-4M session 101 (1754371681781.mp4,
#      2160 x 3840 portrait, 9,455 frames), on the road band of the frame
#      only (38% to 83% of the frame height, chosen from the 06b sheets).
#      Frames are read in order with their stored times (no seeking); each 4K
#      frame is cut to the road band as it is read.
#   2. For each of the 20 labelled pothole events: frames from 1.5 s before the
#      label start to 0.75 s after the end. One sheet per event with the boxes
#      drawn (4 tiles per second; each tile is the frame with the highest
#      pothole confidence in its quarter second, so no detection is hidden).
#   3. False alarms: pothole boxes per minute on normal road (more than 3 s
#      from every pothole label and outside every bump label), plus a sheet of
#      the strongest normal-road boxes (one per second) to judge them by eye.
#      Unlabelled real potholes count as false here, so this is an upper bound.
#   4. Speed test, same session: the same weights at imgsz 640 and 960, one
#      road-band image at a time (2160 x 1728 input), warm-up first, FP32
#      (ultralytics default) and FP16.
#   RoadSens-4M was never used in training, so no test image is in training.
#   Licence: labels CC BY 4.0; the videos have no stated licence, so the
#   sheets are for checking only (no video frames in the paper yet).
#
# HOW TO RUN (Kaggle)
#   New notebook, accelerator "GPU T4 x2" (only GPU 0 is used), Internet on.
#   Input: Add Input > Notebook Output Files > irat-04-train-yolo11s.
#   The video is downloaded from Google Drive with gdown. If that fails, upload
#   1754371681781.mp4 as a private dataset, add it as an input, run again.
#   Save Version > Save & Run All (about 20 to 30 min, estimate).
#
# EXPECTED
#   9455 frames read, 20 event sheets, a per-event table (frames with a
#   pothole box, highest confidence, 06b sure count), normal-road boxes per
#   minute, ms per frame at 640 and 960, then ALL CHECKS PASSED.
#   Output: /kaggle/working/phase2_06c/ (sheets, pothole_boxes.csv,
#   frames.csv, events_06c.csv, speed.csv, summary_06c.json).
#
# PASTE BACK
#   Everything from "SUMMARY" to the end, or the first error with the 20
#   lines above it. Then the sheets are counted by eye against the 06b count.
# ---------------------------------------------------------------------------
import hashlib
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from statistics import mean, median

# ---------------- settings (environment variables are only for testing) ----------------
TESTING = os.environ.get("IRAT_TEST") == "1"        # small fake video on a CPU
INPUT = Path(os.environ.get("IRAT_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("IRAT_WORK", "/kaggle/working"))
TMP = Path(os.environ.get("IRAT_TMP", "/tmp/irat"))  # video goes here, not into the saved output
OUT = WORK / "phase2_06c"

ULTRALYTICS = "8.4.26"                      # same version as training
NAMES = ["linear_crack", "alligator_crack", "pothole"]
CONF = 0.30                                 # = YOLO_CONF in irat/config.py
DETECT_IMGSZ = 640                          # = training image size
SPEED_SIZES = (640, 960)
SPEED_WARMUP, SPEED_RUNS, SPEED_IMAGES = 20, 200, 50
OPTION_B_LIMIT_MS = 41.0                    # option B only if 960 runs under this (currenttask.md)
WEIGHTS_TAIL = "phase2_full/yolo11s/weights/best.pt"
SUMMARY_JSON = "summary_full_yolo11s.json"

SESSION = "101"
VIDEO_NAME = "1754371681781.mp4"
DRIVE_ID = "1Ax4RtNDLjs20YtPuVM3cw6CiPf2NjqIS"      # Video_Links.txt, session 101
EXPECT_FRAMES, EXPECT_W, EXPECT_H = 9455, 2160, 3840
EXPECT_MB = 2186
OFFSET_S = 0.0                              # video time = label time - OFFSET_S (06b alignment)

BEFORE_S, AFTER_S = 1.5, 0.75               # event window around each label
NORMAL_MARGIN_S = 3.0                       # normal road: this far from every pothole label
ROAD_TOP, ROAD_BOTTOM = 0.38, 0.83          # road band, fraction of the frame height (06b sheets)
STEP_S, MAX_TILES = 0.25, 36
TILE_W, COLUMNS = 720, 3
NORMAL_TILES = 24

# Session 101 labels from data/processed/roadsens4m_check/events.csv (06b labels stage, 12 Dec 2026).
# (event, start_s, end_s). tests/test_roadsens_detect.py compares them with that file.
POTHOLES = [(1, 74.37, 87.87), (2, 113.65, 113.92), (3, 141.48, 144.99), (4, 145.51, 148.91),
            (5, 163.39, 164.78), (6, 170.94, 174.82), (7, 177.29, 184.62), (8, 187.51, 194.0),
            (9, 195.22, 201.12), (10, 210.85, 212.95), (11, 219.47, 221.13), (12, 245.48, 245.75),
            (13, 246.5, 248.7), (14, 250.36, 252.84), (15, 254.64, 255.56), (16, 256.96, 261.43),
            (17, 262.76, 271.79), (18, 274.56, 276.69), (19, 279.06, 281.01), (20, 282.21, 286.1)]
BUMPS = [(1, 3.3, 31.03), (2, 33.34, 42.39), (3, 43.68, 46.41), (4, 55.91, 69.95), (5, 130.5, 132.46),
         (6, 134.15, 135.18), (7, 137.1, 139.01), (8, 241.23, 243.86), (9, 290.19, 315.32)]
# Sure potholes per event, counted by eye on the 06b sheets (13 Dec 2026). Total 22.
SURE_06B = [1, 0, 2, 0, 2, 2, 2, 5, 0, 2, 0, 2, 1, 0, 1, 1, 1, 0, 0, 0]
START = {e: a for e, a, _ in POTHOLES}
END = {e: b for e, _, b in POTHOLES}
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


# ---------------- pure functions (tested in tests/test_roadsens_detect.py) ----------------
def windows(events, before=BEFORE_S, after=AFTER_S, offset=OFFSET_S):
    """Labels -> video-time windows [(event, lo, hi)], lo never below 0."""
    out = []
    for ev, a, b in events:
        if b < a:
            raise ValueError(f"event {ev} ends before it starts")
        out.append((ev, round(max(0.0, a - offset - before), 3), round(b - offset + after, 3)))
    return out


def events_at(t, wins):
    """Events whose window holds video time t (a frame can be in two overlapping windows)."""
    return [ev for ev, lo, hi in wins if lo - 1e-9 <= t <= hi + 1e-9]


def zone(t, potholes=POTHOLES, bumps=BUMPS, margin=NORMAL_MARGIN_S, offset=OFFSET_S):
    """'normal' (more than `margin` s from every pothole label and outside every bump label),
    'bump' (inside a bump label, away from potholes) or 'near' (close to or inside a pothole label)."""
    if any(a - offset - margin <= t <= b - offset + margin for _, a, b in potholes):
        return "near"
    if any(a - offset <= t <= b - offset for _, a, b in bumps):
        return "bump"
    return "normal"


def slot_step(lo, hi, step=STEP_S, max_n=MAX_TILES):
    """Sheet step for one window: STEP_S, widened so a long window keeps at most max_n tiles."""
    if step <= 0 or max_n < 1 or hi < lo:
        raise ValueError("bad window or step")
    return max(step, (hi - lo) / max_n)


def slot_of(t, lo, hi, step=STEP_S, max_n=MAX_TILES):
    """Index of the sheet tile that frame time t falls in (0 .. n-1)."""
    s = slot_step(lo, hi, step, max_n)
    n = max(1, math.ceil((hi - lo) / s - 1e-9))
    return min(n - 1, max(0, int((t - lo + 1e-9) // s)))


def better(old, conf, t):
    """True if a frame with highest pothole confidence `conf` (0 if none) at time t should replace
    the tile kept so far (old = (conf, t) or None): higher confidence wins, then the earlier frame."""
    return old is None or (conf, -t) > (old[0], -old[1])


def road_rows(h, top=ROAD_TOP, bottom=ROAD_BOTTOM):
    """Pixel rows of the road band in a frame of height h."""
    if not 0 <= top < bottom <= 1:
        raise ValueError("road band must satisfy 0 <= top < bottom <= 1")
    return int(round(h * top)), int(round(h * bottom))


def to_frame(xyxy, y0):
    """Box in road-band pixels -> box in full-frame pixels."""
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    return [round(x1, 1), round(y1 + y0, 1), round(x2, 1), round(y2 + y0, 1)]


def per_minute(count, seconds):
    """count per minute; None when there is no time (never divide by zero)."""
    return None if seconds <= 0 else count * 60.0 / seconds


def seconds_covered(times):
    """Time covered by a sorted list of frame times: sum of frame gaps, each gap capped at 0.5 s
    so a jump between separate stretches is not counted as road."""
    return sum(min(0.5, b - a) for a, b in zip(times, times[1:]) if b > a)


def timing(ms):
    """median, mean, 95th percentile (nearest rank) of a list of milliseconds."""
    if not ms:
        return dict(median=float("nan"), mean=float("nan"), p95=float("nan"), n=0)
    s = sorted(ms)
    return dict(median=median(s), mean=mean(s), p95=s[min(len(s) - 1, math.ceil(0.95 * len(s)) - 1)], n=len(s))


def collect_shas(obj):
    """Every best_pt_sha256 value anywhere in a summary json."""
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "best_pt_sha256" and isinstance(v, str):
                found.append(v)
            else:
                found += collect_shas(v)
    elif isinstance(obj, list):
        for v in obj:
            found += collect_shas(v)
    return found


# ---------------- files ----------------
def find_files(root, test):
    """os.walk with links followed (Path.glob misses Kaggle's linked input folders)."""
    hits = []
    if not root.exists():
        return hits
    for dirpath, _, filenames in os.walk(root, followlinks=True):
        for f in filenames:
            p = Path(dirpath) / f
            if test(p):
                hits.append(p)
    return sorted(hits)


def show_input(depth=6, limit=60):
    print(f"folders under {INPUT} (up to {depth} levels):")
    shown = 0
    for dirpath, dirnames, filenames in os.walk(INPUT, followlinks=True):
        rel = Path(dirpath).relative_to(INPUT)
        if len(rel.parts) >= depth:
            dirnames[:] = []
        if shown < limit:
            print(f"  {rel.as_posix()}/  [{len(dirnames)} folders, {len(filenames)} files]")
            shown += 1


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def get_weights():
    if os.environ.get("IRAT_WEIGHTS"):
        return Path(os.environ["IRAT_WEIGHTS"]), "(testing: not checked)"
    pts = find_files(INPUT, lambda p: p.as_posix().endswith(WEIGHTS_TAIL))
    jss = find_files(INPUT, lambda p: p.name == SUMMARY_JSON)
    if len(pts) != 1 or len(jss) != 1:
        show_input()
        sys.exit(f"Need exactly one {WEIGHTS_TAIL} and one {SUMMARY_JSON} under {INPUT}; found "
                 f"{len(pts)} and {len(jss)}. Add Input > Notebook Output Files > irat-04-train-yolo11s.")
    sha = sha256_file(pts[0])
    known = collect_shas(json.loads(jss[0].read_text()))
    check(sha in known, f"best.pt SHA-256 {sha[:16]} matches {SUMMARY_JSON} ({len(known)} hash(es) listed)")
    return pts[0], sha


def get_video():
    if os.environ.get("IRAT_VIDEO"):
        return Path(os.environ["IRAT_VIDEO"]), "testing"
    have = find_files(INPUT, lambda p: p.name == VIDEO_NAME)
    if have:
        return have[0], "Kaggle input"
    TMP.mkdir(parents=True, exist_ok=True)
    path = TMP / VIDEO_NAME
    if path.exists() and path.stat().st_size > 0.95 * EXPECT_MB * 1e6:
        return path, "already downloaded"
    try:
        import gdown
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
        import gdown
    print(f"downloading {VIDEO_NAME} (about {EXPECT_MB} MB) from Google Drive ...")
    t = time.time()
    try:
        got = gdown.download(id=DRIVE_ID, output=str(path), quiet=True)
    except Exception as e:
        got = None
        print(f"gdown failed: {type(e).__name__}: {str(e)[:300]}")
    if not got or not path.exists() or path.stat().st_size < 0.95 * EXPECT_MB * 1e6:
        size = path.stat().st_size / 1e6 if path.exists() else 0
        show_input()
        sys.exit(f"Video download failed ({size:.0f} MB on disk). Upload {VIDEO_NAME} as a private Kaggle "
                 f"dataset, add it as an input and run again.")
    print(f"downloaded {path.stat().st_size / 1e6:.0f} MB in {time.time() - t:.0f} s")
    return path, "Google Drive (gdown)"


# ---------------- video reading (in order, stored frame times, never seek) ----------------
def reader(path, y_range, out_q, info):
    """Thread: grab every frame in order, take its stored time, cut the road band at once
    (a full 4K frame is 25 MB) and pass (frame_no, t, band) on. None marks the end."""
    import cv2
    try:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError("OpenCV could not open the video")
        n, last = 0, -1.0
        while True:
            if not cap.grab():
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            ok, frame = cap.retrieve()
            if not ok:
                info["bad_frames"] = info.get("bad_frames", 0) + 1
                continue
            if t < last:
                info["backwards"] = info.get("backwards", 0) + 1
            last = t
            if "shape" not in info:
                info["shape"] = frame.shape
            y0, y1 = y_range(frame.shape[0])
            out_q.put((n, t, frame[y0:y1].copy(), y0))
            n += 1
        cap.release()
        info["read"], info["last_t"] = n, last
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
    finally:
        out_q.put(None)


def draw_tile(band, boxes, label, has_box):
    """Road band -> sheet tile with the pothole boxes and a label bar."""
    import cv2
    h, w = band.shape[:2]
    th = max(1, round(h * TILE_W / w))
    tile = cv2.resize(band, (TILE_W, th), interpolation=cv2.INTER_AREA)
    f = TILE_W / w
    for (x1, y1, x2, y2), c in boxes:
        p1, p2 = (int(x1 * f), int(y1 * f)), (int(x2 * f), int(y2 * f))
        cv2.rectangle(tile, p1, p2, (0, 0, 255), 3)
        cv2.putText(tile, f"{c:.2f}", (p1[0], max(48, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 255), 2, cv2.LINE_AA)
    cv2.rectangle(tile, (0, 0), (TILE_W, 34), (0, 0, 0), -1)
    cv2.putText(tile, label, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if has_box else (255, 255, 255),
                2, cv2.LINE_AA)
    return tile


def make_sheet(tiles, title, path):
    import cv2
    import numpy as np
    if not tiles:
        return False
    th = tiles[0].shape[0]
    imgs = [cv2.resize(i, (TILE_W, th)) if i.shape[0] != th else i for i in tiles]
    while len(imgs) % COLUMNS:
        imgs.append(np.zeros_like(imgs[0]))
    rows = [np.hstack(imgs[r:r + COLUMNS]) for r in range(0, len(imgs), COLUMNS)]
    head = np.zeros((44, rows[0].shape[1], 3), np.uint8)
    cv2.putText(head, title, (8, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([head] + rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return True


def write_csv(path, rows, fields=None):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        fields = fields or (list(rows[0]) if rows else [])
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)


# ---------------- detection pass ----------------
def detect_all(model, video, device, pothole_cls):
    wins = windows(POTHOLES)
    q = queue.Queue(maxsize=48)
    info = {}
    th = threading.Thread(target=reader, args=(video, road_rows, q, info), daemon=True)
    t_start = time.time()
    th.start()

    frames, boxes_rows = [], []
    slots = {ev: {} for ev, _, _ in wins}            # event -> slot -> (conf, t, tile)
    normal_best = {}                                 # second -> (conf, t, tile), strongest normal-road box
    speed_imgs, every = [], max(1, EXPECT_FRAMES // SPEED_IMAGES)
    gpu_ms = []
    while True:
        item = q.get()
        if item is None:
            break
        n, t, band, y0 = item
        if n % every == 0 and len(speed_imgs) < SPEED_IMAGES:
            speed_imgs.append(band)
        g = time.perf_counter()
        r = model.predict(band, imgsz=DETECT_IMGSZ, conf=CONF, device=device, verbose=False)[0]
        cls = r.boxes.cls.cpu().numpy().astype(int).tolist()
        confs = r.boxes.conf.cpu().numpy().tolist()
        xyxy = r.boxes.xyxy.cpu().numpy().tolist()
        gpu_ms.append((time.perf_counter() - g) * 1000)
        pot = [(b, c) for b, c, k in zip(xyxy, confs, cls) if k == pothole_cls]
        top = max((c for _, c in pot), default=0.0)
        evs = events_at(t, wins)
        z = zone(t)
        frames.append(dict(frame=n, t=round(t, 3), zone=z, events=" ".join(map(str, evs)),
                           pothole_boxes=len(pot), max_conf=round(top, 4), other_boxes=len(cls) - len(pot)))
        for b, c in pot:
            fb = to_frame(b, y0)
            boxes_rows.append(dict(frame=n, t=round(t, 3), zone=z, events=" ".join(map(str, evs)),
                                   conf=round(c, 4), x1=fb[0], y1=fb[1], x2=fb[2], y2=fb[3],
                                   w=round(fb[2] - fb[0], 1), h=round(fb[3] - fb[1], 1)))
        for ev, lo, hi in wins:
            if ev not in evs:
                continue
            s = slot_of(t, lo, hi)
            old = slots[ev].get(s)
            if better(None if old is None else old[:2], top, t):
                lab = f"E{ev} v{t:.2f}s ({t + OFFSET_S - START[ev]:+.2f})" + \
                      (f" P{len(pot)} {top:.2f}" if pot else "")
                slots[ev][s] = (top, t, draw_tile(band, pot, lab, bool(pot)))
        if z == "normal" and pot:
            sec = int(t)
            if sec not in normal_best or top > normal_best[sec][0]:
                normal_best[sec] = (top, t, draw_tile(band, pot, f"normal v{t:.2f}s P{len(pot)} {top:.2f}", True))
        if n and n % 1000 == 0:
            print(f"  {n} frames, video time {t:.0f} s, {time.time() - t_start:.0f} s so far")
    th.join(timeout=60)
    normal_hits = sorted(normal_best.values(), key=lambda x: -x[0])[:NORMAL_TILES]
    return dict(frames=frames, boxes=boxes_rows, slots=slots, wins=wins, normal_hits=normal_hits,
                info=info, wall_s=time.time() - t_start, speed_imgs=speed_imgs, detect_ms=gpu_ms)


# ---------------- speed test ----------------
def speed_test(model, imgs, device, sizes=SPEED_SIZES, warmup=SPEED_WARMUP, runs=SPEED_RUNS):
    import torch
    out = []
    for half in (False, True):
        for s in sizes:
            for i in range(warmup):
                model.predict(imgs[i % len(imgs)], imgsz=s, conf=CONF, device=device, half=half, verbose=False)
            total, infer = [], []
            for i in range(runs):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t = time.perf_counter()
                r = model.predict(imgs[i % len(imgs)], imgsz=s, conf=CONF, device=device, half=half, verbose=False)[0]
                r.boxes.xyxy.cpu()                       # wait for the result
                total.append((time.perf_counter() - t) * 1000)
                infer.append(float(r.speed.get("inference", float("nan"))))
            tt, ti = timing(total), timing(infer)
            out.append(dict(imgsz=s, precision="FP16" if half else "FP32", runs=runs,
                            total_median_ms=round(tt["median"], 2), total_mean_ms=round(tt["mean"], 2),
                            total_p95_ms=round(tt["p95"], 2), inference_median_ms=round(ti["median"], 2)))
            print(f"  imgsz {s} {'FP16' if half else 'FP32'}: median {tt['median']:.1f} ms per frame "
                  f"(p95 {tt['p95']:.1f}, inference only {ti['median']:.1f})")
    return out


# ---------------- main ----------------
def main():
    os.environ["WANDB_MODE"] = "disabled"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sheets").mkdir(exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    check(len(SURE_06B) == len(POTHOLES) == 20 and sum(SURE_06B) == 22,
          f"{len(POTHOLES)} pothole events, {sum(SURE_06B)} sure potholes from 06b")

    try:
        import ultralytics
        assert ultralytics.__version__ == ULTRALYTICS
    except (ImportError, AssertionError):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"ultralytics=={ULTRALYTICS}"], check=True)
        for m in [m for m in sys.modules if m.split(".")[0] == "ultralytics"]:
            del sys.modules[m]
        import ultralytics
    import cv2
    import torch
    from ultralytics import YOLO
    ultralytics.settings.update({"wandb": False})

    gpus = torch.cuda.device_count()
    if not gpus and not TESTING:
        sys.exit('No GPU found. Set the accelerator to "GPU T4 x2" and run again.')
    device = 0 if gpus else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if gpus else "cpu"
    check(TESTING or "T4" in gpu_name, f"GPU 0 is {gpu_name} (speed limit for option B was set for a T4)")
    os.chdir(TMP)

    weights, sha = get_weights()
    model = YOLO(str(weights))
    names = [model.names[i] for i in sorted(model.names)]
    check(TESTING or names == NAMES, f"classes {names}")
    pothole_cls = names.index("pothole") if "pothole" in names else len(names) - 1

    video, source = get_video()
    cap = cv2.VideoCapture(str(video))
    fps, nfr = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    mb = video.stat().st_size / 1e6
    print(f"video {video.name} ({source}): {mb:.0f} MB, {w} x {h}, header {fps:.2f} fps, {nfr} frames")
    check(TESTING or abs(mb - EXPECT_MB) / EXPECT_MB < 0.01, f"video size {mb:.0f} MB (expected about {EXPECT_MB})")

    print(f"\ndetecting on every frame (imgsz {DETECT_IMGSZ}, conf {CONF}, road band {ROAD_TOP:.0%} to "
          f"{ROAD_BOTTOM:.0%} of the height) ...")
    d = detect_all(model, video, device, pothole_cls)
    info, frames = d["info"], d["frames"]
    if "error" in info:
        check(False, f"video reading stopped: {info['error'][:300]}")
    shape = info.get("shape", (0, 0, 0))
    check(TESTING or (shape[1], shape[0]) == (EXPECT_W, EXPECT_H),
          f"decoded frames are {shape[1]} x {shape[0]} (portrait {EXPECT_W} x {EXPECT_H} expected)")
    check(TESTING or info.get("read", 0) == EXPECT_FRAMES, f"{info.get('read', 0)} frames read (expected {EXPECT_FRAMES})")
    check(info.get("backwards", 0) == 0, f"{info.get('backwards', 0)} frame times going backwards")
    check(info.get("bad_frames", 0) == 0, f"{info.get('bad_frames', 0)} frames that would not decode")
    last_end = max(b for _, _, b in POTHOLES) - OFFSET_S + AFTER_S
    check(info.get("last_t", 0) >= last_end, f"last frame time {info.get('last_t', 0):.2f} s covers the last window ({last_end:.2f} s)")

    # ---- per event
    start = START
    ev_rows = []
    for (ev, lo, hi), sure in zip(d["wins"], SURE_06B):
        fr = [f for f in frames if str(ev) in f["events"].split()]
        hit = [f for f in fr if f["pothole_boxes"]]
        tiles = [d["slots"][ev][s][2] for s in sorted(d["slots"][ev])]
        name = f"pothole_{ev:03d}.jpg"
        made = make_sheet(tiles, f"{SESSION} E{ev}: label {start[ev]:.2f}-{END[ev]:.2f} s, "
                                 f"06b sure {sure}, conf {CONF}, red = pothole box, (+x) = s after label start",
                          OUT / "sheets" / name)
        ev_rows.append(dict(event=ev, label_start_s=start[ev], label_end_s=END[ev],
                            window_lo_s=lo, window_hi_s=hi, frames=len(fr), frames_with_box=len(hit),
                            share_with_box=round(len(hit) / len(fr), 4) if fr else 0.0,
                            boxes=sum(f["pothole_boxes"] for f in fr),
                            max_conf=round(max((f["max_conf"] for f in fr), default=0.0), 4),
                            first_box_s_after_start=round(hit[0]["t"] + OFFSET_S - start[ev], 2) if hit else "",
                            sure_06b=sure, sheet=name if made else "", caught_by_eye=""))
        if not fr:
            check(False, f"event {ev}: no frames in its window")

    # ---- normal road and bumps
    normal = [f for f in frames if f["zone"] == "normal"]
    bump = [f for f in frames if f["zone"] == "bump"]
    n_sec = seconds_covered([f["t"] for f in normal])
    b_sec = seconds_covered([f["t"] for f in bump])
    n_boxes = sum(f["pothole_boxes"] for f in normal)
    b_boxes = sum(f["pothole_boxes"] for f in bump)
    n_rate, b_rate = per_minute(n_boxes, n_sec), per_minute(b_boxes, b_sec)
    n_frames_rate = per_minute(sum(1 for f in normal if f["pothole_boxes"]), n_sec)
    check(n_sec > 0, f"{n_sec:.1f} s of normal road")
    make_sheet([x[2] for x in d["normal_hits"]],
               f"{SESSION} NORMAL ROAD: strongest pothole boxes, one per second, conf {CONF} "
               f"(real unlabelled potholes count as false)", OUT / "sheets" / "normal_road_boxes.jpg")

    write_csv(OUT / "frames.csv", frames)
    write_csv(OUT / "pothole_boxes.csv", d["boxes"],
              ["frame", "t", "zone", "events", "conf", "x1", "y1", "x2", "y2", "w", "h"])
    write_csv(OUT / "events_06c.csv", ev_rows)

    # ---- speed
    print(f"\nspeed test ({len(d['speed_imgs'])} road-band images, {SPEED_WARMUP} warm-up, {SPEED_RUNS} timed runs each) ...")
    try:
        speed = speed_test(model, d["speed_imgs"], device,
                           runs=SPEED_RUNS if not TESTING else 3, warmup=SPEED_WARMUP if not TESTING else 1)
    except Exception as e:
        traceback.print_exc()
        speed = []
        check(False, f"speed test failed: {type(e).__name__}: {str(e)[:300]}")
    if speed:
        write_csv(OUT / "speed.csv", speed)

    dt = timing(d["detect_ms"])
    caught_events = [r for r in ev_rows if r["frames_with_box"]]
    sure_events = [r for r in ev_rows if r["sure_06b"]]
    summary = dict(session=SESSION, video=video.name, video_source=source, video_mb=round(mb), frames_read=info.get("read"),
                   fps_header=fps, weights_sha256=sha, ultralytics=ultralytics.__version__, torch=torch.__version__,
                   gpu=gpu_name, conf=CONF, imgsz=DETECT_IMGSZ, road_band=[ROAD_TOP, ROAD_BOTTOM],
                   window=[BEFORE_S, AFTER_S], normal_margin_s=NORMAL_MARGIN_S, events=ev_rows,
                   normal=dict(seconds=round(n_sec, 1), boxes=n_boxes, boxes_per_min=n_rate, frames_with_box_per_min=n_frames_rate),
                   bump=dict(seconds=round(b_sec, 1), boxes=b_boxes, boxes_per_min=b_rate),
                   detection_pass=dict(wall_s=round(d["wall_s"]), predict_ms=dt), speed=speed, problems=problems,
                   labels=dict(all_numbers="Measured", caught_by_eye="to fill in from the sheets"))
    (OUT / "summary_06c.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\n\nSUMMARY (06c)  [RoadSens-4M session 101; labels CC BY 4.0; video frames not cleared for print]")
    print(f"YOLO11s best.pt {sha[:16]}  conf {CONF}  imgsz {DETECT_IMGSZ}  road band {ROAD_TOP:.0%}-{ROAD_BOTTOM:.0%} "
          f"of the height  ultralytics {ultralytics.__version__}  torch {torch.__version__}  {gpu_name}")
    print(f"video {video.name} ({source}): {info.get('read', 0)} frames read in order, last time "
          f"{info.get('last_t', 0):.2f} s, detection pass {d['wall_s'] / 60:.1f} min")
    print(f"\nPER EVENT [Measured]: window = label start -{BEFORE_S} s to end +{AFTER_S} s")
    print(f"{'ev':>3} {'label s':>15} {'frames':>6} {'w/ box':>6} {'boxes':>6} {'max conf':>8} {'1st box s':>9} {'06b sure':>8}")
    for r in ev_rows:
        print(f"{r['event']:>3} {r['label_start_s']:>7.2f}-{r['label_end_s']:<7.2f} {r['frames']:>6} {r['frames_with_box']:>6} "
              f"{r['boxes']:>6} {r['max_conf']:>8.2f} {str(r['first_box_s_after_start']):>9} {r['sure_06b']:>8}")
    print(f"events with at least one pothole box: {len(caught_events)} of {len(ev_rows)}; "
          f"of the {len(sure_events)} events with a sure pothole: {sum(1 for r in sure_events if r['frames_with_box'])}")
    print(f"sure potholes in events with at least one box: {sum(r['sure_06b'] for r in caught_events)} of {sum(SURE_06B)} "
          f"(upper bound; the real count out of 22 is made by eye on the sheets)")
    fmt = lambda x: "n/a" if x is None else f"{x:.1f}"
    print(f"\nNORMAL ROAD [Measured, upper bound on false alarms]: {n_sec / 60:.2f} min, {n_boxes} pothole boxes, "
          f"{fmt(n_rate)} boxes per minute, {fmt(n_frames_rate)} frames with a box per minute")
    print(f"BUMP LABELS: {b_sec / 60:.2f} min, {b_boxes} pothole boxes, {fmt(b_rate)} boxes per minute")
    print(f"\nSPEED [Measured, {gpu_name}, one image at a time, {SPEED_RUNS} runs, input 2160 x "
          f"{road_rows(EXPECT_H)[1] - road_rows(EXPECT_H)[0]} road band]:")
    for s in speed:
        print(f"  imgsz {s['imgsz']} {s['precision']}: median {s['total_median_ms']:.1f} ms per frame "
              f"(p95 {s['total_p95_ms']:.1f}), inference only {s['inference_median_ms']:.1f} ms")
    s960 = [s for s in speed if s["imgsz"] == 960 and s["precision"] == "FP32"]
    if s960:
        print(f"  960 FP32 under the option B limit of {OPTION_B_LIMIT_MS:.0f} ms: "
              f"{'YES' if s960[0]['total_median_ms'] < OPTION_B_LIMIT_MS else 'NO'}")
    print(f"\nPROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print(f"Files saved in {OUT}")
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

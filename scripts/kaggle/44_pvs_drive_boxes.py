import csv
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

TESTING = os.environ.get("IRAT_TEST") == "1"
INPUT = Path(os.environ.get("IRAT_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("IRAT_WORK", "/kaggle/working"))
VIDEO_ROOT = Path(os.environ.get("IRAT_VIDEO_ROOT", str(INPUT)))
OUT = WORK / "phase8_44"

ULTRALYTICS = "8.4.26"
NAMES = ["linear_crack", "alligator_crack", "pothole"]
POTHOLE = "pothole"
STRIDE = 1
CROP = (0.14, 0.70)
IMGSZ = 640
FLOOR = 0.10
TRACK_START_CONF = 0.30
DRIVES = (3, 6, 9)
VIDEO_NAME = "video_environment.mp4"
WEIGHTS_TAIL = "phase2_full/yolo11s/weights/best.pt"
SUMMARY_JSON = "summary_full_yolo11s.json"
SHA_PREFIX = "1a7dff2e2b086ad0"
DRIVE3_FRAMES = 24220
DRIVE3_END_S = 982.651
END_TOL_S = 0.05
PLOT_WHITE_SHARE = 0.5
EDGE_PX = 1.0
QUEUE_SIZE = 32
PROGRESS_EVERY = 2000
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def band_rows(height, crop=CROP):
    top, bottom = crop
    if not 0 <= top < bottom <= 1:
        raise ValueError("crop must satisfy 0 <= top < bottom <= 1")
    lo, hi = int(height * top), int(height * bottom)
    if hi <= lo:
        raise ValueError(f"picture height {height} is too small for the crop")
    return lo, hi


def is_detect_frame(n, stride=STRIDE):
    if stride < 1:
        raise ValueError("stride must be at least 1")
    return n % stride == 0


def detected_count(total, stride=STRIDE):
    if total < 0 or stride < 1:
        raise ValueError("total must be >= 0 and stride >= 1")
    return -(-total // stride)


def time_stats(times):
    t = np.asarray(times, dtype=float)
    if t.size == 0:
        return dict(frames=0, backwards=0, largest_gap_s=float("nan"), mean_fps=float("nan"), first_s=float("nan"), last_s=float("nan"))
    d = np.diff(t)
    span = float(t[-1] - t[0])
    return dict(frames=int(t.size), backwards=int((d <= 0).sum()), largest_gap_s=float(d.max()) if d.size else 0.0,
                mean_fps=float((t.size - 1) / span) if span > 0 else float("nan"), first_s=float(t[0]), last_s=float(t[-1]))


def white_share(img, level=240):
    a = np.asarray(img)
    if a.ndim == 2:
        return float((a >= level).mean())
    return float((a >= level).all(axis=2).mean())


def every_label(stride):
    if stride == 1:
        return "every frame"
    suffix = {2: "nd", 3: "rd"}.get(stride, "th")
    return f"every {stride}{suffix} frame"


def result_rows(n, t, xyxy, confs, cls, names):
    rows = []
    for b, c, k in zip(xyxy, confs, cls):
        rows.append(dict(frame=n, t=round(float(t), 3), cls=names[int(k)], conf=round(float(c), 4),
                         x1=round(float(b[0]), 1), y1=round(float(b[1]), 1), x2=round(float(b[2]), 1), y2=round(float(b[3]), 1)))
    return rows


def collect_shas(obj):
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


def find_files(root, test):
    hits = []
    if not Path(root).exists():
        return hits
    for dirpath, _, filenames in os.walk(root, followlinks=True):
        for f in filenames:
            p = Path(dirpath) / f
            if test(p):
                hits.append(p)
    return sorted(hits)


def find_video(root, drive):
    hits = find_files(root, lambda p: p.name == VIDEO_NAME and p.parent.name.replace(" ", "") == f"PVS{drive}")
    return hits[0] if len(hits) == 1 else None


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def get_weights():
    if os.environ.get("IRAT_WEIGHTS"):
        return Path(os.environ["IRAT_WEIGHTS"]), "testing"
    pts = find_files(INPUT, lambda p: p.as_posix().endswith(WEIGHTS_TAIL))
    jss = find_files(INPUT, lambda p: p.name == SUMMARY_JSON)
    if len(pts) != 1 or len(jss) != 1:
        sys.exit(f"Need exactly one {WEIGHTS_TAIL} and one {SUMMARY_JSON} under {INPUT}; found {len(pts)} and {len(jss)}. "
                 f"Add Input > Notebook Output Files > irat-04-train-yolo11s.")
    sha = sha256_file(pts[0])
    check(sha in collect_shas(json.loads(jss[0].read_text())), f"best.pt SHA-256 {sha[:16]} matches {SUMMARY_JSON}")
    check(sha.startswith(SHA_PREFIX), f"best.pt is the final YOLO11s (SHA-256 starts {SHA_PREFIX})")
    return pts[0], sha


def write_csv(path, rows, fields):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)


def iter_frames(cap, stride, crop, stats):
    import cv2
    stats.update(times=[], bad_frames=0, shape=None, first_white=None)
    n = 0
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        stats["times"].append(t)
        if is_detect_frame(n, stride):
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                stats["bad_frames"] += 1
                yield n, t, None
            else:
                if stats["shape"] is None:
                    stats["shape"] = [int(frame.shape[1]), int(frame.shape[0])]
                lo, hi = band_rows(frame.shape[0], crop)
                if stats["first_white"] is None:
                    stats["first_white"] = white_share(frame)
                yield n, t, frame[lo:hi].copy()
        n += 1
    stats["frames"] = n


def reader(video, stride, crop, out_q, stats):
    import cv2
    try:
        cap = cv2.VideoCapture(str(video))
        stats["opened"] = cap.isOpened()
        if not cap.isOpened():
            return
        stats["header_frames"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stats["header_fps"] = float(cap.get(cv2.CAP_PROP_FPS))
        for item in iter_frames(cap, stride, crop, stats):
            out_q.put(item)
        cap.release()
    except Exception as e:
        stats["error"] = f"{type(e).__name__}: {e}"
    finally:
        out_q.put(None)


def detect_drive(model, device, video, names, stride=STRIDE, crop=CROP, imgsz=IMGSZ, floor=FLOOR, progress=PROGRESS_EVERY):
    q = queue.Queue(maxsize=QUEUE_SIZE)
    stats = {}
    th = threading.Thread(target=reader, args=(video, stride, crop, q, stats), daemon=True)
    t0 = time.time()
    th.start()
    frame_rows, box_rows = [], []
    done = 0
    while True:
        item = q.get()
        if item is None:
            break
        n, t, band = item
        if band is None:
            frame_rows.append(dict(frame=n, t=round(t, 3), ok=0, band_w="", band_h="", boxes=0, potholes=0))
            continue
        r = model.predict(band, imgsz=imgsz, conf=floor, device=device, verbose=False)[0]
        rows = result_rows(n, t, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy(), names)
        box_rows += rows
        frame_rows.append(dict(frame=n, t=round(t, 3), ok=1, band_w=band.shape[1], band_h=band.shape[0], boxes=len(rows),
                               potholes=sum(x["cls"] == POTHOLE for x in rows)))
        done += 1
        if progress and done % progress == 0:
            print(f"  {done} frames detected, video time {t:.0f} s, {time.time() - t0:.0f} s so far")
    th.join(timeout=60)
    stats["wall_s"] = round(time.time() - t0, 1)
    return frame_rows, box_rows, stats


def drive_checks(drive, frame_rows, box_rows, stats):
    ts = time_stats(stats.get("times", []))
    check("error" not in stats, f"drive {drive}: reader " + stats.get("error", "ran to the end"))
    check(stats.get("opened", False), f"drive {drive}: OpenCV opened the video")
    check(ts["backwards"] == 0, f"drive {drive}: {ts['backwards']} frame times not going forwards")
    check(stats.get("bad_frames", 1) == 0, f"drive {drive}: {stats.get('bad_frames')} frames that could not be decoded")
    check(ts["frames"] == stats.get("header_frames"), f"drive {drive}: {ts['frames']:,} frames read, video header says {stats.get('header_frames')}")
    print(f"  drive {drive}: {ts['mean_fps']:.2f} frames per second on average, largest gap between frames {ts['largest_gap_s']:.3f} s, last frame {ts['last_s']:.3f} s")
    check(len(frame_rows) == detected_count(ts["frames"], STRIDE), f"drive {drive}: {len(frame_rows):,} frames detected = {every_label(STRIDE)} of {ts['frames']:,}")
    idx = [r["frame"] for r in frame_rows]
    check(bool(idx) and idx[0] == 0 and all(b - a == STRIDE for a, b in zip(idx, idx[1:])), f"drive {drive}: detected frames are 0, {STRIDE}, {2 * STRIDE}, ... in order")
    check(len(box_rows) > 0, f"drive {drive}: {len(box_rows):,} boxes of any class at conf >= {FLOOR} (zero means the wrong video or a broken detector)")
    fw = stats.get("first_white")
    check(fw is not None and fw <= PLOT_WHITE_SHARE, f"drive {drive}: first picture is not a sensor plot (white share {fw if fw is None else round(fw, 2)}; plot limit {PLOT_WHITE_SHARE})")
    if box_rows:
        w, h = frame_rows[0]["band_w"], frame_rows[0]["band_h"]
        inside = all(-EDGE_PX <= b["x1"] < b["x2"] <= w + EDGE_PX and -EDGE_PX <= b["y1"] < b["y2"] <= h + EDGE_PX for b in box_rows)
        check(inside, f"drive {drive}: every box lies inside the {w} x {h} road band")
        check(min(b["conf"] for b in box_rows) >= FLOOR - 1e-4 and max(b["conf"] for b in box_rows) <= 1.0, f"drive {drive}: every confidence between {FLOOR} and 1")
    if drive == DRIVES[0] and not TESTING:
        check(ts["frames"] == DRIVE3_FRAMES, f"drive {drive}: {ts['frames']:,} frames (expected {DRIVE3_FRAMES:,}, measured by script 42)")
        check(abs(ts["last_s"] - DRIVE3_END_S) <= END_TOL_S, f"drive {drive}: last frame at {ts['last_s']:.3f} s (expected {DRIVE3_END_S} s)")
    return ts


def main():
    os.environ["WANDB_MODE"] = "disabled"
    OUT.mkdir(parents=True, exist_ok=True)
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
    print(f"opencv {cv2.__version__}, ultralytics {ultralytics.__version__}, {gpu_name}")

    weights, sha = get_weights()
    model = YOLO(str(weights))
    names = [model.names[i] for i in sorted(model.names)]
    check(TESTING or names == NAMES, f"classes {names}")
    check(FLOOR <= TRACK_START_CONF, f"boxes kept down to conf {FLOOR} (tracks start at {TRACK_START_CONF})")

    t_all = time.time()
    rows_out = []
    for drive in DRIVES:
        video = find_video(VIDEO_ROOT, drive)
        if video is None:
            check(False, f"drive {drive}: exactly one {VIDEO_NAME} in a folder called PVS {drive} under {VIDEO_ROOT}")
            continue
        print(f"\ndrive {drive}: {video} ({video.stat().st_size / 1e6:.0f} MB)")
        frame_rows, box_rows, stats = detect_drive(model, device, video, names)
        ts = drive_checks(drive, frame_rows, box_rows, stats)
        write_csv(OUT / f"frames_44_drive{drive}.csv", frame_rows, ["frame", "t", "ok", "band_w", "band_h", "boxes", "potholes"])
        write_csv(OUT / f"boxes_44_drive{drive}.csv", box_rows, ["frame", "t", "cls", "conf", "x1", "y1", "x2", "y2"])
        pot = [b for b in box_rows if b["cls"] == POTHOLE]
        pot30 = [b for b in pot if b["conf"] >= TRACK_START_CONF]
        row = dict(drive=drive, frames=ts["frames"], first_s=round(ts["first_s"], 3), last_s=round(ts["last_s"], 3), mean_fps=round(ts["mean_fps"], 3),
                   largest_gap_s=round(ts["largest_gap_s"], 4), backwards=ts["backwards"], header_frames=stats.get("header_frames"),
                   width=(stats.get("shape") or [0, 0])[0], height=(stats.get("shape") or [0, 0])[1],
                   detected_frames=len(frame_rows), boxes_floor=len(box_rows), potholes_floor=len(pot), potholes_030=len(pot30),
                   frames_with_pothole_030=len({b["frame"] for b in pot30}), wall_s=stats["wall_s"])
        rows_out.append(row)
        print(f"  {ts['frames']:,} frames read, {len(frame_rows):,} detected, {len(box_rows):,} boxes ({len(pot30):,} potholes at conf >= {TRACK_START_CONF}), {stats['wall_s']:.0f} s")

    check(len(rows_out) == len(DRIVES), f"{len(rows_out)} of {len(DRIVES)} drives done")
    if rows_out:
        write_csv(OUT / "drives_44.csv", rows_out, list(rows_out[0]))
    summary = dict(script="44", best_pt_sha256=sha, stride=STRIDE, crop=list(CROP), imgsz=IMGSZ, conf_floor=FLOOR, gpu=gpu_name,
                   opencv=cv2.__version__, ultralytics=ultralytics.__version__, drives=rows_out, wall_min=round((time.time() - t_all) / 60, 1),
                   problems=problems, labels="boxes and frame times Measured; conf floor, stride and crop Assumed (design D5, D13)", video=VIDEO_NAME)
    (OUT / "summary_44.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\n\nSUMMARY (44)  PVS drive boxes for the demo replay  [Measured]")
    print(f"YOLO11s {sha[:16]}  imgsz {IMGSZ}  {every_label(STRIDE)}  road band {CROP[0]} to {CROP[1]}  boxes from conf {FLOOR}  {gpu_name}  {(time.time() - t_all) / 60:.1f} min")
    print(f"{'drive':>5} {'frames':>7} {'last s':>8} {'fps':>7} {'gap s':>6} {'detected':>8} {'boxes':>7} {'pothole>=.30':>12} {'frames w/ pothole':>17} {'wall s':>6}")
    for r in rows_out:
        print(f"{r['drive']:>5} {r['frames']:>7} {r['last_s']:>8.2f} {r['mean_fps']:>7.2f} {r['largest_gap_s']:>6.3f} {r['detected_frames']:>8} {r['boxes_floor']:>7} "
              f"{r['potholes_030']:>12} {r['frames_with_pothole_030']:>17} {r['wall_s']:>6.0f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print(f"Files saved in {OUT}")
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

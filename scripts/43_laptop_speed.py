import argparse
import hashlib
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import demo as D

VIDEO = C.DEMO_DIR / "pvs" / f"drive_{C.DEMO_DRIVE}" / "video_environment.mp4"
FRAMES = C.DEMO_DIR / f"pvs{C.DEMO_DRIVE}_frames.csv.gz"
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def weights_status(path, yolo11s_prefix, yolov8s_prefix):
    path = Path(path)
    if not path.exists():
        return "missing", ""
    sha = sha256_file(path)
    if sha.startswith(yolo11s_prefix):
        return "yolo11s", sha
    if sha.startswith(yolov8s_prefix):
        return "yolov8s_minor", sha
    return "other", sha


def crop_rows(height, top, bottom):
    if not 0 <= top < bottom <= 1:
        raise ValueError("crop must satisfy 0 <= top < bottom <= 1")
    lo, hi = int(height * top), int(height * bottom)
    if hi <= lo:
        raise ValueError(f"picture height {height} is too small for the crop")
    return lo, hi


def mean_step_ms(video_s):
    v = np.asarray(video_s, dtype=float)
    if v.size < 2 or v[-1] <= v[0]:
        raise ValueError("need at least two increasing frame times")
    return float((v[-1] - v[0]) / (v.size - 1) * 1000.0)


def budget_ms(stride, step_ms):
    if stride < 1:
        raise ValueError("stride must be at least 1")
    if step_ms <= 0:
        raise ValueError("frame step must be positive")
    return step_ms * stride


def every_label(stride):
    if stride == 1:
        return "every frame"
    suffix = {2: "nd", 3: "rd"}.get(stride, "th")
    return f"every {stride}{suffix} frame"


def frames_needed(start, warmup, n, stride):
    return start + (warmup + n) * stride


def summarise(values):
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        raise ValueError("no timings to summarise")
    return dict(median=float(np.median(v)), p95=float(np.percentile(v, 95)), mean=float(v.mean()), max=float(v.max()))


def step_at_stride(step_ms, measured_stride, target_stride, grab_ms):
    return np.asarray(step_ms, dtype=float) + (target_stride - measured_stride) * grab_ms


def verdict(median_ms, stride, step_ms):
    return "LIVE POSSIBLE" if median_ms <= budget_ms(stride, step_ms) else "REPLAY ONLY"


def slowdown(median_ms, stride, step_ms):
    return max(1.0, median_ms / budget_ms(stride, step_ms))


def time_stream(cap, model, band, start, warmup, n, stride, imgsz, conf, device, clock=time.perf_counter):
    for _ in range(start):
        if not cap.grab():
            raise RuntimeError(f"the video ended while skipping to frame {start:,}")
    rows, confs = [], []
    for i in range(warmup + n):
        grab_ms = 0.0
        for _ in range(stride):
            t = clock()
            ok = cap.grab()
            grab_ms += (clock() - t) * 1000.0
            if not ok:
                raise RuntimeError(f"the video ended after {start + i * stride:,} frames, before {warmup + n} timed frames were read")
        t = clock()
        ok, frame = cap.retrieve()
        if not ok or frame is None:
            raise RuntimeError(f"could not decode the frame at step {i}")
        lo, hi = band(frame.shape[0])
        picture = np.ascontiguousarray(frame[lo:hi])
        read_ms = (clock() - t) * 1000.0
        t = clock()
        result = model.predict(picture, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        detect_ms = (clock() - t) * 1000.0
        if i < warmup:
            continue
        scores = [float(x) for x in result.boxes.conf]
        confs.extend(scores)
        sp = getattr(result, "speed", None) or {}
        rows.append(dict(step=i - warmup, grab_ms=grab_ms, read_crop_ms=read_ms, detect_ms=detect_ms, step_ms=grab_ms + read_ms + detect_ms,
                         preprocess_ms=sp.get("preprocess", np.nan), inference_ms=sp.get("inference", np.nan),
                         postprocess_ms=sp.get("postprocess", np.nan), boxes=len(scores)))
    return pd.DataFrame(rows), confs


def short(path):
    try:
        return str(Path(path).relative_to(C.ROOT))
    except ValueError:
        return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(C.YOLO11S_WEIGHTS))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    t_all = time.time()

    status, sha = weights_status(args.weights, C.YOLO11S_SHA_PREFIX, C.YOLOV8S_SHA_PREFIX)
    if status == "missing":
        sys.exit(f"Missing file: {args.weights}\nDownload best.pt from the Output tab of the Kaggle notebook joeljohn77/irat-04-train-yolo11s "
                 f"(phase2_full/yolo11s/weights/best.pt) and save it as {C.YOLO11S_WEIGHTS}")
    if status == "yolov8s_minor":
        sys.exit(f"{args.weights} is the minor project's YOLOv8s (SHA-256 {sha[:16]}), not the YOLO11s the demo uses (SHA-256 starts {C.YOLO11S_SHA_PREFIX}). "
                 f"Its speed would not be the demo's speed. Download the YOLO11s best.pt from the Output tab of joeljohn77/irat-04-train-yolo11s "
                 f"and save it as {C.YOLO11S_WEIGHTS}")
    if status != "yolo11s":
        sys.exit(f"{args.weights} has SHA-256 {sha[:16]}, expected {C.YOLO11S_SHA_PREFIX}. Not the demo's YOLO11s.")
    if not VIDEO.exists() or not FRAMES.exists():
        sys.exit(f"Missing file: {VIDEO if not VIDEO.exists() else FRAMES} (script 42 writes both)")

    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO

    if args.device == "auto":
        device = 0 if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    on_gpu = device != "cpu"
    name = torch.cuda.get_device_name(0) if on_gpu else (platform.processor() or platform.machine())
    print(f"weights {short(args.weights)}  SHA-256 {sha[:16]}")
    print(f"device {'cuda:0' if on_gpu else 'cpu'}  {name}  logical cores {os.cpu_count()}  torch threads {torch.get_num_threads()}")
    print(f"torch {torch.__version__}  ultralytics {ultralytics.__version__}  opencv {cv2.__version__}  python {platform.python_version()}  {platform.system()} {platform.release()}")
    print("Run it plugged in, in the high performance power mode, with other programs closed.")
    check(True, f"weights are the YOLO11s of notebook irat-04-train-yolo11s (SHA-256 starts {C.YOLO11S_SHA_PREFIX})")

    model = YOLO(str(args.weights))
    cap = cv2.VideoCapture(str(VIDEO))
    check(cap.isOpened(), f"video opened: {short(VIDEO)}")
    header_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    need = frames_needed(C.DEMO_SPEED_START_FRAME, C.DEMO_SPEED_WARMUP, C.DEMO_SPEED_FRAMES, C.DEMO_FRAME_STRIDE)
    frame_table = pd.read_csv(FRAMES, usecols=["video_s"])
    step_ms = mean_step_ms(frame_table["video_s"])
    median_step_ms = float(np.median(np.diff(frame_table["video_s"])) * 1000.0)
    check(header_frames == len(frame_table), f"video has {header_frames:,} frames, script 42's frame table has {len(frame_table):,}; picture {width} x {height}")
    print(f"frame spacing in the video: mean {step_ms:.1f} ms ({1000.0 / step_ms:.2f} frames per second), median {median_step_ms:.1f} ms; the live budget uses the mean")
    check(need <= header_frames, f"the test reads {need:,} frames in order from the start, no seeking (video has {header_frames:,})")
    lo, hi = crop_rows(height, *C.DEMO_CROP)
    print(f"crop rows {lo} to {hi} of {height} ({C.DEMO_CROP[0]} to {C.DEMO_CROP[1]}), detector image size {C.DEMO_IMGSZ}, conf {C.YOLO_CONF}")
    print(f"skipping {C.DEMO_SPEED_START_FRAME:,} frames by reading them (about 1 to 2 minutes), then {C.DEMO_SPEED_WARMUP} warm-up and {C.DEMO_SPEED_FRAMES} timed frames, {every_label(C.DEMO_FRAME_STRIDE)} ...")

    t0 = time.time()
    table, confs = time_stream(cap, model, lambda h: crop_rows(h, *C.DEMO_CROP), C.DEMO_SPEED_START_FRAME, C.DEMO_SPEED_WARMUP, C.DEMO_SPEED_FRAMES,
                               C.DEMO_FRAME_STRIDE, C.DEMO_IMGSZ, C.YOLO_CONF, device)
    cap.release()
    print(f"timing took {time.time() - t0:.0f} s")

    check(len(table) == C.DEMO_SPEED_FRAMES, f"{len(table)} timed frames after {C.DEMO_SPEED_WARMUP} warm-up frames")
    check(bool(np.isfinite(table[["grab_ms", "read_crop_ms", "detect_ms", "step_ms"]].to_numpy()).all() and (table["detect_ms"] > 0).all()), "every timing is a positive number")
    check(all(c >= C.YOLO_CONF for c in confs), f"every box has confidence >= {C.YOLO_CONF} ({len(confs)} boxes, lowest {min(confs) if confs else float('nan'):.3f})")

    det = summarise(table["detect_ms"])
    grab_median = float(table["grab_ms"].median() / C.DEMO_FRAME_STRIDE)
    parts = {k: float(table[f"{k}_ms"].median()) for k in ("preprocess", "inference", "postprocess")}
    steps = {s: step_at_stride(table["step_ms"], C.DEMO_FRAME_STRIDE, s, grab_median) for s in C.DEMO_SPEED_STRIDES}
    out = {s: summarise(v) for s, v in steps.items()}
    verdicts = {s: verdict(out[s]["median"], s, step_ms) for s in C.DEMO_SPEED_STRIDES}
    over = {s: float((steps[s] > budget_ms(s, step_ms)).mean()) for s in C.DEMO_SPEED_STRIDES}

    print("\nSUMMARY (43)  laptop speed of YOLO11s on cropped PVS drive 3 frames  [Measured]")
    print(f"device: {'cuda:0' if on_gpu else 'cpu'}  {name}")
    print(f"detector only, one frame at a time: median {det['median']:.1f} ms, p95 {det['p95']:.1f} ms, mean {det['mean']:.1f} ms, max {det['max']:.1f} ms")
    print(f"  median parts: preprocess {parts['preprocess']:.1f} ms, inference {parts['inference']:.1f} ms, postprocess {parts['postprocess']:.1f} ms")
    print(f"reading and decoding: {grab_median:.1f} ms per frame read, {table['read_crop_ms'].median():.1f} ms to decode and crop the frame that is detected")
    print(f"boxes per detected frame at conf {C.YOLO_CONF}: mean {table['boxes'].mean():.2f}")
    for s in C.DEMO_SPEED_STRIDES:
        o = out[s]
        label = " (measured)" if s == C.DEMO_FRAME_STRIDE else f" (stride {C.DEMO_FRAME_STRIDE} step plus {s - C.DEMO_FRAME_STRIDE} more frame read{'s' if s - C.DEMO_FRAME_STRIDE > 1 else ''})"
        print(f"{every_label(s)}{label}: one step = {s} frame read{'s' if s > 1 else ''} + crop + detect: median {o['median']:.1f} ms, p95 {o['p95']:.1f} ms, "
              f"budget {budget_ms(s, step_ms):.1f} ms, steps over budget {over[s]:.1%} -> {verdicts[s]}")
    s0 = C.DEMO_FRAME_STRIDE
    if verdicts[s0] == "REPLAY ONLY":
        print(f"at stride {s0} the live run would play at 1 / {slowdown(out[s0]['median'], s0, step_ms):.2f} of real time (paced by stored frame times, nothing dropped), or the demo uses replay")
    print(f"first laptop speed number of the project: median {det['median']:.1f} ms per detected frame (the T4 number, 13.5 ms, is not comparable)")

    D.write_json(C.DEMO_SPEED_RESULTS / "summary_43.json", dict(
        script="43", label="Measured", weights_sha256=sha, device="cuda:0" if on_gpu else "cpu", device_name=name,
        torch=torch.__version__, ultralytics=ultralytics.__version__, opencv=cv2.__version__, cores=os.cpu_count(),
        start_frame=C.DEMO_SPEED_START_FRAME, warmup=C.DEMO_SPEED_WARMUP, frames=len(table), stride=C.DEMO_FRAME_STRIDE, imgsz=C.DEMO_IMGSZ,
        conf=C.YOLO_CONF, crop=list(C.DEMO_CROP), detect=det, parts_median_ms=parts, grab_ms_per_frame=grab_median,
        read_crop_median_ms=float(table["read_crop_ms"].median()), boxes_mean=float(table["boxes"].mean()),
        frame_step_mean_ms=step_ms, frame_step_median_ms=median_step_ms, frames_in_video=len(frame_table),
        strides={str(s): dict(out[s], budget_ms=budget_ms(s, step_ms), over_budget_share=over[s], verdict=verdicts[s]) for s in C.DEMO_SPEED_STRIDES},
        problems=problems))
    C.DEMO_SPEED_RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(C.DEMO_SPEED_RESULTS / "times_43.csv", index=False)
    print(f"saved to {short(C.DEMO_SPEED_RESULTS)}")
    print(f"\nminutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

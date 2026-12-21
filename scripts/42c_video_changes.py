import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "data" / "processed" / "demo" / "pvs" / "drive_3" / "video_dataset_left.mp4"
OUT = ROOT / "results" / "phase8_42_demo_files"
DEFAULT_LIMIT = 6000


def small(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (192, 108), interpolation=cv2.INTER_AREA).astype(np.int16)


def read_diffs(path, limit):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"Cannot open {path}")
    diffs, times, prev = [], [], None
    while limit is None or len(diffs) < limit:
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        cur = small(frame)
        if prev is not None:
            diffs.append(float(np.abs(cur - prev).mean()))
            times.append(t)
        prev = cur
    cap.release()
    return np.asarray(times), np.asarray(diffs)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = Path(args[0]) if args else VIDEO
    limit = None if "--all" in sys.argv else DEFAULT_LIMIT
    if not path.exists():
        sys.exit(f"Missing {path}")
    times, d = read_diffs(path, limit)
    if len(d) == 0:
        sys.exit("No frames read")
    span = times[-1] - times[0]
    print("SUMMARY (42c)  how many frames really change")
    print(f"frames compared {len(d):,} over {span:.2f} s of container time")
    print("difference to the frame before (mean grey level, 0 to 255):")
    for th in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0):
        print(f"  above {th:<5}: {int((d > th).sum()):>7,} frames  ({(d > th).mean() * 100:5.1f}%)")
    print(f"quantiles 10/25/50/75/90/99: {[round(float(np.quantile(d, q)), 3) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)]}")
    print(f"first 48 differences: {[round(float(x), 2) for x in d[:48]]}")
    hist, edges = np.histogram(np.log10(d + 1e-4), bins=14, range=(-4, 3))
    print("histogram of log10(difference):")
    for h, lo in zip(hist, edges[:-1]):
        print(f"  10^{lo:+.1f}  {int(h):>7,}  {'#' * int(60 * h / max(hist.max(), 1))}")
    if limit is None:
        OUT.mkdir(parents=True, exist_ok=True)
        np.savetxt(OUT / "frame_diffs_42c.csv", np.column_stack([times, d]), delimiter=",", header="video_s,diff", comments="", fmt="%.5f")
        print(f"saved {OUT / 'frame_diffs_42c.csv'}")


if __name__ == "__main__":
    main()

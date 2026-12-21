import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "data" / "processed" / "demo" / "pvs" / "drive_3" / "video_dataset_left.mp4"
FIRST = 600


def small(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (64, 36), interpolation=cv2.INTER_AREA)


def opencv_part(backend):
    cap = cv2.VideoCapture(str(VIDEO), backend) if backend is not None else cv2.VideoCapture(str(VIDEO))
    name = cap.getBackendName() if cap.isOpened() else "not opened"
    print(f"\nOpenCV backend {name}: header frames {int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):,}, fps {cap.get(cv2.CAP_PROP_FPS):.3f}, "
          f"picture {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))} x {int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    times, prev, same, shown = [], None, 0, []
    for _ in range(FIRST):
        ok, frame = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        cur = small(frame)
        if prev is not None and np.abs(cur.astype(int) - prev.astype(int)).mean() < 0.01:
            same += 1
        prev = cur
        times.append(t)
    cap.release()
    print(f"first {len(times)} frames: times {[round(x, 3) for x in times[:12]]}")
    print(f"steps between times: min {np.diff(times).min():.4f} s, max {np.diff(times).max():.4f} s, distinct {len(set(np.round(np.diff(times), 4)))}")
    print(f"frames identical to the one before: {same} of {len(times) - 1}")
    return len(times), same


def av_part():
    try:
        import av
    except ImportError:
        print("\nPyAV not installed (pip install av)")
        return None
    pts = []
    with av.open(str(VIDEO)) as c:
        s = c.streams.video[0]
        base = float(s.time_base)
        info = (s.codec_context.name, s.average_rate, s.base_rate, s.time_base, s.frames)
        for p in c.demux(s):
            if p.pts is not None:
                pts.append(p.pts * base)
    pts = np.sort(np.asarray(pts))
    print(f"\nPyAV: codec {info[0]}, average rate {info[1]}, base rate {info[2]}, time base {info[3]}, stream frames {info[4]}")
    print(f"packets with a time: {len(pts):,}, first {pts[0]:.3f} s, last {pts[-1]:.3f} s")
    if len(pts) > 1:
        d = np.diff(pts)
        print(f"steps: min {d.min():.4f} s, median {np.median(d):.4f} s, max {d.max():.4f} s; average {(len(pts) - 1) / (pts[-1] - pts[0]):.2f} per second")
        print(f"first 12 packet times: {[round(float(x), 3) for x in pts[:12]]}")
    return len(pts)


def main():
    if not VIDEO.exists():
        sys.exit(f"Missing {VIDEO}")
    print("SUMMARY (42b)  video diagnosis")
    print(f"file {VIDEO.name}, {VIDEO.stat().st_size / 1e6:,.0f} MB; OpenCV {cv2.__version__}")
    opencv_part(None)
    av_part()


if __name__ == "__main__":
    main()

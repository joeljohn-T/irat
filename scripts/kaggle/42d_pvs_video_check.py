import hashlib
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

ROOT = next((a for a in sys.argv[1:] if os.path.isdir(a)), "/kaggle/input")
NAME = "video_dataset_left.mp4"
DRIVE_DIR = "PVS 3"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def packet_times(path):
    if shutil.which("ffprobe") is None:
        return None
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    return np.sort(np.asarray([float(x) for x in out if x not in ("", "N/A")]))


def opencv_times(path, limit=2000):
    cap = cv2.VideoCapture(path)
    header = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    t = []
    while len(t) < limit:
        if not cap.grab():
            break
        t.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    cap.release()
    return header, fps, np.asarray(t)


def main():
    found = []
    for d, _, files in os.walk(ROOT):
        if NAME in files and os.path.basename(d) == DRIVE_DIR:
            found.append(os.path.join(d, NAME))
    print("SUMMARY (42d)  PVS video on Kaggle")
    print(f"OpenCV {cv2.__version__}; {len(found)} file(s) named {NAME} in a folder called {DRIVE_DIR} under {ROOT}")
    for p in sorted(found):
        print(f"\n{p}")
        print(f"  size {os.path.getsize(p):,} bytes")
        print(f"  sha256 {sha256_file(p)}")
        header, fps, t = opencv_times(p)
        print(f"  OpenCV header frames {header:,}, fps {fps:.3f}, first 8 times {[round(float(x), 3) for x in t[:8]]}")
        if len(t) > 1:
            d = np.diff(t)
            print(f"  OpenCV first {len(t)} frames: step min {d.min():.4f}, median {np.median(d):.4f}, max {d.max():.4f} s")
        pk = packet_times(p)
        if pk is None:
            print("  ffprobe not found")
        else:
            d = np.diff(pk)
            print(f"  ffprobe packets {len(pk):,}, last {pk[-1]:.3f} s, step min {d.min():.4f}, median {np.median(d):.4f}, max {d.max():.4f} s, average {(len(pk) - 1) / (pk[-1] - pk[0]):.2f} per second")


if __name__ == "__main__":
    main()

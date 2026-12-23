import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import clips as K
from irat import config as C

problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def cut(video, wanted):
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Cannot open {video}")
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if size != C.RS_DEMO_FRAME:
        sys.exit(f"The video is {size[0]} x {size[1]}, {C.RS_DEMO_FRAME[0]} x {C.RS_DEMO_FRAME[1]} expected")
    fps = cap.get(cv2.CAP_PROP_FPS)
    lo, hi = K.band_rows(size[1])
    small = K.small_size(size[0], hi - lo)
    owner = {f: c for c, fr in wanted.items() for f in fr["frame"]}
    stop = max(owner)
    writers, rows, bad = {}, {c: [] for c in wanted}, 0
    start = time.time()
    n = 0
    while n <= stop and cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        clip = owner.get(n)
        if clip is not None:
            ok, img = cap.retrieve()
            if not ok:
                bad += 1
            else:
                if clip not in writers:
                    writers[clip] = cv2.VideoWriter(str(K.video_file(clip)), cv2.VideoWriter_fourcc(*"mp4v"), fps, small)
                    if not writers[clip].isOpened():
                        sys.exit(f"Cannot write {K.video_file(clip)}")
                writers[clip].write(cv2.resize(img[lo:hi], small, interpolation=cv2.INTER_AREA))
                rows[clip].append((n, round(t, 3)))
        n += 1
        if n % 1000 == 0:
            print(f"  {n:,} of {stop + 1:,} frames read, {time.time() - start:.0f} s")
    for w in writers.values():
        w.release()
    cap.release()
    return {c: pd.DataFrame(r, columns=["frame", "t"]) for c, r in rows.items()}, bad, n


def main():
    start = time.time()
    gone = [str(p) for p in K.saved_files() if not p.exists()]
    video = K.source_video()
    if video is None:
        gone.append(f"one .mp4 in {C.RS_DEMO_VIDEO_DIR}")
    if gone:
        sys.exit("Missing: " + "; ".join(gone))
    C.RS_DEMO_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Reading {video.name}, {video.stat().st_size / 1e9:.2f} GB")
    wanted = {c: K.clip_frames(c) for c in C.RS_DEMO_CLIPS}
    lo, hi = K.band_rows(C.RS_DEMO_FRAME[1])
    check(all((fr["band_h"] == hi - lo).all() and (fr["band_w"] == C.RS_DEMO_FRAME[0]).all() for fr in wanted.values()), f"road band {C.RS_DEMO_FRAME[0]} x {hi - lo}, as in the saved boxes")
    check(all((fr["session"] == C.RS_DEMO_SESSION).all() for fr in wanted.values()), f"both clips come from session {C.RS_DEMO_SESSION}")
    got, bad, read = cut(video, wanted)
    check(bad == 0, f"{read:,} frames read, {bad} could not be decoded")
    summary = dict(script="48", video=video.name, clips={}, problems=problems)
    for c, fr in wanted.items():
        g = got[c]
        same = g["frame"].tolist() == fr["frame"].tolist()
        check(same, f"{c}: {len(g):,} of {len(fr):,} frames written")
        off = float((g["t"] - fr["t"]).abs().max()) if same else float("nan")
        check(same and off <= C.RS_DEMO_TIME_TOL_S, f"{c}: largest time difference from the saved boxes {off * 1000:.1f} ms")
        g.to_csv(K.times_file(c), index=False)
        clip = K.Clip.load(c)
        reader = K.R.FrameReader(K.video_file(c))
        wrong = K.video_problems(reader, clip)
        last = reader.read_to(len(fr) - 1)
        reader.close()
        check(not wrong and last is not None, f"{c}: the clip opens and its last frame reads" + ("" if not wrong else ": " + "; ".join(wrong)))
        end = clip.state(clip.end_s)
        mb = K.video_file(c).stat().st_size / 1e6
        summary["clips"][c] = dict(frames=len(g), seconds=round(clip.end_s, 2), mb=round(mb, 1), clear=end["clear"], found=end["found"], counted=end["counted"], false=end["false"])
    (C.RS_DEMO_DIR / "summary_48.json").write_text(json.dumps(summary, indent=2))
    print("\nSUMMARY (48)  RoadSens-4M session 101, two clips for the dashboard [Measured]")
    for c, s in summary["clips"].items():
        print(f"{c}: {s['frames']:,} frames, {s['seconds']} s, {s['mb']} MB; {s['found']} of {s['clear']} clear potholes found, {s['counted']} counted, {s['false']} false")
    print(f"{(time.time() - start) / 60:.1f} min")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

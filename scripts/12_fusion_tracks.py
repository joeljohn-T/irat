# ---------------------------------------------------------------------------
# IRAT major project | Tier 1 (Detect) | Phase 3, fusion: tracker on whole drives
# 12_fusion_tracks.py
#
# What it does: runs the tracker that script 06 chose (run 3, "inside filter + any third") over the
#   boxes that script 11 saved for each of the 14 RoadSens-4M drives, and writes one row per track.
#   Script 13 turns these tracks into a camera score per 2 s window. No model, no video, no GPU,
#   no IMU data and no labels are read here.
#   Per session:
#     - frames and boxes from script 11 (frames_11.csv, detections_11.csv), frames with ok = 0 left out
#     - boxes more than 70% inside a stronger box are dropped (INSIDE_FRAC, as in 06)
#     - tracker: start and continue at 0.30 (YOLO_CONF), up to 30 lost frames, a new track needs a
#       second box on the very next frame (same settings as the chosen 06 setting)
#     - each track keeps: first and last frame time, frames, highest and mean box score, its place
#       (left / centre / right third of the road band, as in 06), and its last box
#   Checks (no labels needed):
#     - all 14 sessions present, frame numbers rise, frame times never go backwards
#     - frames and boxes counted here equal the counts script 11 wrote in sessions_11.csv
#     - every box lies on a frame that script 11 read (no stray boxes)
#     - every track has at least 2 frames, t0 <= t1, scores between 0.30 and 1, and it lies inside
#       the session's frame times
#     - the tracker settings here equal the ones saved by script 06 (summary_06.json)
#     - 06e's boxes (clips T1, T2, X1 to X6 and the others in clips_06e.csv) are compared with the
#       boxes script 11 found on the same frames: frame times within 0.002 s, and at least 95% of
#       06e's boxes with score 0.30 or more must have a box in script 11 within BOX_PX pixels and
#       BOX_CONF score (95%, 2 px and 0.02 are Assumed: the same detector can differ a little
#       between runs). The share found is reported.
#   Sessions in FUSION_NO_VIDEO (99: video removed from Google Drive) are left out.
#   Session 101 note: the tracker settings were chosen on clips T1 and T2 of session 101, so session
#   101 is not fully unseen by the camera side. Script 13 reports results with and without it.
#
# Inputs (laptop): data/processed/roadsens4m_check/11/phase3_11/ (from the Kaggle run of script 11) and, if
#   present, phase3_11_99 etc. next to it (re-runs of sessions whose Drive download failed; all are read),
#   data/processed/roadsens4m_check/06e/phase2_06e/ (frames_06e.csv, detections_06e.csv, clips_06e.csv),
#   results/phase2_06_run3/summary_06.json
#
# How to run (laptop, from D:\irat-major, inside .venv):
#     python scripts/12_fusion_tracks.py
#   Needs only the standard library plus the project files. Takes a few minutes (about 87,500 frames).
#
# Expected output in results/phase3_12_tracks/: tracks_12.csv, sessions_12.csv, summary_12.json.
#   End of run: "ALL CHECKS PASSED". Look for: 13 sessions (99 left out), the box match share against 06e (95% or
#   more), and the number of tracks per session (a few to a few hundred; no session with zero boxes
#   0.30 or more should have a track).
# Paste back: the block from SUMMARY to the end.
# ---------------------------------------------------------------------------
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config  # noqa: E402
from irat import tracking as tk  # noqa: E402

DIR_11 = ROOT / "data" / "processed" / "roadsens4m_check" / "11" / "phase3_11"
DIR_11_EXTRA = DIR_11.parent                 # phase3_11_99 etc.: re-runs of sessions whose download failed
DIR_06E = ROOT / "data" / "processed" / "roadsens4m_check" / "06e" / "phase2_06e"
SUMMARY_06 = ROOT / "results" / "phase2_06_run3" / "summary_06.json"
OUT = ROOT / "results" / "phase3_12_tracks"

# Tracker settings = the setting chosen in script 06 run 3 ("inside filter + any third")
SETTING_NAME = "inside filter + any third"
HIGH = config.YOLO_CONF                     # tracks start and continue at 0.30
LOW = HIGH
INSIDE_FRAC = 0.7
MAX_LOST = 30
CONFIRM_WITHIN = 1
MATCH_NEW = 0.7
NEW_BUFFER = 0.0

TIME_TOL_S = 0.002                          # 06e frame time vs script 11 frame time
BOX_PX = 2.0                                # [Assumed] box corners may differ by this many pixels
BOX_CONF = 0.02                             # [Assumed] and the score by this much
MIN_MATCH_SHARE = 0.95                      # [Assumed]
TRACK_FIELDS = ["session", "track", "t0", "t1", "frames", "max_score", "mean_score", "place",
                "last_x1", "last_y1", "last_x2", "last_y2", "band_w"]


# ---------------- pure functions (tested in tests/test_fusion_tracks.py) ----------------
def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)


def run_dirs(main_dir, extra_parent):
    """The main run folder plus every folder next to it named like it with a suffix (phase3_11_99), in order."""
    extra = sorted(p for p in Path(extra_parent).glob(main_dir.name + "_*") if p.is_dir())
    return [main_dir] + extra


def merge_runs(dirs):
    """(frame rows, box rows, session rows) of every run folder together. A session in two folders raises."""
    frames, dets, sess, seen = [], [], [], {}
    for d in dirs:
        s_rows = read_csv(Path(d) / "sessions_11.csv")
        for r in s_rows:
            k = int(r["session"])
            if k in seen:
                raise ValueError(f"session {k} is in both {seen[k]} and {d}")
            seen[k] = d
        sess += s_rows
        frames += read_csv(Path(d) / "frames_11.csv")
        dets += read_csv(Path(d) / "detections_11.csv")
    return frames, dets, sess


def group_by_session(frame_rows, det_rows):
    """({session: [(frame, t), ...] sorted by frame, ok frames only}, {session: {frame: [(box, conf)]}},
    {session: band width (the most common one)}, {session: frames with ok = 0}).
    Raises if a box is on a frame that is not an ok frame (a stray box)."""
    frames, widths, bad = {}, {}, {}
    for r in frame_rows:
        s = int(r["session"])
        if str(r["ok"]) == "1":
            frames.setdefault(s, []).append((int(r["frame"]), float(r["t"])))
            widths.setdefault(s, {})
            w = int(float(r["band_w"]))
            widths[s][w] = widths[s].get(w, 0) + 1
        else:
            bad[s] = bad.get(s, 0) + 1
            frames.setdefault(s, [])
    boxes = {}
    for d in det_rows:
        s = int(d["session"])
        boxes.setdefault(s, {}).setdefault(int(d["frame"]), []).append(
            ((float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"])), float(d["conf"])))
    for s in frames:
        frames[s].sort()
        known = {f for f, _ in frames[s]}
        stray = sorted(set(boxes.get(s, {})) - known)
        if stray:
            raise ValueError(f"session {s}: boxes on frames that were not read: {stray[:5]}")
    wide = {s: max(w, key=w.get) for s, w in widths.items() if w}
    return frames, boxes, wide, bad


def frame_list(frames, boxes):
    """[(frame, t, [(box, conf), ...]), ...] for one session, frames with no box included."""
    return [(f, t, boxes.get(f, [])) for f, t in frames]


def check_frame_order(frames):
    """(frame numbers that do not rise, times that go backwards) for one session's [(frame, t)]."""
    bad_f = sum(1 for a, b in zip(frames, frames[1:]) if b[0] <= a[0])
    bad_t = sum(1 for a, b in zip(frames, frames[1:]) if b[1] < a[1])
    return bad_f, bad_t


def track_session(flist, width):
    """Run the chosen tracker on one session's frame list; returns rows (dicts) without session id."""
    flist = [(f, t, tk.drop_inside(d, INSIDE_FRAC)) for f, t, d in flist]
    tracks = tk.bytetrack(flist, high=HIGH, low=LOW, max_lost=MAX_LOST, confirm_within=CONFIRM_WITHIN,
                          match_new=MATCH_NEW, new_buffer=NEW_BUFFER)
    rows = []
    for tr in tracks:
        last = tr["boxes"][-1]
        rows.append(dict(track=tr["id"], t0=round(tr["t0"], 3), t1=round(tr["t1"], 3), frames=tr["frames"],
                         max_score=round(tr["max_score"], 4),
                         mean_score=round(sum(tr["scores"]) / len(tr["scores"]), 4),
                         place=tk.track_place(tr["boxes"], width),
                         last_x1=round(last[0], 1), last_y1=round(last[1], 1),
                         last_x2=round(last[2], 1), last_y2=round(last[3], 1), band_w=width))
    return rows


def box_match_share(old, new, px=BOX_PX, dconf=BOX_CONF, floor=HIGH):
    """Of the boxes in `old` with score >= floor, the share that have a box in `new` (same frame) whose four
    corners are within px and whose score is within dconf. Each new box is used once.
    old, new: {frame: [(box, conf)]}. Returns (matched, total); total 0 gives (0, 0), never a division."""
    matched = total = 0
    for fno, olds in old.items():
        news = list(new.get(fno, []))
        for b, s in olds:
            if s < floor:
                continue
            total += 1
            for k, (c, r) in enumerate(news):
                if abs(s - r) <= dconf and all(abs(x - y) <= px for x, y in zip(b, c)):
                    matched += 1
                    del news[k]
                    break
    return matched, total


def share(a, b):
    return float("nan") if b == 0 else a / b


# ---------------- main ----------------
def main():
    problems = []

    def check(ok, text):
        print(("OK       " if ok else "PROBLEM  ") + text)
        if not ok:
            problems.append(text)
        return ok

    needed = [DIR_11 / "frames_11.csv", DIR_11 / "detections_11.csv", DIR_11 / "sessions_11.csv"]
    missing = [p for p in needed if not p.exists()]
    if missing:
        print("STOP: files from the Kaggle run of script 11 not found:")
        for p in missing:
            print("   ", p)
        print("Unzip the Kaggle output so the CSVs are in", DIR_11)
        sys.exit(1)

    OUT.mkdir(parents=True, exist_ok=True)
    dirs = run_dirs(DIR_11, DIR_11_EXTRA)
    print("script 11 folders read: " + ", ".join(d.name for d in dirs))
    frame_rows, det_rows, sess11 = merge_runs(dirs)
    frames, boxes, widths, bad = group_by_session(frame_rows, det_rows)
    want = [x for x in config.FUSION_SESSIONS if x not in config.FUSION_NO_VIDEO]
    print(f"sessions used: {len(want)} (left out, no video: {list(config.FUSION_NO_VIDEO)})")
    check(sorted(frames) == sorted(want), f"sessions in script 11 files: {sorted(frames)} (want {len(want)})")
    s11 = {int(r["session"]): r for r in sess11}

    check(abs(HIGH - 0.30) < 1e-12 and LOW == HIGH, f"tracker starts and continues at {HIGH} (YOLO_CONF)")
    if SUMMARY_06.exists():
        sm = json.loads(SUMMARY_06.read_text())
        chosen = next((x for x in sm["settings"] if x[0] == sm["setting_chosen"]), None)
        mine = [SETTING_NAME, True, "any", CONFIRM_WITHIN, MATCH_NEW, NEW_BUFFER]
        check(chosen is not None and list(chosen) == mine and sm["high"] == HIGH and sm["low"] == LOW
              and sm["inside_frac"] == INSIDE_FRAC and sm["max_lost"] == MAX_LOST,
              f"tracker settings equal script 06's chosen setting ({sm['setting_chosen']!r})")
    else:
        check(False, f"{SUMMARY_06} not found, cannot compare tracker settings with script 06")

    track_rows, session_rows = [], []
    for s in want:
        if s not in frames:
            continue
        fr, bx = frames[s], boxes.get(s, {})
        bad_f, bad_t = check_frame_order(fr)
        check(bad_f == 0 and bad_t == 0, f"session {s}: frame numbers rise ({bad_f} not), times never backwards ({bad_t} do)")
        n_box = sum(len(v) for v in bx.values())
        n_030 = sum(1 for v in bx.values() for _, c in v if c >= HIGH)
        if s in s11:
            check(len(fr) + bad.get(s, 0) == int(s11[s]["frames_read"]) and n_box == int(s11[s]["boxes"]),
                  f"session {s}: {len(fr)} frames + {bad.get(s, 0)} bad, {n_box} boxes equal script 11's counts "
                  f"({s11[s]['frames_read']} frames, {s11[s]['boxes']} boxes)")
        else:
            check(False, f"session {s}: not in sessions_11.csv")
        if s not in widths:
            check(False, f"session {s}: no frame with a band width")
            continue
        rows = track_session(frame_list(fr, bx), widths[s])
        t_lo, t_hi = fr[0][1], fr[-1][1]
        ok_rows = all(r["frames"] >= 2 and r["t0"] <= r["t1"] and HIGH <= r["max_score"] <= 1
                      and HIGH <= r["mean_score"] <= r["max_score"] and t_lo - 0.001 <= r["t0"] and r["t1"] <= t_hi + 0.001
                      for r in rows)
        check(ok_rows, f"session {s}: {len(rows)} tracks, each with 2+ frames, scores 0.30 to 1, inside the drive")
        check(not (n_030 == 0 and rows), f"session {s}: no track without a box of 0.30 or more")
        for r in rows:
            track_rows.append(dict(session=s, **r))
        session_rows.append(dict(session=s, frames=len(fr), bad_frames=bad.get(s, 0), boxes=n_box, boxes_030=n_030,
                                 frames_with_box_030=sum(1 for v in bx.values() if any(c >= HIGH for _, c in v)),
                                 tracks=len(rows), band_w=widths[s],
                                 tracks_per_min=round(len(rows) / max((t_hi - t_lo) / 60, 1e-9), 2)))

    # ---- comparison with script 06e on the frames both cover
    cmp_rows = []
    if (DIR_06E / "frames_06e.csv").exists():
        f6, d6 = read_csv(DIR_06E / "frames_06e.csv"), read_csv(DIR_06E / "detections_06e.csv")
        by_clip = {}
        for r in f6:
            by_clip.setdefault(r["clip"], []).append(r)
        det_by_clip = {}
        for d in d6:
            det_by_clip.setdefault(d["clip"], []).append(d)
        tot_m = tot_n = 0
        for clip, rows in by_clip.items():
            s = int(rows[0]["session"])
            if s not in frames:
                continue
            t11 = dict(frames[s])
            ok6 = [r for r in rows if str(r["ok"]) == "1"]
            shared = [r for r in ok6 if int(r["frame"]) in t11]
            late = sum(1 for r in shared if abs(float(r["t"]) - t11[int(r["frame"])]) > TIME_TOL_S)
            old = {}
            for d in det_by_clip.get(clip, []):
                old.setdefault(int(d["frame"]), []).append(
                    ((float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"])), float(d["conf"])))
            old = {f: v for f, v in old.items() if f in t11}
            m, n = box_match_share(old, boxes.get(s, {}))
            tot_m, tot_n = tot_m + m, tot_n + n
            check(len(shared) == len(ok6) and late == 0,
                  f"clip {clip} (session {s}): {len(shared)} of {len(ok6)} frames also in script 11, {late} with a different time")
            cmp_rows.append(dict(clip=clip, session=s, frames_06e=len(ok6), frames_shared=len(shared), time_differs=late,
                                 boxes_030_06e=n, boxes_found=m, share=round(share(m, n), 4)))
        got = share(tot_m, tot_n)
        check(tot_n > 0 and got >= MIN_MATCH_SHARE,
              f"{tot_m} of {tot_n} boxes (0.30 or more) of script 06e found again by script 11 ({got:.1%}; need {MIN_MATCH_SHARE:.0%}, Assumed)")
    else:
        check(False, f"{DIR_06E / 'frames_06e.csv'} not found, cannot compare with script 06e")
        tot_m = tot_n = 0

    write_csv(OUT / "tracks_12.csv", track_rows, TRACK_FIELDS)
    write_csv(OUT / "sessions_12.csv", session_rows, list(session_rows[0]) if session_rows else ["session"])
    write_csv(OUT / "compare_06e.csv", cmp_rows, list(cmp_rows[0]) if cmp_rows else ["clip"])
    summary = dict(script="12", setting=SETTING_NAME, high=HIGH, low=LOW, inside_frac=INSIDE_FRAC, max_lost=MAX_LOST,
                   sessions=len(session_rows), frames=sum(r["frames"] for r in session_rows),
                   boxes_030=sum(r["boxes_030"] for r in session_rows), tracks=len(track_rows),
                   match_06e=dict(matched=tot_m, total=tot_n, share=None if tot_n == 0 else round(tot_m / tot_n, 4),
                                  px=BOX_PX, conf=BOX_CONF, min_share=MIN_MATCH_SHARE),
                   problems=problems,
                   labels="boxes, frame times and tracks Measured; tracker settings from script 06 (tuned on session 101 clips T1, T2); "
                          "match tolerances Assumed")
    (OUT / "summary_12.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\n\nSUMMARY (12)  [RoadSens-4M, tracker run 3 settings]")
    print(f"{'sess':>4} {'frames':>7} {'boxes>=0.30':>11} {'frames w/ box':>13} {'tracks':>6} {'per min':>7}")
    for r in session_rows:
        print(f"{r['session']:>4} {r['frames']:>7} {r['boxes_030']:>11} {r['frames_with_box_030']:>13} "
              f"{r['tracks']:>6} {r['tracks_per_min']:>7}")
    print(f"\nTotal {summary['frames']} frames, {summary['boxes_030']} boxes of 0.30 or more, {summary['tracks']} tracks")
    if tot_n:
        print(f"06e boxes found again in script 11: {tot_m} of {tot_n} ({tot_m / tot_n:.1%})")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print(f"Files saved in {OUT}")
    print("RESULT: ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

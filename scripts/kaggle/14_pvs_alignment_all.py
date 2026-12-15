# ---------------------------------------------------------------------------
# IRAT major project | Tier 1 (Detect) | Phase 3, camera + IMU fusion, PVS part
# 14_pvs_alignment_all.py
#
# What it does: finds the time shift between the PVS road video and the motion sensors
#   for each of the 9 drives (method A), and saves pictures for reading the clock burned
#   into the video (method B). Same method as pvs_alignment_check_v2.py (drive 3 gave 0.44 s):
#     sensor time = (stored video time) + shift, both counted from the authors' listed video
#     start (VIDEO_TIMES), parts of 40 s, gyro against sideways picture movement, +-4 s searched,
#     stored frame time (never frame number).
#   Shift from the first row of dataset_gps_mpu_left.csv to the first video frame
#     = (listed start - first row) + shift.
#   Method A also prints, per drive, how many parts matched clearly, how much stronger the best
#   match is than the best match at least 0.25 s away from it (peak ratio), and flags a shift
#   that sits on the edge of the +-4 s search.
#   Method B: for the first 4 s of each video, one frame every 0.1 s, saved in clock_sheets/
#   (Kaggle output only; not for the paper or any slide, PVS is CC BY-NC-ND).
#   You read the clock (see below); `--judge` then compares A and B with the 0.5 s rule.
#   Self-check: drive 3 must give 65.26 s from the first row (+-0.02 s) before the others are
#   trusted; if it does not, the script stops after drive 3.
#
# How to run (Kaggle notebook, CPU, internet off; input jefmenegazzo/pvs-passive-vehicular-sensors-datasets):
#   Step 1 (about 1 to 2.5 hours for all 9; one drive at a time, results kept per drive, a rerun skips
#           drives already done):
#       !python 14_pvs_alignment_all.py                  # all 9, drive 3 first
#       PVS_DRIVES=3,1 python 14_pvs_alignment_all.py     # only these drives
#   Step 2 (read the clock): open clock_sheets/drive_N.jpg. Find the first tile where the seconds
#       digit of the clock changes. Write one line per drive in clock_readings.csv:
#           drive,clock,video_time_s
#           3,18:37:15,0.60        <- clock reads 18:37:15 in the first frame at stored time 0.60 s
#       (Brazil time, as burned in). video_time_s is on the tile.
#   Step 3 (laptop or Kaggle, needs numpy and pandas only):
#       python 14_pvs_alignment_all.py --judge pvs_shift_all.csv clock_readings.csv
#
# Expected output in /kaggle/working: pvs_shift_all.csv (one row per drive), pvs_shift_parts_N.csv,
#   clock_sheets/drive_N.jpg + clock_sheets/drive_N/*.jpg.
# Paste back: everything from "SUMMARY (14)" to the end, then the --judge output.
# ---------------------------------------------------------------------------
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

ROOT = os.environ.get("PVS_ROOT", "/kaggle/input")
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
WINDOW_S = 40.0          # length of each part, seconds (parts do not overlap)
MAX_SHIFT_S = 4.0        # largest shift searched, seconds
EDGE_S = 0.05            # a best shift this close to +-MAX_SHIFT_S is "on the edge"
RATE = 30.0              # comparison rate, Hz
MIN_CORR = 0.60          # a part is "clear" if the match is at least this strong
MIN_CLEAR = 8            # fewer clear parts than this = no result
SPREAD_MAX_S = 0.10      # 5th to 95th percentile of the shifts must be this tight for "one fixed shift"
PEAK_GAP_S = 0.25        # the second-best match must be at least this far from the best one
AGREE_S = 0.5            # agreement rule between method A and method B
CLOCK_STEP_S, CLOCK_SPAN_S = 0.1, 4.0
CHECK_DRIVE, CHECK_FIRST_ROW_S, CHECK_TOL_S = 3, 65.26, 0.02
GYRO = ["gyro_x_dashboard", "gyro_y_dashboard", "gyro_z_dashboard"]
BRT = timezone(timedelta(hours=-3))
# Video start and end from the dataset authors' own code (Brazil time, UTC-3)
VIDEO_TIMES = {
    1: ("2019-12-24T17:21:14", "2019-12-24T17:43:48"), 2: ("2019-12-24T17:59:54", "2019-12-24T18:20:05"),
    3: ("2019-12-24T18:37:14", "2019-12-24T18:53:37"), 4: ("2019-12-25T17:44:49", "2019-12-25T18:08:38"),
    5: ("2019-12-25T18:17:05", "2019-12-25T18:38:50"), 6: ("2019-12-25T18:44:21", "2019-12-25T18:59:57"),
    7: ("2019-12-26T18:24:10", "2019-12-26T18:45:09"), 8: ("2019-12-26T18:51:04", "2019-12-26T19:11:17"),
    9: ("2019-12-26T19:23:32", "2019-12-26T19:38:31"),
}


# ---------------- pure functions (tested in tests/test_pvs_alignment.py) ----------------
def epoch(text):
    return datetime.fromisoformat(text).replace(tzinfo=BRT).timestamp()


def smooth(x, n):
    return np.convolve(x, np.ones(n) / n, mode="same")


def standardise(x):
    s = x.std(axis=-1, keepdims=True)
    return (x - x.mean(axis=-1, keepdims=True)) / np.where(s > 0, s, 1.0)


def correlation_curve(tv, v, ts, g, start):
    """(shifts, correlation) for one 40 s part: video signal v at stored times tv against sensor signal g at
    times ts (counted from the listed start), shifts from -MAX_SHIFT_S to +MAX_SHIFT_S in 0.01 s steps."""
    grid = np.arange(start, start + WINDOW_S, 1.0 / RATE)
    a = standardise(np.interp(grid, tv, v))
    shifts = np.arange(-MAX_SHIFT_S, MAX_SHIFT_S + 1e-9, 0.01)
    b = standardise(np.interp(grid[None, :] + shifts[:, None], ts, g))
    return shifts, (a[None, :] * b).mean(axis=1)


def best_and_second(shifts, c, gap=PEAK_GAP_S):
    """(best shift, its correlation, second-best |correlation| at least gap s away from the best shift).
    The second-best is 0 when no shift is that far away."""
    k = int(np.argmax(np.abs(c)))
    far = np.abs(shifts - shifts[k]) >= gap
    second = float(np.abs(c[far]).max()) if far.any() else 0.0
    return float(shifts[k]), float(c[k]), second


def peak_ratio(best_abs, second_abs):
    """best / second-best match; infinite when the second is 0 (no division by zero)."""
    return float("inf") if second_abs <= 0 else float(best_abs / second_abs)


def judge_parts(t):
    """t: table with columns mid_s, shift_s, match, ratio. Returns dict(n_parts, n_clear, shift, spread, status,
    edge, median_ratio). status: 'PASS fixed shift' / 'FAIL fewer than 8 clear parts' / 'NOT FIXED spread ...'.
    The shift is the median of the clear parts."""
    t = t.copy()
    sign = np.sign(t["match"].sum()) if len(t) else 1.0
    t["clear"] = (t["match"] * sign >= MIN_CORR) & (t["shift_s"].abs() < MAX_SHIFT_S - EDGE_S)
    good = t[t["clear"]]
    out = dict(n_parts=len(t), n_clear=len(good), shift=float("nan"), spread=float("nan"),
               median_ratio=float("nan"), edge=bool((t["shift_s"].abs() >= MAX_SHIFT_S - EDGE_S).any()))
    if len(good) < MIN_CLEAR:
        out["status"] = f"FAIL fewer than {MIN_CLEAR} clear parts"
        return out
    y = good["shift_s"].to_numpy()
    out.update(shift=float(np.median(y)), spread=float(np.percentile(y, 95) - np.percentile(y, 5)),
               median_ratio=float(np.median(good["ratio"])))
    out["status"] = "PASS fixed shift" if out["spread"] <= SPREAD_MAX_S else "NOT FIXED shift changes during the drive"
    return out


def shift_from_first_row(listed_start_epoch, first_row_epoch, shift_s):
    """Seconds from the first sensor row to the first video frame."""
    return (listed_start_epoch - first_row_epoch) + shift_s


def clock_to_epoch(drive, clock):
    """Burned-in clock 'HH:MM:SS' (Brazil time) -> epoch seconds, on the calendar day of the drive's listed start."""
    d = datetime.fromisoformat(VIDEO_TIMES[drive][0]).date()
    h, m, s = (int(x) for x in clock.split(":"))
    return datetime(d.year, d.month, d.day, h, m, s, tzinfo=BRT).timestamp()


def method_b(drive, clock, video_time_s, first_row_epoch, step=CLOCK_STEP_S):
    """The first frame that shows the new second (clock) has stored time video_time_s. The change happened between
    the previous tile (video_time_s - step) and this one. Returns (low, high): seconds from the first sensor row to
    the first video frame."""
    t_clock = clock_to_epoch(drive, clock)
    hi = (t_clock - video_time_s) - first_row_epoch                 # change at the tile itself
    lo = (t_clock - (video_time_s - step)) - first_row_epoch        # change just after the previous tile
    return min(lo, hi), max(lo, hi)


def agreement(a_from_first_row, b_low, b_high, rule=AGREE_S):
    """Distance from A to the B range (0 inside it) and whether it is within the rule."""
    d = 0.0 if b_low <= a_from_first_row <= b_high else min(abs(a_from_first_row - b_low), abs(a_from_first_row - b_high))
    return d, d <= rule


# ---------------- video and sensors (Kaggle only) ----------------
def find_drive(drive):
    for folder, _, files in os.walk(ROOT):
        if os.path.basename(folder).replace(" ", "") == f"PVS{drive}" and "video_environment.mp4" in files:
            return folder
    sys.exit(f"PVS {drive} not found under {ROOT}. Did you add the dataset as an input?")


def read_video(path):
    """Sideways picture movement for every pair of frames, read in order, with the stored frame time."""
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"The video could not be opened: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    win = cv2.createHanningWindow((320, 100), cv2.CV_32F)
    stamp, dx, prev = [], [], None
    while True:
        if not cap.grab():
            break
        ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        ok, frame = cap.retrieve()
        if not ok:
            break
        top = cv2.resize(frame[: int(frame.shape[0] * 0.55)], (320, 100), interpolation=cv2.INTER_AREA)
        grey = np.float32(cv2.cvtColor(top, cv2.COLOR_BGR2GRAY))
        dx.append(0.0 if prev is None else cv2.phaseCorrelate(prev, grey, win)[0][0])
        stamp.append(ms / 1000.0)
        prev = grey
        if len(dx) % 6000 == 0:
            print(f"  read {len(dx)} frames", flush=True)
    cap.release()
    return fps, np.array(stamp), np.array(dx)


def save_clock_sheet(path, drive):
    """First CLOCK_SPAN_S seconds, one frame every CLOCK_STEP_S, as single files and one sheet (5 x 8 tiles)."""
    import cv2
    cap = cv2.VideoCapture(path)
    targets = list(np.arange(0.0, CLOCK_SPAN_S, CLOCK_STEP_S))
    single = os.path.join(OUT, "clock_sheets", f"drive_{drive}")
    os.makedirs(single, exist_ok=True)
    tiles, k = [], 0
    while k < len(targets) and cap.grab():
        now = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if now + 1e-6 >= targets[k]:
            ok, img = cap.retrieve()
            if not ok:
                break
            cv2.imwrite(os.path.join(single, f"t{now:06.2f}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            tile = cv2.resize(img, (512, int(img.shape[0] * 512 / img.shape[1])), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (0, 0), (150, 24), (0, 0, 0), -1)
            cv2.putText(tile, f"t={now:.2f}s", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            tiles.append(tile)
            k += 1
    cap.release()
    if not tiles:
        return 0
    cols = 5
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(os.path.join(OUT, "clock_sheets", f"drive_{drive}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return len(tiles)


def run_drive(drive):
    folder = find_drive(drive)
    t0, t1 = (epoch(x) for x in VIDEO_TIMES[drive])
    df = pd.read_csv(os.path.join(folder, "dataset_gps_mpu_left.csv"), usecols=["timestamp", "speed"] + GYRO)
    first_row = float(df["timestamp"].iloc[0])
    ts = df["timestamp"].to_numpy() - t0
    gyro = {g: smooth(df[g].to_numpy(), 30) for g in GYRO}
    video = os.path.join(folder, "video_environment.mp4")
    print(f"\n##### PVS {drive}: reading the video in order ({os.path.getsize(video) / 1e9:.1f} GB)", flush=True)
    fps, stamp, dx = read_video(video)
    step = np.diff(stamp)
    assert np.all(step > 0), f"drive {drive}: stored frame time does not increase"
    print(f"Frames {len(dx)}, stated {fps:.3f} per second; stored length {stamp[-1]:.1f} s, listed {t1 - t0:.0f} s; "
          f"gaps: middle {np.median(step):.4f} s, longest {step.max():.3f} s")
    tv = stamp - np.median(step) / 2                      # movement belongs between two frames
    v = smooth(dx, 9)
    starts = np.arange(MAX_SHIFT_S, tv[-1] - WINDOW_S - MAX_SHIFT_S, WINDOW_S)
    votes = {g: np.mean([abs(correlation_curve(tv, v, ts, gyro[g], s)[1]).max() for s in starts[::3]]) for g in GYRO}
    axis = max(votes, key=votes.get)
    rows = []
    for s in starts:
        shifts, c = correlation_curve(tv, v, ts, gyro[axis], s)
        b, cb, second = best_and_second(shifts, c)
        rows.append((s + WINDOW_S / 2, b, cb, peak_ratio(abs(cb), second)))
    t = pd.DataFrame(rows, columns=["mid_s", "shift_s", "match", "ratio"])
    t.round(3).to_csv(os.path.join(OUT, f"pvs_shift_parts_{drive}.csv"), index=False)
    res = judge_parts(t)
    print(f"axis {axis}; {res['n_clear']} of {res['n_parts']} parts clear; shift {res['shift']:+.2f} s, "
          f"spread {res['spread']:.2f} s, median peak ratio {res['median_ratio']:.2f}; "
          f"edge hit: {'YES' if res['edge'] else 'no'}; {res['status']}")
    n_tiles = save_clock_sheet(video, drive)
    first_to_video = shift_from_first_row(t0, first_row, res["shift"]) if np.isfinite(res["shift"]) else float("nan")
    return dict(drive=drive, listed_start_minus_first_row_s=t0 - first_row, axis=axis, parts=res["n_parts"],
                clear=res["n_clear"], shift_s=res["shift"], spread_s=res["spread"], median_peak_ratio=res["median_ratio"],
                edge_hit=res["edge"], status=res["status"], first_row_to_video_s=first_to_video, clock_tiles=n_tiles)


def judge_mode(shift_csv, readings_csv):
    a = pd.read_csv(shift_csv).set_index("drive")
    r = pd.read_csv(readings_csv)
    print(f"{'drive':>5} {'A: first row to video':>22} {'B range':>20} {'distance':>9}  result")
    ok_all = True
    for _, row in r.iterrows():
        d = int(row["drive"])
        first_row = epoch(VIDEO_TIMES[d][0]) - float(a.loc[d, "listed_start_minus_first_row_s"])
        lo, hi = method_b(d, str(row["clock"]), float(row["video_time_s"]), first_row)
        av = float(a.loc[d, "first_row_to_video_s"])
        dist, ok = agreement(av, lo, hi) if np.isfinite(av) else (float("nan"), False)
        ok_all &= ok
        print(f"{d:>5} {av:>22.2f} {f'{lo:.2f} to {hi:.2f}':>20} {dist:>9.2f}  {'ACCEPTED' if ok else 'NOT ACCEPTED (use a speed bump, method C)'}")
    print("RESULT: every listed drive accepted" if ok_all else "RESULT: some drives need method C")


def main():
    only = os.environ.get("PVS_DRIVES")
    drives = [int(x) for x in only.split(",")] if only else [3, 1, 2, 4, 5, 6, 7, 8, 9]
    done = {}
    for d in drives:
        f = os.path.join(OUT, f"pvs_shift_row_{d}.csv")
        if os.path.exists(f):
            done[d] = pd.read_csv(f).iloc[0].to_dict()
            print(f"drive {d}: already done, skipped")
            continue
        row = run_drive(d)
        pd.DataFrame([row]).to_csv(f, index=False)
        done[d] = row
        if d == CHECK_DRIVE:
            got = row["first_row_to_video_s"]
            ok = np.isfinite(got) and abs(got - CHECK_FIRST_ROW_S) <= CHECK_TOL_S
            print(f"SELF-CHECK drive {CHECK_DRIVE}: {got:.2f} s from the first row, expected {CHECK_FIRST_ROW_S} +-{CHECK_TOL_S}: "
                  f"{'OK' if ok else 'PROBLEM'}")
            if not ok:
                print("STOP: drive 3 does not reproduce its settled value, so the other drives are not run.")
                sys.exit(1)
    table = pd.DataFrame([done[d] for d in sorted(done)])
    table.round(3).to_csv(os.path.join(OUT, "pvs_shift_all.csv"), index=False)
    print("\n\nSUMMARY (14)  [PVS, method A; sensor time = stored video time + shift, from the listed start]")
    print(f"{'drive':>5} {'clear/parts':>11} {'shift s':>8} {'spread s':>8} {'peak ratio':>10} {'edge':>5} {'first row -> video s':>21}  status")
    for _, r in table.iterrows():
        print(f"{int(r['drive']):>5} {int(r['clear']):>5}/{int(r['parts']):<5} {r['shift_s']:>8.2f} {r['spread_s']:>8.2f} "
              f"{r['median_peak_ratio']:>10.2f} {'YES' if r['edge_hit'] else 'no':>5} {r['first_row_to_video_s']:>21.2f}  {r['status']}")
    print("\nNext: read the clock sheets (clock_sheets/drive_N.jpg), fill clock_readings.csv, run with --judge.")
    print("RESULT: method A finished; accept a drive only after method B (or a speed bump) agrees within 0.5 s")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--judge":
        judge_mode(sys.argv[2], sys.argv[3])
    else:
        main()

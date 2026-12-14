# ---------------------------------------------------------------------------
# IRAT major project | Tier 1 (Detect) | Phase 2, tracking
# 06a_pvs_pothole_sheets.py
#
# What it does: finds the bad asphalt stretches of one PVS drive from its label
#   file (adds regular asphalt if there is less than 2 minutes of bad), takes
#   the FIRST 2 minutes in total, and saves one road-cropped frame per second
#   in sheets of 6, with the stored video time written on each frame.
#   If a drive has less than 2 minutes, it takes all there is, plus the 3 s
#   before each stretch (the label marks the wheels, the camera looks ahead).
#   It also saves label_check.jpg: frames 3 s before, at and 3 s after each
#   labelled surface change, to see if labels and video line up.
#   It also prints how much good / regular / bad road each PVS drive has.
#   It only checks by eye whether PVS has enough potholes. Not a paper result.
#
# How to run: Kaggle notebook, CPU, internet off. Input:
#   jefmenegazzo/pvs-passive-vehicular-sensors-datasets
#
# Expected output in /kaggle/working/pvs3_sheets: sheet_01.jpg ...,
#   frames/*.jpg and full/*.jpg (single frames), stretches.csv, frames.csv,
#   drive_survey.csv, damaged_asphalt_all_drives.csv
# Paste back: everything printed, ending with "ALL CHECKS PASSED".
# ---------------------------------------------------------------------------
import os, glob, subprocess
import cv2
import numpy as np
import pandas as pd

DRIVE = 3
OFFSET_S = 65.5          # drive 3 only: seconds from the first sensor row to the first video frame.
                         # Sensor log starts 18:36:09.18; clock burned into the video starts 18:37:14.6 to 14.8
TARGET_S = 120.0         # total seconds of road to look at
STEP_S = 1.0             # one frame per second
LEAD_S = 3.0             # seconds added before each stretch when a drive is short
CHECK_S = 3.0            # label check: look this far before and after a change
JOIN_S = 1.0             # survey only: gaps up to this long are joined
CROP_TOP, CROP_BOTTOM = 0.14, 0.70   # road only: below the horizon, above the bonnet
COLS, ROWS = 2, 3
OUT = f"/kaggle/working/pvs{DRIVE}_sheets"
INPUT_ROOT = "/kaggle/input"


def find_stretches(t, mask):
    """[(start, end)] for each unbroken run of True in mask, in the units of t."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]]).astype(int)
    d = np.diff(m)
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    return [(float(t[a]), float(t[b])) for a, b in zip(starts, ends)]


def take_first(stretches, seconds):
    """First N seconds in total, in time order; the last stretch is cut short."""
    out, left = [], seconds
    for a, b in sorted(stretches):
        if left <= 1e-6:
            break
        use = min(b - a, left)
        if use > 0:
            out.append((a, a + use))
            left -= use
    return out


def choose(bad, regular, seconds):
    """Bad asphalt first; regular asphalt only fills what bad cannot."""
    picked = [(a, b, "bad") for a, b in take_first(bad, seconds)]
    missing = seconds - sum(b - a for a, b, _ in picked)
    if missing > 1e-6:
        picked += [(a, b, "regular") for a, b in take_first(regular, missing)]
    return sorted(picked)


def join(stretches, gap):
    """Join stretches that are at most gap seconds apart (or overlap)."""
    out = []
    for a, b in sorted(stretches):
        if out and a - out[-1][1] <= gap:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


def sample_times(picked, step, carry_over=True):
    """One target every step s of picked road, carried across stretch breaks."""
    out, carry = [], 0.0
    for i, (a, b, kind) in enumerate(picked):
        t = a + (carry if carry_over else 0.0)
        while t < b - 1e-6:
            out.append((t, i, kind))
            t += step
        carry = t - b
    return out


# --- tests on made-up numbers ----------------------------------------------
_t = np.arange(10.0)
assert find_stretches(_t, [0, 1, 1, 1, 0, 0, 1, 1, 0, 1]) == [(1, 3), (6, 7), (9, 9)]
assert find_stretches(_t, np.zeros(10)) == []
assert take_first([(50, 60), (0, 5)], 8) == [(0, 5), (50, 53)]
assert choose([(10, 14)], [(0, 3), (20, 90)], 10) == [(0, 3, "regular"), (10, 14, "bad"), (20, 23, "regular")]
assert choose([(0, 500)], [(600, 700)], 120) == [(0, 120, "bad")]
assert len(sample_times([(0, 1.5, "bad"), (10, 11.5, "bad")], 1.0)) == 3
assert len(sample_times([(0, 1.5, "x"), (10, 11.5, "x")], 1.0, False)) == 4
assert join([(5, 6), (0, 2), (2.5, 3)], 1.0) == [(0, 3), (5, 6)]

# --- labels ----------------------------------------------------------------
def load_drive(drive):
    """Sensor time from 0, and True/False arrays for each kind of road."""
    hits = [p for p in glob.glob(f"{INPUT_ROOT}/**/dataset_labels.csv", recursive=True)
            if os.path.basename(os.path.dirname(p)).replace(" ", "") == f"PVS{drive}"]
    assert len(hits) == 1, f"expected one label file for drive {drive}, found {hits}"
    folder = os.path.dirname(hits[0])
    lab = pd.read_csv(hits[0])
    stamp = pd.read_csv(os.path.join(folder, "dataset_gps_mpu_left.csv"), usecols=["timestamp"])["timestamp"].to_numpy()
    assert len(lab) == len(stamp), "label rows and sensor rows differ"
    assert (np.diff(stamp) >= 0).all(), "sensor time goes backwards"
    for cols in (["good_road_left", "regular_road_left", "bad_road_left"], ["good_road_right", "regular_road_right", "bad_road_right"],
                 ["asphalt_road", "cobblestone_road", "dirt_road"]):
        odd = int((lab[cols].sum(axis=1) != 1).sum())
        if odd:
            print(f"WARNING drive {drive}: {odd} rows without exactly one label in {cols}")
    is_bad = ((lab.bad_road_left == 1) | (lab.bad_road_right == 1)).to_numpy()
    is_reg = ~is_bad & ((lab.regular_road_left == 1) | (lab.regular_road_right == 1)).to_numpy()
    kinds = {"bad": is_bad, "regular": is_reg, "good": ~is_bad & ~is_reg}
    surf = {k: (lab[f"{k}_road"] == 1).to_numpy() for k in ("asphalt", "cobblestone", "dirt")}
    return folder, stamp - stamp[0], surf, kinds, float(stamp[0])


os.makedirs(f"{OUT}/frames", exist_ok=True)
os.makedirs(f"{OUT}/full", exist_ok=True)
survey, damaged = [], []
for d in range(1, 10):
    _, st, surf, kinds, _ = load_drive(d)
    dt = np.append(np.diff(st), 0.0)
    row = {"drive": d, "length_s": st[-1]}
    row.update({f"{s[:4]}_{q}": dt[surf[s] & kinds[q]].sum() for s in surf for q in ("good", "regular", "bad")})
    assert abs(sum(v for k, v in row.items() if "_" in k and k != "length_s") - st[-1]) < 0.1, "seconds do not add up"
    dam = join(find_stretches(st, surf["asphalt"] & ~kinds["good"]), JOIN_S)
    row["longest_damaged_asphalt_s"] = max([b - a for a, b in dam], default=0.0)
    survey.append(row)
    damaged += [(d, a, b, b - a, dt[(st >= a) & (st <= b) & surf["asphalt"] & kinds["bad"]].sum()) for a, b in dam]
survey = pd.DataFrame(survey).round(1)
damaged = pd.DataFrame(damaged, columns=["drive", "sensor_start_s", "sensor_end_s", "length_s", "bad_s"]).round(1)
survey.to_csv(f"{OUT}/drive_survey.csv", index=False)
damaged.to_csv(f"{OUT}/damaged_asphalt_all_drives.csv", index=False)
print("Seconds of road per drive (worse of the two sides):")
print(survey.T.to_string(header=False))
print("\nRegular or bad asphalt stretches of 5 s or more (sensor time):")
print(damaged[damaged.length_s >= 5].to_string(index=False))

folder, sensor_t, surf, kinds, sensor_start = load_drive(DRIVE)
video = os.path.join(folder, "video_environment.mp4")
video_t = sensor_t - OFFSET_S
bad, regular = surf["asphalt"] & kinds["bad"], surf["asphalt"] & kinds["regular"]

ok = video_t >= 0
bad_s = find_stretches(video_t, bad & ok)
reg_s = find_stretches(video_t, regular & ok)
total = lambda s: sum(b - a for a, b in s)
print(f"\nDrive {DRIVE}: length {sensor_t[-1]:.1f} s")
print(f"Bad asphalt: {len(bad_s)} stretches, {total(bad_s):.1f} s")
print(f"Regular asphalt: {len(reg_s)} stretches, {total(reg_s):.1f} s")

rows = [(a, b, b - a, k) for s, k in ((bad_s, "bad"), (reg_s, "regular")) for a, b in s]
pd.DataFrame(sorted(rows), columns=["video_start_s", "video_end_s", "length_s", "label"]).round(2).to_csv(f"{OUT}/stretches.csv", index=False)
print(pd.DataFrame(sorted(rows), columns=["video_start_s", "video_end_s", "length_s", "label"]).round(1).to_string())

picked = choose(bad_s, reg_s, TARGET_S)
got = sum(b - a for a, b, _ in picked)
print(f"\nPicked {got:.1f} s:")
for a, b, k in picked:
    print(f"  {a:8.2f} -> {b:8.2f} s  ({b - a:6.2f} s, {k})")
assert got > 0, "no bad or regular asphalt in this drive"
if got < TARGET_S - 0.1:
    print(f"SHORT: only {got:.1f} s exist, not {TARGET_S:.0f}. Taking all of it, plus {LEAD_S:.0f} s before each stretch.")
    windows = join([(max(0.0, a - LEAD_S), b) for a, b, _ in picked], 0.0)
    targets = []
    for t, i, _ in sample_times([(a, b, "") for a, b in windows], STEP_S, carry_over=False):
        kind = next((k for a, b, k in picked if a <= t <= b), "lead-in")
        targets.append((t, i, kind))
else:
    targets = sample_times(picked, STEP_S)
print(f"Frames to save: {len(targets)}")

# --- label check: where does the labelled surface change? -------------------
code = np.select([surf["asphalt"], surf["cobblestone"], surf["dirt"]], ["asphalt", "cobble", "dirt"], "none")
cut = np.concatenate([[0], np.where(code[1:] != code[:-1])[0] + 1, [len(code)]])
segs = [(video_t[a], video_t[b - 1], code[a]) for a, b in zip(cut[:-1], cut[1:])]
print(f"\nSensor log starts {pd.to_datetime(sensor_start, unit='s')} UTC. Labelled surfaces (video time):")
for a, b, c in segs:
    print(f"  {a:8.2f} -> {b:8.2f} s  {c}")
checks = []
for (a0, b0, c0), (a1, b1, c1) in zip(segs[:-1], segs[1:]):
    if b0 - a0 >= CHECK_S and b1 - a1 >= CHECK_S:
        checks += [(a1 + o, -1, f"{c0}>{c1} {o:+.0f}s") for o in (-CHECK_S, 0.0, CHECK_S)]
n_count = len(targets)
targets = sorted(targets + checks)

# --- read the video in order, using the stored frame times -----------------
probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+10",
                        "-show_entries", "frame=best_effort_timestamp_time", "-of", "csv=p=0", video],
                       capture_output=True, text=True).stdout.split()
probe = np.array([float(x.strip(",")) for x in probe if x.strip(",")])

cap = cv2.VideoCapture(video)
assert cap.isOpened(), "video did not open"
saved, early, k, n, last = [], [], 0, 0, -1.0
while k < len(targets) and cap.grab():
    now = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    assert now >= last, f"stored time goes backwards at frame {n}"
    last = now
    if n < len(probe):
        early.append(now)
    if now >= targets[k][0]:
        good, img = cap.retrieve()
        assert good, f"frame {n} could not be decoded"
        h, w = img.shape[:2]
        road = img[int(h * CROP_TOP):int(h * CROP_BOTTOM)].copy()
        name = f"{k + 1:03d}_t{now:07.2f}.jpg"
        tag = f"#{k + 1}  t={now:.2f}s  {targets[k][2]}"
        cv2.rectangle(road, (0, 0), (520, 38), (0, 0, 0), -1)
        cv2.putText(road, tag, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(f"{OUT}/frames/{name}", road, [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved.append((k + 1, round(now, 3), round(targets[k][0], 3), targets[k][1] + 1, targets[k][2], name))
        cv2.imwrite(f"{OUT}/full/{name}", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        k += 1
    n += 1
cap.release()

frames = pd.DataFrame(saved, columns=["frame_no", "video_time_s", "target_s", "stretch", "label", "file"])
frames.to_csv(f"{OUT}/frames.csv", index=False)
if len(frames) < len(targets):
    info = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=duration,nb_frames",
                           "-of", "csv=p=0", video], capture_output=True, text=True).stdout.strip().split(",")
    print(f"Video stops at {last:.2f} s after {n} frames (file header says {info[0]} s, {info[1]} frames).")
    print(f"NO PICTURE for {len(targets) - len(frames)} target times: {[round(t[0], 1) for t in targets[len(frames):]]}")
    assert abs(float(info[0]) - last) < 1.0, "reading stopped before the end of the video"
assert len(frames) > 0, "no frames were saved"
assert (frames.video_time_s - frames.target_s).between(0, 0.5).all(), "a saved frame is over 0.5 s late"
m = min(len(probe), len(early))
gap = np.abs(np.array(early[:m]) - (probe[:m] - probe[0])).max() if m else np.nan
print(f"Read {n} frames ({w}x{h}); stored times vs ffprobe, first {m} frames: max gap {gap * 1000:.1f} ms")
assert m > 50 and gap < 0.005, "stored frame times do not match ffprobe"

# --- label check sheet: one row per surface change --------------------------
chk = frames[frames.stretch == 0]
chk = chk[:len(chk) // 3 * 3]
if len(chk):
    tiles = [cv2.resize(cv2.imread(f"{OUT}/frames/{f}"), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA) for f in chk.file]
    tiles = [cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    cv2.imwrite(f"{OUT}/label_check.jpg", np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))
    print(f"label_check.jpg: {len(tiles) // 3} surface changes")
frames = frames[frames.stretch > 0].reset_index(drop=True)
assert len(frames) <= n_count

# --- sheets of 6 -----------------------------------------------------------
per = COLS * ROWS
for s in range(0, len(frames), per):
    tiles = [cv2.imread(f"{OUT}/frames/{f}") for f in frames.file[s:s + per]]
    tiles += [np.zeros_like(tiles[0])] * (per - len(tiles))
    tiles = [cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    sheet = np.vstack([np.hstack(tiles[r * COLS:(r + 1) * COLS]) for r in range(ROWS)])
    cv2.imwrite(f"{OUT}/sheet_{s // per + 1:02d}.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
n_sheets = len(glob.glob(f"{OUT}/sheet_*.jpg"))
assert n_sheets == int(np.ceil(len(frames) / per))
print(f"{n_sheets} sheets, {sheet.shape[1]}x{sheet.shape[0]} each, in {OUT}")
print("ALL CHECKS PASSED")

# ---------------------------------------------------------------------------
# IRAT major project | Tier 1 (Detect) | Phase 3, camera + IMU fusion, PVS part
# 15_pvs_imu_test.py
#
# What it does: tests the IMU feature alone on PVS (no camera, so no time shift is needed: the road
#   labels sit row by row in the same files as the sensor values). PVS has NO pothole labels, so it
#   can only show whether the feature sees speed bumps and rough road at all.
#   Windows: 2 s (FUSION_WINDOW_S), not overlapping, inside one drive, first row of the drive = start.
#     A window with fewer than 90% of its expected rows (gaps) is dropped and counted.
#   Feature: IMU peak = largest |a - its 1 s centred rolling mean| in the window, a = the dashboard
#     accelerometer axis that carries gravity (largest |mean|, picked per drive, same rule as the
#     RoadSens-4M feature in script 13). Units are those of the file.
#   Tasks (a window is positive when ...):
#     bump      any row in it has a speed-bump label
#     bad       at least half of its rows are bad road (either side); everything else is negative (MAIN)
#     bad_side  same positives; negatives only where at least half of the rows are good road; windows that
#               are mostly regular road are dropped (SIDE VERSION)
#   Split by route: A = drives 1/4/7, B = 2/5/8, C = 3/6/9 (same road, three cars). Threshold tuned on
#     two routes (best F1; ties go to the larger threshold), tested on the third, three times. No learning.
#   Scores per held-out route: precision, recall, F1, share of positive windows, F1 of calling every window
#     positive, AUROC (does not depend on the threshold). Also pooled over the three folds.
#   Decision rule (fixed 15 Dec 2026 before any score) [Assumed, Joel's call]:
#     bump AUROC >= 0.70 in all three folds -> the feature works, so the RoadSens-4M null is about the
#     potholes or their labels; otherwise suspect the feature.
#   Caveat printed with the result: bad road in PVS is almost all dirt and cobblestone (about 34 min),
#     only about 1 s is bad asphalt, so the "bad" task measures surface roughness, not damage.
#   Speed is not controlled: the mean speed of positive and negative windows is printed.
#
# How to run (Kaggle notebook, CPU, internet off; input jefmenegazzo/pvs-passive-vehicular-sensors-datasets):
#       !python 15_pvs_imu_test.py            (a few minutes; reads only the two CSV files of each drive, not the video)
#   Optional: PVS_MPU=dashboard (default) | above_suspension | below_suspension
#
# Expected output in /kaggle/working/phase3_15_pvs_imu/: windows_15.csv, folds_15.csv, summary_15.json.
#   End of run: "RESULT: ALL CHECKS PASSED". Column names are checked first; if one is missing the script
#   prints the columns it found and stops.
# Paste back: everything from "SUMMARY (15)" to the end.
# ---------------------------------------------------------------------------
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

INPUT_ROOT = os.environ.get("PVS_ROOT", "/kaggle/input")
OUT = os.path.join("/kaggle/working" if os.path.isdir("/kaggle/working") else ".", "phase3_15_pvs_imu")
MPU = os.environ.get("PVS_MPU", "dashboard")
ACC = [f"acc_{a}_{MPU}" for a in "xyz"]
WINDOW_S = 2.0                      # same as config.FUSION_WINDOW_S
DETREND_S = 1.0                     # same as config.FUSION_DETREND_S
MIN_FILL = 0.90                     # a window needs this share of its expected rows
HALF = 0.5                          # share of rows for "mostly bad" / "mostly good"
GRAVITY_RATIO = 2.0                 # the gravity axis must have at least twice the |mean| of the next axis
ROUTES = {"A": (1, 4, 7), "B": (2, 5, 8), "C": (3, 6, 9)}
AUROC_MIN = 0.70                    # decision rule, bump task, every fold
EXPECTED_BUMPS = 60                 # speed bump crossings stated for PVS (printed as a comparison only)
EXPECTED_DT = (0.0095, 0.0105)      # 100 Hz
TIE = 1e-12
TASKS = ["bump", "bad", "bad_side"]


# ---------------- pure functions (tested in tests/test_pvs_imu.py) ----------------
def detrend(x, step_s, span_s):
    """x minus its centred rolling mean over span_s seconds (whole samples, at least 1). NaN samples are skipped in the
    mean and stay NaN in the result."""
    x = np.asarray(x, dtype=float)
    if step_s <= 0 or span_s <= 0:
        raise ValueError("step and span must be positive")
    n = max(1, int(round(span_s / step_s)))
    return x - pd.Series(x).rolling(n, center=True, min_periods=1).mean().to_numpy()


def vertical_axis(means, ratio=GRAVITY_RATIO):
    """(column with the largest |mean|, whether it is at least `ratio` times the next one). means: {column: mean}."""
    order = sorted(means, key=lambda k: -abs(means[k]))
    nxt = abs(means[order[1]])
    return order[0], (abs(means[order[0]]) >= ratio * nxt if nxt > 0 else abs(means[order[0]]) > 0)


def runs(mask):
    """Number of unbroken runs of True in mask."""
    m = np.concatenate([[0], np.asarray(mask, bool).astype(int)])
    return int((np.diff(m) == 1).sum())


def build_windows(t, vert, bump, bad, reg, surf, speed, w=WINDOW_S, detrend_s=DETREND_S, min_fill=MIN_FILL):
    """Cut one drive into non-overlapping windows [start, start + w) from its first row, as long as the whole window
    lies inside the drive. t: row times (s, increasing); vert: vertical acceleration; bump, bad, reg: boolean per row
    (bump crossing; bad road on either side; regular and not bad); surf: {'asphalt', 'cobblestone', 'dirt'}: boolean per
    row; speed: m/s (NaN allowed). Returns (table, dropped) where dropped counts windows removed for gaps or no usable
    IMU sample. Table columns: start, n_rows, peak, bump, frac_bad, frac_reg, frac_good, speed, surface."""
    t = np.asarray(t, float)
    dt = float(np.median(np.diff(t)))
    flat = np.abs(detrend(vert, dt, detrend_s))
    expect = w / dt
    n_win = int(np.floor((t[-1] - t[0] + dt) / w + 1e-9))          # the last row ends its own 10 ms
    starts = t[0] + w * np.arange(n_win)
    lo = np.searchsorted(t, starts, side="left")
    hi = np.searchsorted(t, starts + w, side="left")

    def csum(a):
        return np.concatenate([[0], np.cumsum(np.asarray(a, float))])

    cb, cbad, creg = csum(bump), csum(bad), csum(reg)
    cs = {k: csum(v) for k, v in surf.items()}
    rows, dropped = [], 0
    for s, i, j in zip(starts, lo, hi):
        n = j - i
        seg = flat[i:j]
        seg = seg[np.isfinite(seg)]
        if n < min_fill * expect or len(seg) == 0:
            dropped += 1
            continue
        fb, fr = (cbad[j] - cbad[i]) / n, (creg[j] - creg[i]) / n
        sp = np.asarray(speed, float)[i:j]
        sp = sp[np.isfinite(sp)]
        counts = {k: v[j] - v[i] for k, v in cs.items()}
        rows.append(dict(start=float(s), n_rows=int(n), peak=float(seg.max()), bump=bool((cb[j] - cb[i]) > 0),
                         frac_bad=float(fb), frac_reg=float(fr), frac_good=float(1.0 - fb - fr),
                         speed=float(sp.mean()) if len(sp) else float("nan"),
                         surface=max(counts, key=counts.get)))
    cols = ["start", "n_rows", "peak", "bump", "frac_bad", "frac_reg", "frac_good", "speed", "surface"]
    return pd.DataFrame(rows, columns=cols), dropped


def task_labels(df, task):
    """(table of the windows used by the task, boolean label per window). Positive/negative rules in the header."""
    if task == "bump":
        return df, df["bump"].to_numpy(bool)
    if task == "bad":
        return df, (df["frac_bad"] >= HALF).to_numpy(bool)
    if task == "bad_side":
        pos = df["frac_bad"] >= HALF
        keep = df[pos | (df["frac_good"] >= HALF)]
        return keep, (keep["frac_bad"] >= HALF).to_numpy(bool)
    raise ValueError(f"unknown task {task!r}")


def confusion(pred, label):
    pred, label = np.asarray(pred, bool), np.asarray(label, bool)
    return dict(tp=int((pred & label).sum()), fp=int((pred & ~label).sum()),
                fn=int((~pred & label).sum()), tn=int((~pred & ~label).sum()))


def prf(tp, fp, fn):
    """(precision, recall, F1); NaN where undefined; no division by zero (same rule as script 13)."""
    p = float("nan") if tp + fp == 0 else tp / (tp + fp)
    r = float("nan") if tp + fn == 0 else tp / (tp + fn)
    d = 2 * tp + fp + fn
    return p, r, (float("nan") if d == 0 else 2 * tp / d)


def best_threshold(scores, labels):
    """Threshold t > 0 (taken from the scores) whose call 'score >= t' has the best F1; a tie goes to the larger t.
    Returns (t, F1) or (None, NaN) when no score is above 0 or there is no positive window to tune on."""
    s = np.asarray(scores, float)
    y = np.asarray(labels, bool)
    if not y.any():
        return None, float("nan")
    cand = np.unique(s[np.isfinite(s) & (s > 0)])
    if len(cand) == 0:
        return None, float("nan")
    npos, best_t, best_f = int(y.sum()), None, -1.0
    for c in cand:
        pred = s >= c
        d = int(pred.sum()) + npos
        f = 0.0 if d == 0 else 2 * int((pred & y).sum()) / d
        if f >= best_f - TIE:
            best_t, best_f = float(c), max(f, best_f)
    return best_t, best_f


def auroc(scores, labels):
    """Probability that a positive window scores higher than a negative one (ties count half). NaN when one class is empty."""
    s = pd.Series(np.asarray(scores, float))
    y = np.asarray(labels, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = s.rank(method="average").to_numpy()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def run_fold(win, task, held):
    """Tune on the windows of the other routes, call the held-out route. win: windows with 'drive' and 'route'.
    Returns a dict with threshold and scores."""
    used, y = task_labels(win, task)
    used = used.assign(label=y)
    tune, test = used[used["route"] != held], used[used["route"] == held]
    assert held not in set(tune["route"]) and not (set(tune["drive"]) & set(test["drive"]))
    thr, f_tune = best_threshold(tune["peak"], tune["label"])
    pred = np.zeros(len(test), bool) if thr is None else (test["peak"].to_numpy() >= thr)
    cf = confusion(pred, test["label"])
    p, r, f = prf(cf["tp"], cf["fp"], cf["fn"])
    npos = int(test["label"].sum())
    base = prf(npos, len(test) - npos, 0)[2] if len(test) else float("nan")
    return dict(task=task, held_out=held, tuning_windows=len(tune), tuning_positives=int(tune["label"].sum()),
                test_windows=len(test), test_positives=npos, threshold=thr, tuning_f1=f_tune, **cf,
                precision=p, recall=r, f1=f, positive_share=(npos / len(test) if len(test) else float("nan")),
                all_positive_f1=base, auroc=auroc(test["peak"], test["label"]))


def decide(bump_aurocs, minimum=AUROC_MIN):
    """Decision rule on the three held-out bump AUROCs."""
    a = np.asarray(bump_aurocs, float)
    if len(a) == 0 or not np.isfinite(a).all():
        return "UNDEFINED (a fold has no bump window or no other window)"
    if (a >= minimum).all():
        return "FEATURE WORKS on speed bumps: the RoadSens-4M null is about the potholes or their labels"
    return "SUSPECT THE FEATURE: bump AUROC is below 0.70 in at least one fold"


# ---------------- Kaggle part ----------------
def find_files(drive):
    hits = [p for p in glob.glob(f"{INPUT_ROOT}/**/dataset_labels.csv", recursive=True)
            if os.path.basename(os.path.dirname(p)).replace(" ", "") == f"PVS{drive}"]
    if len(hits) != 1:
        sys.exit(f"STOP: expected one label file for drive {drive}, found {hits}. Is the dataset attached as an input?")
    return os.path.dirname(hits[0])


def load_drive(drive, problems):
    folder = find_files(drive)
    lab = pd.read_csv(os.path.join(folder, "dataset_labels.csv"))
    mpu = pd.read_csv(os.path.join(folder, "dataset_gps_mpu_left.csv"))
    need_l = ["good_road_left", "regular_road_left", "bad_road_left", "good_road_right", "regular_road_right",
              "bad_road_right", "asphalt_road", "cobblestone_road", "dirt_road"]
    bump_cols = [c for c in lab.columns if c.startswith("speed_bump")]
    miss = [c for c in need_l if c not in lab.columns] + ([] if bump_cols else ["speed_bump*"]) + \
           [c for c in ACC + ["timestamp", "speed"] if c not in mpu.columns]
    if miss:
        print(f"STOP: drive {drive}: missing columns {miss}\n  label file has: {list(lab.columns)}\n  sensor file has: {list(mpu.columns)}")
        sys.exit(1)
    if len(lab) != len(mpu):
        problems.append(f"drive {drive}: label rows {len(lab)} differ from sensor rows {len(mpu)}")
        sys.exit(f"STOP: drive {drive}: label rows and sensor rows differ")
    t = mpu["timestamp"].to_numpy(float)
    if not (np.diff(t) > 0).all():
        problems.append(f"drive {drive}: sensor time does not strictly increase")
    acc = mpu[ACC].to_numpy(float)
    col, strong = vertical_axis({c: float(np.nanmean(acc[:, k])) for k, c in enumerate(ACC)})
    bad = ((lab.bad_road_left == 1) | (lab.bad_road_right == 1)).to_numpy()
    reg = (~bad & ((lab.regular_road_left == 1) | (lab.regular_road_right == 1))).to_numpy()
    bump = (lab[bump_cols] == 1).any(axis=1).to_numpy()
    surf = {k: (lab[f"{k}_road"] == 1).to_numpy() for k in ("asphalt", "cobblestone", "dirt")}
    win, dropped = build_windows(t, acc[:, ACC.index(col)], bump, bad, reg, surf, mpu["speed"].to_numpy(float))
    dt = float(np.median(np.diff(t)))
    info = dict(drive=drive, rows=len(t), seconds=float(t[-1] - t[0]), dt=dt, nan_acc_rows=int(np.isnan(acc).any(axis=1).sum()),
                gravity_axis=col, gravity_clear=bool(strong), windows=len(win), dropped=dropped,
                bump_rows=int(bump.sum()), bump_crossings=runs(bump), bad_rows=int(bad.sum()), bump_columns=bump_cols)
    return win.assign(drive=drive), info


def main():
    problems = []

    def check(ok, text):
        print(("OK       " if ok else "PROBLEM  ") + text)
        if not ok:
            problems.append(text)
        return ok

    os.makedirs(OUT, exist_ok=True)
    frames, infos = [], []
    for d in range(1, 10):
        w, info = load_drive(d, problems)
        frames.append(w)
        infos.append(info)
        print(f"drive {d}: {info['rows']} rows, {info['seconds']:.0f} s, step {info['dt'] * 1000:.2f} ms, "
              f"vertical {info['gravity_axis']}, {info['windows']} windows ({info['dropped']} dropped), "
              f"{info['bump_crossings']} bump crossings, NaN rows {info['nan_acc_rows']}", flush=True)
    win = pd.concat(frames, ignore_index=True)
    route_of = {d: r for r, ds in ROUTES.items() for d in ds}
    win["route"] = win["drive"].map(route_of)
    inf = pd.DataFrame(infos)

    check(sorted(route_of) == list(range(1, 10)) and all(len(v) == 3 for v in ROUTES.values()),
          "the three routes hold each of the 9 drives exactly once")
    check(inf["dt"].between(*EXPECTED_DT).all(), "every drive's sensor step is 10 ms (100 Hz)")
    check(bool(inf["gravity_clear"].all()), f"one gravity axis per drive (|mean| at least {GRAVITY_RATIO:g} times the next axis): "
                                            f"{dict(zip(inf['drive'], inf['gravity_axis']))}")
    check(win["peak"].notna().all() and (win["peak"] >= 0).all(), "IMU peak known and not negative in every kept window")
    check(win["n_rows"].min() >= MIN_FILL * WINDOW_S / inf["dt"].max(), "every kept window has at least 90% of its rows")
    check(inf["dropped"].sum() <= 0.02 * (inf["windows"].sum() + inf["dropped"].sum()), f"at most 2% of windows dropped for gaps ({int(inf['dropped'].sum())} dropped)")
    check(abs(win["frac_bad"] + win["frac_reg"] + win["frac_good"] - 1).max() < 1e-9, "good + regular + bad = 1 in every window")
    n_cross = int(inf["bump_crossings"].sum())
    print(f"INFO     speed-bump crossings found in the labels: {n_cross} (PVS description: {EXPECTED_BUMPS}); "
          f"label columns used: {inf['bump_columns'].iloc[0]}")

    folds = []
    for task in TASKS:
        for held in ROUTES:
            folds.append(run_fold(win, task, held))
    fd = pd.DataFrame(folds)
    for task in TASKS:
        f = fd[fd["task"] == task]
        check(bool((f["tp"] + f["fp"] + f["fn"] + f["tn"] == f["test_windows"]).all()), f"{task}: confusion counts add up to the test windows in each fold")
        check(bool((f["test_positives"] > 0).all()), f"{task}: every held-out route has positive windows")
        check(bool(f["threshold"].notna().all()), f"{task}: a threshold was found in every fold")

    win.to_csv(os.path.join(OUT, "windows_15.csv"), index=False)
    fd.to_csv(os.path.join(OUT, "folds_15.csv"), index=False)
    verdict = decide(fd[fd["task"] == "bump"].sort_values("held_out")["auroc"])
    pooled = {}
    for task in TASKS:
        f = fd[fd["task"] == task]
        cf = {k: int(f[k].sum()) for k in ("tp", "fp", "fn", "tn")}
        p, r, ff = prf(cf["tp"], cf["fp"], cf["fn"])
        n = sum(cf.values())
        pooled[task] = dict(windows=n, positives=cf["tp"] + cf["fn"], **cf, precision=p, recall=r, f1=ff,
                            all_positive_f1=prf(cf["tp"] + cf["fn"], n - cf["tp"] - cf["fn"], 0)[2], mean_auroc=float(np.nanmean(f["auroc"])))
    bad_pos = win[win["frac_bad"] >= HALF]
    pos_b, neg_b = win[win["bump"]], win[~win["bump"]]
    summary = dict(script="15", window_s=WINDOW_S, detrend_s=DETREND_S, mpu=MPU, routes=ROUTES, windows=len(win),
                   dropped_windows=int(inf["dropped"].sum()), bump_crossings=n_cross, folds=folds, pooled=pooled, verdict=verdict,
                   bad_positive_windows_by_surface=bad_pos["surface"].value_counts().to_dict(), problems=problems,
                   labels="Measured on PVS labels (rough road and speed bumps only; no pothole labels). Window length, 90% fill, "
                          "half-window rule, AUROC 0.70 rule: Assumed / agreed 15 Dec 2026")
    with open(os.path.join(OUT, "summary_15.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    f3 = lambda x: "   n/a" if x is None or not np.isfinite(x) else f"{x:6.3f}"  # noqa: E731
    print("\n\nSUMMARY (15)  [PVS, IMU only; thresholds tuned on two routes, tested on the third; labels: speed bumps and rough road, no potholes]")
    print(f"{len(win)} windows of {WINDOW_S:g} s ({int(inf['dropped'].sum())} dropped for gaps), MPU {MPU}, "
          f"vertical axis per drive: {dict(zip(inf['drive'], inf['gravity_axis']))}")
    for task in TASKS:
        print(f"\nTask {task}")
        print(f"{'held out':>8} {'thr':>8} {'windows':>8} {'pos':>5} {'share':>6} {'prec':>6} {'recall':>6} {'F1':>6} {'all-pos F1':>10} {'AUROC':>6}")
        for _, r in fd[fd["task"] == task].iterrows():
            print(f"{r['held_out']:>8} {f3(r['threshold']):>8} {r['test_windows']:>8} {r['test_positives']:>5} {f3(r['positive_share']):>6} "
                  f"{f3(r['precision']):>6} {f3(r['recall']):>6} {f3(r['f1']):>6} {f3(r['all_positive_f1']):>10} {f3(r['auroc']):>6}")
        q = pooled[task]
        print(f"{'pooled':>8} {'':>8} {q['windows']:>8} {q['positives']:>5} {f3(q['positives'] / q['windows']):>6} {f3(q['precision']):>6} "
              f"{f3(q['recall']):>6} {f3(q['f1']):>6} {f3(q['all_positive_f1']):>10} {f3(q['mean_auroc']):>6}  (AUROC = mean of folds)")
    print(f"\nMean IMU peak: bump windows {pos_b['peak'].mean():.2f}, other windows {neg_b['peak'].mean():.2f}; "
          f"mean speed: bump windows {pos_b['speed'].mean() * 3.6:.1f} km/h, other windows {neg_b['speed'].mean() * 3.6:.1f} km/h")
    allb = win[win["frac_bad"] >= HALF]
    print(f"Mean IMU peak: bad-road windows {allb['peak'].mean():.2f}, other windows {win[win['frac_bad'] < HALF]['peak'].mean():.2f}; "
          f"mean speed {allb['speed'].mean() * 3.6:.1f} vs {win[win['frac_bad'] < HALF]['speed'].mean() * 3.6:.1f} km/h")
    print(f"Bad-road windows by main surface: {bad_pos['surface'].value_counts().to_dict()}  "
          f"(so the bad-road task is mostly a dirt / cobblestone test)")
    print(f"\nDECISION RULE (bump AUROC >= {AUROC_MIN:g} in all three folds): {verdict}")
    print("\nPROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print(f"Files saved in {OUT}")
    print("RESULT: ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

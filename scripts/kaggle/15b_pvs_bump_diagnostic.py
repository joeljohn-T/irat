# ---------------------------------------------------------------------------
# IRAT major project | Tier 1 (Detect) | Phase 3, camera + IMU fusion, PVS part
# 15b_pvs_bump_diagnostic.py      POST-HOC DIAGNOSTIC (designed after script 15's result, 15 Dec 2026)
#
# Why: script 15 (agreed test) gave bump AUROC 0.55 / 0.50 / 0.55, so by the fixed rule "suspect the feature".
#   But bump windows were driven at 17 km/h and the others at 36 km/h, half the windows are dirt or cobblestone,
#   and each bump label lasts a few seconds (60 crossings -> 142 windows). This script asks three questions,
#   with NO threshold and NO tuning, so it cannot be overfitted. Nothing here replaces script 15's result.
#     Q1 Speed and surface: is a bump stretch rougher than stretches of the SAME drive, SAME surface and
#        SIMILAR speed (+-5 km/h), at least 10 s from any bump? Score of a stretch = largest |a_z - 1 s mean|
#        from 1 s before the label start to 1 s after its end (same feature as script 15). Matched AUROC =
#        mean over bumps of the share of its controls that score lower (ties half). 0.5 = no signal.
#     Q2 Where is the jolt: mean |a_z - 1 s mean| from 5 s before to 10 s after each label start, bumps vs
#        their controls, in 0.25 s bins.
#     Q3 Sensor position: Q1 and Q2 for the three PVS accelerometers (dashboard, above_suspension,
#        below_suspension). Script 15 used dashboard only.
#   Also prints how long the bump labels are.
#
# How to run (Kaggle notebook, CPU, internet off; input jefmenegazzo/pvs-passive-vehicular-sensors-datasets):
#   paste the whole file into one cell and run it (a few minutes; CSV files only, no video).
#
# Expected output in /kaggle/working/phase3_15b_bump/: events_15b.csv (one row per bump and position),
#   trace_15b.csv (Q2 curves), summary_15b.json. End of run: "RESULT: ALL CHECKS PASSED".
# Paste back: everything from "SUMMARY (15b)" to the end.
# ---------------------------------------------------------------------------
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

INPUT_ROOT = os.environ.get("PVS_ROOT", "/kaggle/input")
OUT = os.path.join("/kaggle/working" if os.path.isdir("/kaggle/working") else ".", "phase3_15b_bump")
POSITIONS = ["dashboard", "above_suspension", "below_suspension"]
HZ = 100
DETREND_S = 1.0                 # same as script 15 / config.FUSION_DETREND_S
PAD_S = 1.0                     # score span = label start - 1 s to label end + 1 s
SPEED_TOL_KMH = 5.0             # control speed within this of the bump's mean speed
GAP_S = 10.0                    # controls at least this far from any bump row
CONTROLS_PER_BUMP = 20
CAND_STEP_S = 0.5               # candidate control starts every 0.5 s
TRACE = (-5.0, 10.0, 0.25)      # Q2: from, to, bin width (s), relative to label start
ROUTES = {"A": (1, 4, 7), "B": (2, 5, 8), "C": (3, 6, 9)}
SURFACES = ("asphalt", "cobblestone", "dirt")
SEED = 0


# ---------------- pure functions (tested in tests/test_pvs_bump_diagnostic.py) ----------------
def detrend(x, step_s, span_s):
    """Same as script 15: x minus its centred rolling mean over span_s (NaN skipped in the mean, stays NaN)."""
    x = np.asarray(x, dtype=float)
    if step_s <= 0 or span_s <= 0:
        raise ValueError("step and span must be positive")
    n = max(1, int(round(span_s / step_s)))
    return x - pd.Series(x).rolling(n, center=True, min_periods=1).mean().to_numpy()


def vertical_axis(means, ratio=2.0):
    """Same as script 15: (column with the largest |mean|, whether it is at least ratio x the next one)."""
    order = sorted(means, key=lambda k: -abs(means[k]))
    nxt = abs(means[order[1]])
    return order[0], (abs(means[order[0]]) >= ratio * nxt if nxt > 0 else abs(means[order[0]]) > 0)


def event_runs(mask):
    """[(i, j)] row ranges [i, j) of each unbroken run of True."""
    m = np.concatenate([[0], np.asarray(mask, bool).astype(int), [0]])
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def csum(a):
    return np.concatenate([[0.0], np.cumsum(np.nan_to_num(np.asarray(a, float)))])


def span_max(x, i, j):
    """nanmax of x[i:j] after clipping to the array; NaN when nothing usable."""
    i, j = max(0, i), min(len(x), j)
    seg = x[i:j]
    seg = seg[np.isfinite(seg)]
    return float(seg.max()) if len(seg) else float("nan")


def matched_controls(n, length, surface_code, ev_surface, speed_kmh, ev_speed, bump, k, rng,
                     step=int(CAND_STEP_S * HZ), tol=SPEED_TOL_KMH, gap=int(GAP_S * HZ)):
    """Up to k control starts c (row index) in one drive: [c, c + length) lies in the drive, is mostly ev_surface
    (more than half its rows), has mean speed within tol of ev_speed, and no bump row lies in [c - gap, c + length + gap).
    surface_code: int per row; speed_kmh: per row (NaN allowed; rows with NaN speed count as 0 in the mean and are
    excluded from the count). Returns a sorted array (possibly empty)."""
    if length <= 0 or n < length:
        return np.array([], dtype=int)
    cand = np.arange(0, n - length + 1, step)
    sp = np.asarray(speed_kmh, float)
    cs, cn = csum(sp), csum(np.isfinite(sp))
    cb = csum(bump)
    cf = csum(np.asarray(surface_code) == ev_surface)
    cnt = cn[cand + length] - cn[cand]
    mean_sp = np.where(cnt > 0, (cs[cand + length] - cs[cand]) / np.where(cnt > 0, cnt, 1), np.nan)
    lo, hi = np.clip(cand - gap, 0, n), np.clip(cand + length + gap, 0, n)
    ok = ((cf[cand + length] - cf[cand]) > 0.5 * length) & (np.abs(mean_sp - ev_speed) <= tol) & ((cb[hi] - cb[lo]) == 0)
    good = cand[ok]
    if len(good) > k:
        good = rng.choice(good, k, replace=False)
    return np.sort(good)


def matched_share(ev_score, ctrl_scores):
    """Share of controls scoring below the bump (ties half); NaN with no usable control or no bump score."""
    c = np.asarray(ctrl_scores, float)
    c = c[np.isfinite(c)]
    if len(c) == 0 or not np.isfinite(ev_score):
        return float("nan")
    return float(((c < ev_score).sum() + 0.5 * (c == ev_score).sum()) / len(c))


def matched_auroc(shares):
    """Mean of the per-bump shares, ignoring NaN; NaN if none."""
    s = np.asarray(shares, float)
    s = s[np.isfinite(s)]
    return float(s.mean()) if len(s) else float("nan")


def trace_bins(x, anchors, spec=TRACE, hz=HZ):
    """Mean of x in bins relative to each anchor row, averaged over anchors. Anchors whose span leaves the drive are
    skipped for the bins that fall outside. Returns (bin starts in s, mean per bin, anchors used per bin)."""
    a, b, w = spec
    edges = np.arange(a, b + 1e-9, w)
    starts = edges[:-1]
    tot, cnt = np.zeros(len(starts)), np.zeros(len(starts))
    for r in anchors:
        for k, s in enumerate(starts):
            i, j = r + int(round(s * hz)), r + int(round((s + w) * hz))
            if i < 0 or j > len(x):
                continue
            seg = x[i:j]
            seg = seg[np.isfinite(seg)]
            if len(seg):
                tot[k] += seg.mean()
                cnt[k] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt > 0, tot / np.where(cnt > 0, cnt, 1), np.nan)
    return starts, mean, cnt


# ---------------- Kaggle part ----------------
def find_folder(drive):
    hits = [p for p in glob.glob(f"{INPUT_ROOT}/**/dataset_labels.csv", recursive=True)
            if os.path.basename(os.path.dirname(p)).replace(" ", "") == f"PVS{drive}"]
    if len(hits) != 1:
        sys.exit(f"STOP: expected one label file for drive {drive}, found {hits}. Is the dataset attached as an input?")
    return os.path.dirname(hits[0])


def main():
    problems = []

    def check(ok, text):
        print(("OK       " if ok else "PROBLEM  ") + text)
        if not ok:
            problems.append(text)
        return ok

    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    route_of = {d: r for r, ds in ROUTES.items() for d in ds}
    events, traces, axes, skipped = [], {p: dict(ev=[], ct=[]) for p in POSITIONS}, {}, set()
    lengths = []
    for d in range(1, 10):
        folder = find_folder(d)
        lab = pd.read_csv(os.path.join(folder, "dataset_labels.csv"))
        mpu = pd.read_csv(os.path.join(folder, "dataset_gps_mpu_left.csv"))
        if len(lab) != len(mpu):
            sys.exit(f"STOP: drive {d}: label rows and sensor rows differ")
        n = len(mpu)
        t = mpu["timestamp"].to_numpy(float)
        dt = float(np.median(np.diff(t)))
        check(0.0095 <= dt <= 0.0105, f"drive {d}: 100 Hz")
        bump = (lab[[c for c in lab.columns if c.startswith("speed_bump")]] == 1).any(axis=1).to_numpy()
        surf_code = np.select([lab[f"{s}_road"] == 1 for s in SURFACES], [0, 1, 2], -1)
        speed = mpu["speed"].to_numpy(float) * 3.6
        runs = event_runs(bump)
        lengths += [(j - i) / HZ for i, j in runs]
        for pos in POSITIONS:
            cols = [f"acc_{a}_{pos}" for a in "xyz"]
            if any(c not in mpu.columns for c in cols):
                if pos not in skipped:
                    print(f"INFO     no columns {cols} in drive {d}: position {pos} skipped. Columns: {list(mpu.columns)}")
                skipped.add(pos)
                continue
            acc = mpu[cols].to_numpy(float)
            col, clear = vertical_axis({c: float(np.nanmean(acc[:, k])) for k, c in enumerate(cols)})
            axes[(d, pos)] = col
            if not clear:
                problems.append(f"drive {d} {pos}: no clear gravity axis")
            flat = np.abs(detrend(acc[:, cols.index(col)], dt, DETREND_S))
            pad = int(PAD_S * HZ)
            for i, j in runs:
                L = (j - i) + 2 * pad
                ev_speed = float(np.nanmean(speed[i:j])) if np.isfinite(speed[i:j]).any() else float("nan")
                ev_surf = int(np.bincount(surf_code[i:j][surf_code[i:j] >= 0], minlength=3).argmax()) if (surf_code[i:j] >= 0).any() else -1
                ev_score = span_max(flat, i - pad, j + pad)
                ctrl = matched_controls(n, L, surf_code, ev_surf, speed, ev_speed, bump, CONTROLS_PER_BUMP, rng) if np.isfinite(ev_speed) and ev_surf >= 0 else np.array([], int)
                cs = [span_max(flat, c, c + L) for c in ctrl]
                events.append(dict(drive=d, route=route_of[d], position=pos, start_row=i, length_s=(j - i) / HZ,
                                   surface=SURFACES[ev_surf] if ev_surf >= 0 else "none", speed_kmh=ev_speed,
                                   score=ev_score, controls=len(cs), control_median=float(np.median(cs)) if cs else float("nan"),
                                   share=matched_share(ev_score, cs)))
                traces[pos]["ev"].append((d, flat, i))
                traces[pos]["ct"] += [(d, flat, int(c) + pad) for c in ctrl]   # align a control on its "label start"
        print(f"drive {d}: {len(runs)} bumps, positions done: {[p for p in POSITIONS if p not in skipped]}", flush=True)

    ev = pd.DataFrame(events)
    used = [p for p in POSITIONS if p not in skipped]
    check(len(used) >= 1 and "dashboard" in used, f"positions available: {used}")
    n_b = int((ev["position"] == used[0]).sum())
    check(n_b == 60, f"{n_b} bump crossings per position (PVS description: 60)")
    has_ctrl = ev.groupby("position")["controls"].apply(lambda c: (c > 0).mean())
    check(bool((has_ctrl >= 0.8).all()), f"at least 80% of bumps found matched controls: {has_ctrl.round(2).to_dict()}")

    rows = []
    trace_rows = []
    for pos in used:
        e = ev[ev["position"] == pos]
        row = dict(position=pos, bumps=len(e), with_controls=int((e["controls"] > 0).sum()),
                   auroc_all=matched_auroc(e["share"]))
        for r in ROUTES:
            row[f"auroc_{r}"] = matched_auroc(e.loc[e["route"] == r, "share"])
        for s in ("asphalt", "cobblestone"):
            sub = e[e["surface"] == s]
            row[f"auroc_{s}"], row[f"n_{s}"] = matched_auroc(sub["share"]), len(sub)
        row["median_bump_score"], row["median_control_score"] = float(e["score"].median()), float(e["control_median"].median())
        rows.append(row)
        # Q2 trace: per drive arrays, so build per anchor
        def avg(items):
            starts, tot, cnt = None, None, None
            for _, x, r in items:
                s, m, c = trace_bins(x, [r])
                if starts is None:
                    starts, tot, cnt = s, np.zeros(len(s)), np.zeros(len(s))
                ok = c > 0
                tot[ok] += m[ok]
                cnt[ok] += 1
            return starts, np.where(cnt > 0, tot / np.where(cnt > 0, cnt, 1), np.nan)
        s, m_ev = avg(traces[pos]["ev"])
        _, m_ct = avg(traces[pos]["ct"])
        for k in range(len(s)):
            trace_rows.append(dict(position=pos, from_s=float(s[k]), bump_mean=float(m_ev[k]), control_mean=float(m_ct[k])))
    res = pd.DataFrame(rows)
    tr = pd.DataFrame(trace_rows)
    ev.to_csv(os.path.join(OUT, "events_15b.csv"), index=False)
    tr.to_csv(os.path.join(OUT, "trace_15b.csv"), index=False)
    lengths = np.array(lengths)

    f3 = lambda x: "  n/a" if x is None or not np.isfinite(x) else f"{x:5.2f}"  # noqa: E731
    print("\n\nSUMMARY (15b)  [POST-HOC DIAGNOSTIC on PVS speed bumps; no tuning; does not replace script 15]")
    print(f"Bump label length: {len(lengths)} labels, median {np.median(lengths):.2f} s, shortest {lengths.min():.2f} s, longest {lengths.max():.2f} s")
    print(f"Bump surfaces: {ev[ev['position'] == used[0]]['surface'].value_counts().to_dict()}; "
          f"bump speed median {ev[ev['position'] == used[0]]['speed_kmh'].median():.1f} km/h")
    print(f"\nQ1+Q3  matched AUROC (bump vs same drive, same surface, speed +-{SPEED_TOL_KMH:g} km/h, >= {GAP_S:g} s from a bump; 0.5 = nothing)")
    print(f"{'position':<17} {'bumps':>5} {'w/ctrl':>6} {'all':>5} {'A':>5} {'B':>5} {'C':>5} {'asph':>5} {'(n)':>4} {'cobb':>5} {'(n)':>4} {'bump med':>8} {'ctrl med':>8}")
    for _, r in res.iterrows():
        print(f"{r['position']:<17} {r['bumps']:>5} {r['with_controls']:>6} {f3(r['auroc_all'])} {f3(r['auroc_A'])} {f3(r['auroc_B'])} {f3(r['auroc_C'])} "
              f"{f3(r['auroc_asphalt'])} {r['n_asphalt']:>4} {f3(r['auroc_cobblestone'])} {r['n_cobblestone']:>4} "
              f"{r['median_bump_score']:>8.2f} {r['median_control_score']:>8.2f}")
    print("\nQ2  mean |a_z - 1 s mean| around the label start (bump / control), 0.25 s bins; strongest bin = largest bump / control")
    for pos in used:
        t = tr[tr["position"] == pos].reset_index(drop=True)
        ratio = t["bump_mean"] / t["control_mean"].where(t["control_mean"] > 0)
        k = int(ratio.idxmax()) if ratio.notna().any() else -1
        print(f"  {pos}: peak at {t.loc[k, 'from_s']:+.2f} to {t.loc[k, 'from_s'] + TRACE[2]:+.2f} s, bump {t.loc[k, 'bump_mean']:.2f} vs control "
              f"{t.loc[k, 'control_mean']:.2f} (x{ratio[k]:.2f})" if k >= 0 else f"  {pos}: no trace")
        keep = t[(t["from_s"] >= -2) & (t["from_s"] < 6)]
        print("    s:     " + " ".join(f"{x:+5.2f}" for x in keep["from_s"]))
        print("    bump:  " + " ".join(f"{x:5.2f}" for x in keep["bump_mean"]))
        print("    ctrl:  " + " ".join(f"{x:5.2f}" for x in keep["control_mean"]))
    summary = dict(script="15b", post_hoc=True, positions=used, axes={f"{d}_{p}": c for (d, p), c in axes.items()},
                   label_length_s=dict(median=float(np.median(lengths)), min=float(lengths.min()), max=float(lengths.max())),
                   results=res.to_dict("records"), problems=problems,
                   labels="Measured on PVS labels; post-hoc diagnostic, designed after script 15's result")
    with open(os.path.join(OUT, "summary_15b.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    print("\nPROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print(f"Files saved in {OUT}")
    print("RESULT: ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

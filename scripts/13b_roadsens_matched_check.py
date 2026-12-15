# ---------------------------------------------------------------------------
# IRAT major project | Tier 1 (Detect) | Phase 3, camera + IMU fusion
# 13b_roadsens_matched_check.py      POST-HOC DIAGNOSTIC (designed 16 Dec 2026, after scripts 13 and 15b)
#
# Why: script 13 found that the IMU does not separate RoadSens-4M pothole stretches (mean window peak 2.54 m/s2
#   in them, 2.61 elsewhere). Script 15b showed on PVS that a similar null for speed bumps was mostly a speed
#   confound: once each bump was compared with road at the same speed, the IMU did see it (AUROC 0.73).
#   This script runs the same speed-matched check on the RoadSens-4M pothole stretches. NO threshold, NO
#   tuning, NO video. It does not replace or change the agreed fusion table of script 13.
#
#   For each hand-marked pothole stretch [a, b] (event rule of script 06b):
#     score    = largest |vertical acceleration - its 1 s centred mean| from a - 1 s to b + 1 s
#                (the same feature as script 13; vertical = along the phone's own gravity columns)
#     controls = up to 20 stretches of the SAME session and the SAME length (b - a + 2 s) whose mean speed is within
#                +-5 km/h of the stretch's mean speed, with at least 90% of their rows within +-10 km/h of it
#                (so a half fast, half slow window cannot pass as "same speed"), and that lie at least 10 s from
#                any labelled pothole or bump row (starts every 0.5 s, chosen at random with a fixed seed).
#                Sessions are short (often 1 to 3 minutes), so many stretches may find no control at 10 s: a second
#                pass with a 5 s gap is always run and printed beside the first as a sensitivity check.
#     share    = share of its controls with a LOWER score (ties half)
#   Matched AUROC = mean of the shares over the stretches (0.5 = no signal). Speed is not in the data as a column:
#   it is computed from the GPS points, one per second (as in script 10), as distance / 1 s, then a 3-point
#   median, then interpolated to the 0.01 s rows. The road SURFACE is not known in RoadSens-4M, so unlike on PVS
#   it is not matched.
#   Reported: all stretches; short (6 s or less) and longer ones; the 13 sessions of script 13 and all sessions
#   with pothole labels; per-session spread; a 95% interval from resampling whole sessions (stretches in one session
#   are not independent); the IMU averaged around the label start, stretches vs controls (0.25 s bins).
#   Labels are rough hand stretches that miss many real potholes, so a control may contain an unmarked pothole:
#   this makes the AUROC a LOWER bound of the true separation.
#
# Inputs (laptop): data/processed/roadsens4m_check/unpacked/ (the 0.01 s IMU rows, as in scripts 10 and 13)
#
# How to run (laptop, from D:\irat-major, inside .venv):
#     python scripts/13b_roadsens_matched_check.py
#   Needs numpy, pandas. Takes under a minute.
#
# Expected output in results/phase3_13b_matched/: events_13b.csv, trace_13b.csv, sessions_13b.csv,
#   summary_13b.json. End of run: "RESULT: ALL CHECKS PASSED".
# Paste back: the block from SUMMARY (13b) to the end.
# ---------------------------------------------------------------------------
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fc10 = _load("fc10_b", "10_fusion_data_check.py")      # session files, vertical acceleration, event rule (06b)
fc13 = _load("fc13_b", "13_fusion_scores.py")          # the detrend of script 13
COMBINED = fc10.COMBINED
OUT = ROOT / "results" / "phase3_13b_matched"

HZ = 100
PAD_S = 1.0                     # score span = stretch start - 1 s to end + 1 s
SPEED_TOL_KMH = 5.0
SPEED_BAND_KMH = 10.0           # at least BAND_SHARE of a control's rows must be this close to the stretch's speed
BAND_SHARE = 0.9
GAP_S = 10.0                    # controls at least this far from any labelled row (main pass)
GAP_SENS_S = 5.0                # sensitivity pass
CONTROLS_PER_EVENT = 20
CAND_STEP_S = 0.5
SHORT_S = 6.0                   # "short" stretch = 6 s or less (as in script 06b's counts)
MAX_KMH = 150.0                 # GPS speeds above this are treated as missing
TRACE = (-5.0, 10.0, 0.25)
N_BOOT = 2000
SEED = 0
MIN_CONTROLS_SHARE = 0.5        # check: at least half of the stretches should find a control


# ---------------- pure functions (tested in tests/test_matched_check.py) ----------------
def speed_kmh_rows(t, lat, lon, max_kmh=MAX_KMH):
    """Speed (km/h) at every row time t, from GPS: one point per second (first row in each second), distance between
    neighbouring points / their time difference, 3-point running median, then linear interpolation to the rows.
    Fewer than 2 points, or speeds above max_kmh, give NaN. Returns an array the length of t."""
    t = np.asarray(t, float)
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    out = np.full(len(t), np.nan)
    ok = np.isfinite(t) & np.isfinite(lat) & np.isfinite(lon)
    if ok.sum() < 2:
        return out
    tt, la, lo = t[ok], lat[ok], lon[ok]
    _, first = np.unique(np.floor((tt - tt.min()) / 1.0), return_index=True)
    if len(first) < 2:
        return out
    pt, pla, plo = tt[first], la[first], lo[first]
    m = fc10.to_metres(np.column_stack([pla, plo]), float(np.mean(pla)))
    dist = np.linalg.norm(np.diff(m, axis=0), axis=1)
    dts = np.diff(pt)
    v = np.where(dts > 0, dist / np.where(dts > 0, dts, 1.0), np.nan) * 3.6
    v = np.where(v <= max_kmh, v, np.nan)
    if len(v) >= 3:
        pad = np.concatenate([[v[0]], v, [v[-1]]])
        v = np.nanmedian(np.stack([pad[:-2], pad[1:-1], pad[2:]]), axis=0) if np.isfinite(pad).any() else v
    mid = (pt[:-1] + pt[1:]) / 2.0
    good = np.isfinite(v)
    if good.sum() == 0:
        return out
    return np.interp(t, mid[good], v[good])


def csum(a):
    return np.concatenate([[0.0], np.cumsum(np.nan_to_num(np.asarray(a, float)))])


def span_max(x, i, j):
    """Largest value of x[i:j] after clipping to the array; NaN when nothing usable."""
    i, j = max(0, i), min(len(x), j)
    seg = x[i:j]
    seg = seg[np.isfinite(seg)]
    return float(seg.max()) if len(seg) else float("nan")


def label_mask(t, events):
    """Boolean per row: the row time lies in any event [a, b] (closed)."""
    t = np.asarray(t, float)
    m = np.zeros(len(t), bool)
    for a, b in events:
        m |= (t >= a) & (t <= b)
    return m


def matched_controls(n, length, speed_kmh, ev_speed, labelled, k, rng,
                     step=int(CAND_STEP_S * HZ), tol=SPEED_TOL_KMH, gap=int(GAP_S * HZ),
                     band=SPEED_BAND_KMH, band_share=BAND_SHARE):
    """Up to k control start rows c: [c, c + length) inside the session, mean speed within tol of ev_speed, at least
    band_share of its rows with known speed within band of ev_speed, and no labelled row in [c - gap, c + length + gap).
    Speed NaN rows are left out; a stretch with no speed never matches. Returns a sorted int array (possibly empty)."""
    if length <= 0 or n < length or not np.isfinite(ev_speed):
        return np.array([], dtype=int)
    cand = np.arange(0, n - length + 1, step)
    sp = np.asarray(speed_kmh, float)
    cs, cn, cl = csum(sp), csum(np.isfinite(sp)), csum(labelled)
    cnt = cn[cand + length] - cn[cand]
    mean_sp = np.where(cnt > 0, (cs[cand + length] - cs[cand]) / np.where(cnt > 0, cnt, 1), np.nan)
    lo, hi = np.clip(cand - gap, 0, n), np.clip(cand + length + gap, 0, n)
    near = csum(np.isfinite(sp) & (np.abs(sp - ev_speed) <= band))
    in_band = np.where(cnt > 0, (near[cand + length] - near[cand]) / np.where(cnt > 0, cnt, 1), 0.0)
    ok = (np.abs(mean_sp - ev_speed) <= tol) & (in_band >= band_share) & ((cl[hi] - cl[lo]) == 0)
    good = cand[ok]
    if len(good) > k:
        good = rng.choice(good, k, replace=False)
    return np.sort(good)


def matched_share(ev_score, ctrl_scores):
    """Share of controls scoring below the stretch (ties half); NaN with no usable control or no stretch score."""
    c = np.asarray(ctrl_scores, float)
    c = c[np.isfinite(c)]
    if len(c) == 0 or not np.isfinite(ev_score):
        return float("nan")
    return float(((c < ev_score).sum() + 0.5 * (c == ev_score).sum()) / len(c))


def matched_auroc(shares):
    """Mean of the shares, NaN ignored; NaN if none."""
    s = np.asarray(shares, float)
    s = s[np.isfinite(s)]
    return float(s.mean()) if len(s) else float("nan")


def cluster_bootstrap(shares_by_cluster, n_boot=N_BOOT, seed=SEED, level=0.95):
    """95% interval of the matched AUROC when whole clusters (sessions) are resampled with replacement.
    shares_by_cluster: {cluster: array of shares}. Returns (low, high); (NaN, NaN) with fewer than 2 clusters that
    have a usable share."""
    arrs = [np.asarray(v, float)[np.isfinite(v)] for v in shares_by_cluster.values()]
    arrs = [a for a in arrs if len(a)]
    if len(arrs) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(arrs), len(arrs))
        vals[b] = np.concatenate([arrs[i] for i in pick]).mean()
    lo, hi = np.percentile(vals, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def trace_bins(x, anchors, spec=TRACE, hz=HZ):
    """Mean of x in bins relative to each anchor row, averaged over anchors (a bin outside the session is skipped for
    that anchor). Returns (bin starts in s, mean per bin, anchors used per bin)."""
    a, b, w = spec
    starts = np.arange(a, b + 1e-9, w)[:-1]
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


def session_events(t, flat, speed, pothole, bump, rng, gap_s=GAP_S):
    """One row per pothole stretch of a session: score, mean speed, controls, share. Also returns the anchors
    (row indices) of the stretches and of their controls for the trace. t: row times, flat: |detrended vertical acc|."""
    labelled = label_mask(t, pothole + bump)
    n, pad = len(t), int(PAD_S * HZ)
    rows, ev_anchor, ct_anchor = [], [], []
    for a, b in pothole:
        i, j = int(np.searchsorted(t, a, side="left")), int(np.searchsorted(t, b, side="right"))
        sp = speed[i:j]
        ev_speed = float(np.nanmean(sp)) if np.isfinite(sp).any() else float("nan")
        L = (j - i) + 2 * pad
        score = span_max(flat, i - pad, j + pad)
        ctrl = matched_controls(n, L, speed, ev_speed, labelled, CONTROLS_PER_EVENT, rng, gap=int(gap_s * HZ))
        cs = [span_max(flat, int(c), int(c) + L) for c in ctrl]
        rows.append(dict(start_s=float(a), length_s=float(b - a), speed_kmh=ev_speed, score=score, controls=len(cs),
                         control_median=float(np.median(cs)) if cs else float("nan"), share=matched_share(score, cs)))
        ev_anchor.append(i)
        ct_anchor += [int(c) + pad for c in ctrl]
    return rows, ev_anchor, ct_anchor


# ---------------- main ----------------
def f3(x):
    return "  n/a" if x is None or not np.isfinite(x) else f"{x:5.2f}"


def group_line(name, e, share="share", ctrl="controls"):
    sh = {s: g[share].to_numpy() for s, g in e.groupby("session")}
    lo, hi = cluster_bootstrap(sh)
    n_ctrl = int((e[ctrl] > 0).sum())
    return (f"{name:<38} {len(e):>5} {n_ctrl:>6} {e['session'].nunique():>5} "
            f"{f3(matched_auroc(e[share]))} {f3(lo)} {f3(hi)}"), dict(group=name, stretches=len(e), with_controls=n_ctrl,
                                                                     sessions=int(e["session"].nunique()), auroc=matched_auroc(e[share]),
                                                                     ci_low=lo, ci_high=hi)


def main():
    problems = []

    def check(ok, text):
        print(("OK       " if ok else "PROBLEM  ") + text)
        if not ok:
            problems.append(text)
        return ok

    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    in13 = set(config.FUSION_SESSIONS) - set(config.FUSION_NO_VIDEO)
    files = sorted((int(p.stem) for p in COMBINED.glob("*.csv") if p.stem.isdigit()))
    print(f"{len(files)} session files in the combined folder; {len(in13)} sessions are the script 13 set")
    events, sess_rows, traces = [], [], dict(ev=[], ct=[])
    for s in files:
        d = pd.read_csv(fc10.session_file(s), low_memory=False)
        need = [c for c in fc10.NEEDED if c not in d.columns]
        if need:
            print(f"session {s}: skipped, missing {need}")
            continue
        d = d.sort_values("seconds_elapsed")
        t = d["seconds_elapsed"].to_numpy(float)
        text = d["annotation_text"].tolist()
        pot = fc10.rs06b.runs(t, text, "pothole")
        if not pot:
            continue
        bump = fc10.rs06b.runs(t, text, "bump")
        vert = fc10.vertical_acc(d[fc10.ACC].to_numpy(float), d[fc10.GRAV].to_numpy(float))
        dt = float(np.median(np.diff(t)))
        flat = np.abs(fc13.detrend(vert, dt, config.FUSION_DETREND_S))
        speed = speed_kmh_rows(t, d["location_latitude"], d["location_longitude"])
        rows, ev_a, ct_a = session_events(t, flat, speed, pot, bump, rng)
        rows_s, _, _ = session_events(t, flat, speed, pot, bump, np.random.default_rng(SEED + s), gap_s=GAP_SENS_S)
        for r, q in zip(rows, rows_s):
            r.update(session=s, in_script13=s in in13, controls_sens=q["controls"], share_sens=q["share"])
        events += rows
        traces["ev"] += [(flat, r) for r in ev_a]
        traces["ct"] += [(flat, r) for r in ct_a]
        sess_rows.append(dict(session=s, in_script13=s in in13, stretches=len(pot), step_s=round(dt, 4),
                              speed_known_share=round(float(np.isfinite(speed).mean()), 3),
                              median_speed_kmh=round(float(np.nanmedian(speed)), 1) if np.isfinite(speed).any() else float("nan"),
                              nan_vertical_share=round(float(np.isnan(vert).mean()), 4)))
    ev = pd.DataFrame(events)
    ss = pd.DataFrame(sess_rows)
    if ev.empty:
        print("STOP: no pothole stretches found. Is data/processed/roadsens4m_check/unpacked/ in place?")
        sys.exit(1)

    check(set(ss.loc[ss["in_script13"], "session"]) <= in13 and len(ss) > 0, f"{len(ss)} sessions with pothole labels ({int(ss['in_script13'].sum())} of the script 13 set)")
    check(bool(ss["step_s"].between(0.0085, 0.0115).all()), "every session has 0.01 s rows")
    check(float(ss["speed_known_share"].min()) >= 0.9, f"speed known on at least 90% of rows in every session (lowest {ss['speed_known_share'].min():.2f})")
    check(float(ss["nan_vertical_share"].max()) < 0.01, "vertical acceleration missing on under 1% of rows")
    check(bool(ev["speed_kmh"].notna().mean() >= 0.9), f"{ev['speed_kmh'].notna().mean():.0%} of stretches have a mean speed")
    has, has_s = float((ev["controls"] > 0).mean()), float((ev["controls_sens"] > 0).mean())
    check(max(has, has_s) >= MIN_CONTROLS_SHARE,
          f"stretches with at least one matched control: {has:.0%} at a {GAP_S:g} s gap, {has_s:.0%} at a {GAP_SENS_S:g} s gap (need {MIN_CONTROLS_SHARE:.0%} in one of them)")
    check(bool((ev["controls"] <= CONTROLS_PER_EVENT).all()), f"no stretch has more than {CONTROLS_PER_EVENT} controls")
    s13 = ev[ev["in_script13"]]
    check(len(s13) > 0, f"{len(s13)} stretches in the script 13 sessions")

    starts = np.arange(TRACE[0], TRACE[1] + 1e-9, TRACE[2])[:-1]
    tr = {}
    for name in ("ev", "ct"):
        tot, cnt = np.zeros(len(starts)), np.zeros(len(starts))
        for x, r in traces[name]:
            _, m_, c_ = trace_bins(x, [r])
            ok = c_ > 0
            tot[ok] += m_[ok]
            cnt[ok] += 1
        tr[name] = np.where(cnt > 0, tot / np.where(cnt > 0, cnt, 1), np.nan)
    trace = pd.DataFrame(dict(from_s=starts, stretch_mean=tr["ev"], control_mean=tr["ct"]))
    ev.to_csv(OUT / "events_13b.csv", index=False)
    ss.to_csv(OUT / "sessions_13b.csv", index=False)
    trace.to_csv(OUT / "trace_13b.csv", index=False)

    groups = [("all stretches, all sessions", ev), ("script 13 sessions", s13),
              (f"short (<= {SHORT_S:g} s), all sessions", ev[ev["length_s"] <= SHORT_S]),
              (f"short (<= {SHORT_S:g} s), script 13 sessions", s13[s13["length_s"] <= SHORT_S]),
              (f"longer (> {SHORT_S:g} s), all sessions", ev[ev["length_s"] > SHORT_S])]
    lines, recs, lines_s, recs_s = [], [], [], []
    for name, e in groups:
        if len(e):
            l, r = group_line(name, e)
            lines.append(l)
            recs.append(r)
            l, r = group_line(name, e, "share_sens", "controls_sens")
            lines_s.append(l)
            recs_s.append(r)
    per = ev.groupby("session")["share"].apply(matched_auroc).dropna()
    above = int((per > 0.5).sum())

    print("\n\nSUMMARY (13b)  [RoadSens-4M, POST-HOC speed-matched IMU check; no tuning; does not change script 13's table]")
    print(f"{len(ev)} pothole stretches in {ev['session'].nunique()} sessions; median length {ev['length_s'].median():.1f} s, "
          f"median speed {ev['speed_kmh'].median():.1f} km/h; controls: same session, same length, speed +-{SPEED_TOL_KMH:g} km/h, "
          f">= {GAP_S:g} s from any label, 90% of rows within +-{SPEED_BAND_KMH:g} km/h (up to {CONTROLS_PER_EVENT} each)")
    hdr = f"{'group':<38} {'str.':>5} {'w/ctrl':>6} {'sess':>5} {'AUROC':>5} {'low':>5} {'high':>5}"
    print(f"\nMATCHED AUROC, controls >= {GAP_S:g} s from any label (share of controls scoring lower; 0.5 = nothing; 95% interval: whole sessions resampled)")
    print(hdr)
    print("\n".join(lines))
    print(f"\nSENSITIVITY, controls >= {GAP_SENS_S:g} s from any label")
    print(hdr)
    print("\n".join(lines_s))
    print(f"\nPer session (sessions with a matched AUROC): {len(per)}; above 0.5 in {above}; "
          f"min / median / max {f3(per.min())} {f3(per.median())} {f3(per.max())}")
    print(f"Median score: stretches {ev['score'].median():.2f}, their controls (10 s gap) {ev['control_median'].median():.2f} m/s2")
    keep = trace[(trace["from_s"] >= -2) & (trace["from_s"] < 6)]
    ratio = trace["stretch_mean"] / trace["control_mean"].where(trace["control_mean"] > 0)
    k = int(ratio.idxmax()) if ratio.notna().any() else -1
    print("\nIMU around the stretch start, mean |a_z - 1 s mean| in m/s2 (0.25 s bins)")
    if k >= 0:
        print(f"  strongest bin {trace.loc[k, 'from_s']:+.2f} to {trace.loc[k, 'from_s'] + TRACE[2]:+.2f} s: stretch {trace.loc[k, 'stretch_mean']:.2f} "
              f"vs control {trace.loc[k, 'control_mean']:.2f} (x{ratio[k]:.2f})")
    print("  s:       " + " ".join(f"{x:+5.2f}" for x in keep["from_s"]))
    print("  stretch: " + " ".join(f"{x:5.2f}" for x in keep["stretch_mean"]))
    print("  control: " + " ".join(f"{x:5.2f}" for x in keep["control_mean"]))
    main_r = next(r for r in recs if r["group"] == "all stretches, all sessions")
    note = ""
    if not np.isfinite(main_r["auroc"]):
        main_r = next(r for r in recs_s if r["group"] == "all stretches, all sessions")
        note = f" [from the {GAP_SENS_S:g} s sensitivity pass: no stretch found a control at {GAP_S:g} s]"
    if not np.isfinite(main_r["auroc"]):
        reading = "UNDEFINED: no stretch found a speed-matched control in either pass"
    elif np.isfinite(main_r["ci_low"]) and main_r["ci_low"] > 0.5:
        reading = "ABOVE 0.5 (interval excludes 0.5): speed was hiding a signal; a speed-aware IMU design is a candidate"
    elif np.isfinite(main_r["ci_high"]) and main_r["ci_high"] < 0.5:
        reading = "BELOW 0.5 (interval excludes 0.5): pothole stretches are smoother than same-speed road"
    else:
        reading = "NOT CLEARLY DIFFERENT FROM 0.5: the IMU does not separate these stretches even at matched speed"
    reading += note
    cov = f"controls found for {has:.0%} of stretches at {GAP_S:g} s and {has_s:.0%} at {GAP_SENS_S:g} s"
    if max(has, has_s) < MIN_CONTROLS_SHARE:
        reading = f"INCONCLUSIVE ({cov}, below {MIN_CONTROLS_SHARE:.0%}): only matchable stretches are scored, which may not represent all stretches. Pass-by-pass: {reading}"
    print(f"\nREADING (all stretches, all sessions): {reading}")
    print("Caveats: labels are rough hand stretches and miss real potholes (a control may hold one: AUROC is a lower bound); "
          "road surface is not matched; speed comes from GPS.")
    summary = dict(script="13b", post_hoc=True, stretches=len(ev), sessions=int(ev["session"].nunique()), groups=recs, groups_sensitivity=recs_s,
                   per_session=dict(n=int(len(per)), above_half=above, min=float(per.min()), median=float(per.median()), max=float(per.max())),
                   reading=reading, problems=problems,
                   labels="Measured on hand-marked stretches; post-hoc diagnostic designed after scripts 13 and 15b; "
                          "speed tolerance, control count, 10 s gap, 6 s split: Assumed")
    (OUT / "summary_13b.json").write_text(json.dumps(summary, indent=2, default=str))
    print("\nPROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print(f"Files saved in {OUT}")
    print("RESULT: ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

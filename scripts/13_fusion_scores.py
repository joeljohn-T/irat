# ---------------------------------------------------------------------------
# IRAT major project | Tier 1 (Detect) | Phase 3, fusion: scores (camera, IMU, and their combinations)
# 13_fusion_scores.py
#
# What it does: scores five ways of finding potholes on the 13 RoadSens-4M sessions whose video exists,
#   all on the same non-overlapping 2 s windows (FUSION_WINDOW_S) of the shared video / IMU clock:
#     camera only | IMU only | OR | AND | weighted (1.0 x camera + 0.6 x IMU) / 1.6
#   Window label: the window overlaps a hand-marked pothole stretch (same rule as script 10).
#   The labels are rough stretches pressed by hand, and many real potholes are not marked, so
#   precision here is a LOWER bound and false alarms an UPPER bound. Compare the arms with each
#   other, not with the minor paper.
#   Features (no learning, no training):
#     IMU peak = largest |a_z| in the window, where a_z = accelerometer along the phone's own gravity
#       direction (acc . g / |g|) minus its 1 s centred rolling mean (FUSION_DETREND_S).
#     Camera score = highest track score (script 12 tracks) among tracks whose event time falls in
#       the window; event time = track's last frame time + one lag (same lag for every camera arm).
#       0 when there is none.
#   Arms and thresholds (all chosen on tuning sessions only, never on the session being scored):
#     camera only: lag and camera threshold tc, chosen together (best F1; ties go to the lag nearest 0,
#       then the larger threshold). IMU only: threshold ti. OR and AND reuse tc and ti, nothing new.
#       weighted: IMU score = min(1, peak / ti), then one threshold tw. Ties on a threshold go to the
#       larger one. A window is positive when score >= threshold.
#   Split: leave-one-session-out over the 13 sessions with video (99's video is gone; the route check in script 10 found no shared
#     routes). Each session is scored with thresholds tuned on the other 13; predictions are then pooled.
#   Scores: precision / recall / F1 per window, pooled over all 13 sessions and pooled without session
#     101 (the tracker was tuned on two clips of session 101), plus per session; min / median / max
#     across the sessions that have pothole windows. Baselines: share of positive windows and the F1 of
#     calling every window positive.
#   No camera or IMU number from these sessions was seen before this design was agreed (15 Dec 2026).
#
# Inputs (laptop): results/phase3_12_tracks/tracks_12.csv + sessions_12.csv (script 12),
#   data/processed/roadsens4m_check/unpacked/ (the 0.01 s IMU rows, as in script 10),
#   results/phase3_10_fusion_check/summary.json (window counts to check against)
#
# How to run (laptop, from D:\irat-major, inside .venv):
#     python scripts/13_fusion_scores.py
#   Needs numpy, pandas. Takes under a minute.
#
# Expected output in results/phase3_13_fusion/: scores_13.csv, per_session_13.csv, spread_13.csv,
#   folds_13.csv, predictions_13.csv, summary_13.json. End of run: "RESULT: ALL CHECKS PASSED".
#   Look for: 13 sessions (99 left out: no video), 1,236 windows, 238 pothole windows (19.3%), the F1 of
#   the five arms against the "all positive" F1 of about 0.32, and the lag chosen in each fold.
# Paste back: the block from SUMMARY to the end.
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

_spec = importlib.util.spec_from_file_location("fc10", ROOT / "scripts" / "10_fusion_data_check.py")
fc10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fc10)

TRACKS_DIR = ROOT / "results" / "phase3_12_tracks"
CHECK10 = ROOT / "results" / "phase3_10_fusion_check" / "sessions.csv"
OUT = ROOT / "results" / "phase3_13_fusion"
ARMS = ["camera", "imu", "or", "and", "weighted"]
ARM_NAME = {"camera": "camera only", "imu": "IMU only", "or": "OR", "and": "AND", "weighted": "weighted"}
HELD_OUT_SENSITIVE = 101               # tracker settings were tuned on clips of this session
EXPECTED_WINDOWS, EXPECTED_POSITIVE = 1236, 238      # script 10, 15 Dec 2026, without session 99 (checks only)
TIE = 1e-12


# ---------------- pure functions (tested in tests/test_fusion_scores.py) ----------------
def lag_grid(spec):
    """(start, stop, step) -> lags from start to stop, both included, rounded to 1e-6."""
    start, stop, step = spec
    if step <= 0 or stop < start:
        raise ValueError("lag grid needs step > 0 and stop >= start")
    n = int(np.floor((stop - start) / step + 1e-9)) + 1
    return [round(start + k * step, 6) for k in range(n)]


def detrend(x, step_s, span_s):
    """x minus its centred rolling mean over span_s seconds (a whole number of samples, at least 1).
    NaN samples are skipped in the mean and stay NaN in the result."""
    x = np.asarray(x, dtype=float)
    if step_s <= 0 or span_s <= 0:
        raise ValueError("step and span must be positive")
    n = max(1, int(round(span_s / step_s)))
    mean = pd.Series(x).rolling(n, center=True, min_periods=1).mean().to_numpy()
    return x - mean


def window_peaks(times, values, starts, length):
    """Largest |value| in each window [start, start + length). NaN samples are skipped; a window with no
    usable sample gives NaN. Returns an array the length of starts."""
    times = np.asarray(times, dtype=float)
    a = np.abs(np.asarray(values, dtype=float))
    out = np.full(len(starts), np.nan)
    lo = np.searchsorted(times, starts, side="left")
    hi = np.searchsorted(times, np.asarray(starts) + length, side="left")
    for k, (i, j) in enumerate(zip(lo, hi)):
        seg = a[i:j]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            out[k] = seg.max()
    return out


def camera_window_scores(starts, length, events, lag):
    """Camera score per window. events: [(last_frame_time, track_score), ...]. A track counts in the window that
    holds (last frame time + lag), windows being [start, start + length). The highest score wins; 0 when none."""
    n = len(starts)
    sc = np.zeros(n)
    if n == 0:
        return sc
    s0 = float(starts[0])
    for t1, score in events:
        k = int(np.floor((t1 + lag - s0) / length))
        if 0 <= k < n:
            sc[k] = max(sc[k], float(score))
    return sc


def confusion(pred, label):
    pred, label = np.asarray(pred, bool), np.asarray(label, bool)
    return dict(tp=int((pred & label).sum()), fp=int((pred & ~label).sum()),
                fn=int((~pred & label).sum()), tn=int((~pred & ~label).sum()))


def prf(tp, fp, fn):
    """(precision, recall, F1). NaN where undefined: precision with no positive call, recall with no positive
    window. F1 = 2tp / (2tp + fp + fn) is 0 when there are errors but no hit, and NaN only when there is neither a
    positive call nor a positive window. No division by zero."""
    p = float("nan") if tp + fp == 0 else tp / (tp + fp)
    r = float("nan") if tp + fn == 0 else tp / (tp + fn)
    d = 2 * tp + fp + fn
    return p, r, (float("nan") if d == 0 else 2 * tp / d)


def best_threshold(scores, labels, floor=0.0):
    """Threshold t > floor (taken from the scores themselves) whose call 'score >= t' has the best F1 on the given
    windows; a tie goes to the larger t. Returns (t, F1), or (None, nan) when no score is above floor."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, bool)
    cand = np.unique(s[np.isfinite(s) & (s > floor)])
    if len(cand) == 0:
        return None, float("nan")
    best_t, best_f = None, -1.0
    npos = int(y.sum())
    for c in cand:                                    # ascending, so a later equal F1 means a larger threshold
        pred = s >= c
        tp = int((pred & y).sum())
        d = int(pred.sum()) + npos
        f = 0.0 if d == 0 else 2 * tp / d
        if f >= best_f - TIE:
            best_t, best_f = float(c), max(f, best_f)
    return best_t, best_f


def pick_lag_and_threshold(cam_by_lag, labels, lags):
    """cam_by_lag: {lag: camera scores over the tuning windows}. Best F1 over all (lag, threshold); a tie goes to the
    lag nearest 0 (then the smaller lag), then the larger threshold. Returns (lag, threshold, F1);
    threshold None when no camera score exists at any lag."""
    best = None
    for lag in lags:
        t, f = best_threshold(cam_by_lag[lag], labels, floor=0.0)
        if t is None:
            continue
        key = (round(f, 12), -abs(lag), -lag)
        if best is None or key > best[0]:
            best = (key, lag, t, f)
    if best is None:
        return min(lags, key=lambda x: (abs(x), x)), None, float("nan")
    return best[1], best[2], best[3]


def imu_score(peak, ti):
    """min(1, peak / ti). ti must be positive; NaN peaks give 0."""
    if ti is None or ti <= 0:
        raise ValueError("IMU threshold must be positive")
    p = np.nan_to_num(np.asarray(peak, dtype=float), nan=0.0)
    return np.minimum(1.0, p / ti)


def weighted_score(cam, imu, w_cam, w_imu):
    if w_cam < 0 or w_imu < 0 or w_cam + w_imu == 0:
        raise ValueError("weights must be non-negative and not both zero")
    return (w_cam * np.asarray(cam, float) + w_imu * np.asarray(imu, float)) / (w_cam + w_imu)


def calls(arm, cam, peak, tc, ti, tw, weights):
    """Boolean calls of one arm on windows with camera score cam and IMU peak. A missing threshold (None)
    means the arm calls nothing."""
    cam = np.asarray(cam, float)
    peak = np.nan_to_num(np.asarray(peak, dtype=float), nan=0.0)
    none = np.zeros(len(cam), bool)
    c = none if tc is None else cam >= tc
    i = none if ti is None else peak >= ti
    if arm == "camera":
        return c
    if arm == "imu":
        return i
    if arm == "or":
        return c | i
    if arm == "and":
        return c & i
    if arm == "weighted":
        if tw is None or ti is None:
            return none
        return weighted_score(cam, imu_score(peak, ti), weights["camera"], weights["imu"]) >= tw
    raise ValueError(f"unknown arm {arm!r}")


def tune_fold(train, lags, weights):
    """Thresholds from the tuning windows only. train: dict with 'label', 'peak' and 'cam' ({lag: scores}).
    Returns dict(lag, tc, ti, tw, f1_camera, f1_imu, f1_weighted)."""
    y = train["label"]
    lag, tc, f_c = pick_lag_and_threshold(train["cam"], y, lags)
    ti, f_i = best_threshold(np.nan_to_num(train["peak"], nan=0.0), y, floor=0.0)
    tw, f_w = None, float("nan")
    if ti is not None:
        w = weighted_score(train["cam"][lag], imu_score(train["peak"], ti), weights["camera"], weights["imu"])
        tw, f_w = best_threshold(w, y, floor=0.0)
    return dict(lag=lag, tc=tc, ti=ti, tw=tw, f1_camera=f_c, f1_imu=f_i, f1_weighted=f_w)


def spread(values):
    """(min, median, max) ignoring NaN; all NaN gives NaN, NaN, NaN."""
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    return float(v.min()), float(np.median(v)), float(v.max())


def leave_one_out(data, lags, weights):
    """data: {session: dict(label, peak, cam={lag: scores}, start=[...])}. For each held-out session tune on the
    others and call the held-out windows. Returns (folds, predictions); predictions is a list of per-window dicts."""
    folds, rows = [], []
    sessions = sorted(data)
    for held in sessions:
        tuning = [s for s in sessions if s != held]
        assert held not in tuning
        train = dict(label=np.concatenate([data[s]["label"] for s in tuning]),
                     peak=np.concatenate([data[s]["peak"] for s in tuning]),
                     cam={lag: np.concatenate([data[s]["cam"][lag] for s in tuning]) for lag in lags})
        p = tune_fold(train, lags, weights)
        folds.append(dict(held_out=held, tuning_sessions=len(tuning), tuning_has_held_out=held in tuning, **p))
        d = data[held]
        cam = d["cam"][p["lag"]]
        c = {arm: calls(arm, cam, d["peak"], p["tc"], p["ti"], p["tw"], weights) for arm in ARMS}
        wsc = (weighted_score(cam, imu_score(d["peak"], p["ti"]), weights["camera"], weights["imu"])
               if p["ti"] is not None else np.zeros(len(cam)))
        for k in range(len(cam)):
            rows.append(dict(session=held, start=float(d["start"][k]), label=bool(d["label"][k]),
                             imu_peak=float(np.nan_to_num(d["peak"][k], nan=0.0)), camera_score=float(cam[k]),
                             weighted_score=float(wsc[k]), **{f"call_{a}": bool(c[a][k]) for a in ARMS}))
    return folds, rows


def score_tables(rows, arms=ARMS):
    """From per-window predictions: pooled scores (all sessions; without HELD_OUT_SENSITIVE) and per-session scores."""
    df = pd.DataFrame(rows)
    pooled, per = [], []
    for scope, sub in (("all sessions", df), (f"without session {HELD_OUT_SENSITIVE}", df[df["session"] != HELD_OUT_SENSITIVE])):
        for arm in arms:
            cf = confusion(sub[f"call_{arm}"], sub["label"])
            p, r, f = prf(cf["tp"], cf["fp"], cf["fn"])
            pooled.append(dict(scope=scope, arm=arm, windows=len(sub), positives=int(sub["label"].sum()), **cf,
                               precision=p, recall=r, f1=f, calls=int(sub[f"call_{arm}"].sum())))
    for s, sub in df.groupby("session"):
        for arm in arms:
            cf = confusion(sub[f"call_{arm}"], sub["label"])
            p, r, f = prf(cf["tp"], cf["fp"], cf["fn"])
            per.append(dict(session=int(s), arm=arm, windows=len(sub), positives=int(sub["label"].sum()), **cf,
                            precision=p, recall=r, f1=f))
    return pd.DataFrame(pooled), pd.DataFrame(per)


def baselines(labels):
    """Share of positive windows and the F1 of calling every window positive (None for no windows)."""
    y = np.asarray(labels, bool)
    if len(y) == 0:
        return dict(positive_share=float("nan"), all_positive_f1=float("nan"))
    tp, fp = int(y.sum()), int((~y).sum())
    return dict(positive_share=tp / len(y), all_positive_f1=prf(tp, fp, 0)[2])


# ---------------- main ----------------
def load_session(s, w, detrend_s):
    f = fc10.session_file(s)
    d = pd.read_csv(f, low_memory=False).sort_values("seconds_elapsed")
    t = d["seconds_elapsed"].to_numpy(float)
    vert = fc10.vertical_acc(d[fc10.ACC].to_numpy(float), d[fc10.GRAV].to_numpy(float))
    step = float(np.median(np.diff(t)))
    flat = detrend(vert, step, detrend_s)
    starts = fc10.window_starts(t[0], t[-1], w)
    pot = fc10.rs06b.runs(t, d["annotation_text"].tolist(), "pothole")
    return dict(t=t, start=starts, label=fc10.windows_hit(starts, w, pot), peak=window_peaks(t, flat, starts, w),
                events=len(pot), nan_rows=int(np.isnan(vert).sum()))


def f3(x):
    return "   n/a" if not np.isfinite(x) else f"{x:6.3f}"


def main():
    problems = []

    def check(ok, text):
        print(("OK       " if ok else "PROBLEM  ") + text)
        if not ok:
            problems.append(text)
        return ok

    tr_path, ss_path = TRACKS_DIR / "tracks_12.csv", TRACKS_DIR / "sessions_12.csv"
    if not tr_path.exists() or not ss_path.exists():
        print("STOP: run scripts/12_fusion_tracks.py first (results/phase3_12_tracks/ not found).")
        sys.exit(1)
    OUT.mkdir(parents=True, exist_ok=True)
    w = config.FUSION_WINDOW_S
    lags = lag_grid(config.FUSION_LAG_GRID_S)
    weights = dict(config.SENSOR_WEIGHT)
    sessions = [x for x in config.FUSION_SESSIONS if x not in config.FUSION_NO_VIDEO]
    print(f"sessions used: {len(sessions)} (left out, no video: {list(config.FUSION_NO_VIDEO)})")
    tracks = pd.read_csv(tr_path)
    s12 = pd.read_csv(ss_path)
    check(sorted(s12["session"]) == sorted(sessions), f"script 12 holds all {len(sessions)} sessions")

    data = {}
    for s in sessions:
        d = load_session(s, w, config.FUSION_DETREND_S)
        ev = list(zip(tracks.loc[tracks["session"] == s, "t1"], tracks.loc[tracks["session"] == s, "max_score"]))
        d["cam"] = {lag: camera_window_scores(d["start"], w, ev, lag) for lag in lags}
        d["n_tracks"] = len(ev)
        data[s] = d
        check(len(d["start"]) > 0 and np.isfinite(d["peak"]).all(),
              f"session {s}: {len(d['start'])} windows, {int(d['label'].sum())} pothole windows, IMU peak known in every window, {d['n_tracks']} tracks")
    n_win = sum(len(d["start"]) for d in data.values())
    n_pos = sum(int(d["label"].sum()) for d in data.values())
    check(n_win == EXPECTED_WINDOWS and n_pos == EXPECTED_POSITIVE,
          f"{n_win} windows, {n_pos} pothole windows (script 10: {EXPECTED_WINDOWS}, {EXPECTED_POSITIVE})")
    if CHECK10.exists():
        s10 = pd.read_csv(CHECK10).set_index("session").loc[sessions]
        check(int(s10["windows"].sum()) == n_win and int(s10["pothole_windows"].sum()) == n_pos,
              "window counts equal script 10's sessions.csv for the sessions used")
    check(all(np.isfinite(d["cam"][lag]).all() and (d["cam"][lag] >= 0).all() and (d["cam"][lag] <= 1).all()
              for d in data.values() for lag in lags), "camera scores between 0 and 1 in every window and lag")
    shown = [d["cam"][0.0].max() for d in data.values() if len(d["cam"][0.0])]
    check(all(m == 0 or m >= config.YOLO_CONF for m in shown), "every non-zero camera score is at least the detector threshold 0.30")

    folds, rows = leave_one_out(data, lags, weights)
    fold_df = pd.DataFrame(folds)
    check(not fold_df["tuning_has_held_out"].any() and (fold_df["tuning_sessions"] == len(sessions) - 1).all(),
          f"no held-out session was used to tune its own thresholds ({len(sessions) - 1} tuning sessions per fold)")
    check(fold_df["lag"].isin(lags).all(), "every chosen lag lies on the lag grid")
    check(fold_df["tc"].dropna().ge(config.YOLO_CONF).all(), "every camera threshold is at least 0.30")
    check(fold_df["ti"].notna().all() and (fold_df["ti"] > 0).all(), "every IMU threshold exists and is positive")

    pred = pd.DataFrame(rows)
    check(len(pred) == n_win and pred.groupby("session").size().to_dict() == {s: len(data[s]["start"]) for s in sessions},
          f"every window is called exactly once ({len(pred)} predictions)")
    check(bool((pred["call_and"] <= pred["call_camera"]).all() and (pred["call_and"] <= pred["call_imu"]).all()
               and (pred["call_or"] >= pred["call_camera"]).all() and (pred["call_or"] >= pred["call_imu"]).all()),
          "AND is inside both single arms, OR contains both")
    pooled, per = score_tables(rows)
    check(all(pooled[pooled["scope"] == "all sessions"].assign(n=lambda x: x.tp + x.fp + x.fn + x.tn)["n"] == n_win),
          "tp + fp + fn + tn equals the number of windows for every arm")
    sums = per.groupby("arm")[["tp", "fp", "fn", "tn"]].sum()
    allp = pooled[pooled["scope"] == "all sessions"].set_index("arm")[["tp", "fp", "fn", "tn"]]
    check(bool((sums.loc[allp.index].to_numpy() == allp.to_numpy()).all()), "per-session counts add up to the pooled counts")

    spread_rows = []
    with_pos = per[per["positives"] > 0]
    for arm in ARMS:
        sub = with_pos[with_pos["arm"] == arm]
        row = dict(arm=arm, sessions_with_pothole_windows=int(len(sub)))
        for m in ("precision", "recall", "f1"):
            lo, med, hi = spread(sub[m])
            row.update({f"{m}_min": lo, f"{m}_median": med, f"{m}_max": hi})
        spread_rows.append(row)
    spread_df = pd.DataFrame(spread_rows)
    base = baselines(pred["label"])
    pos_peak, neg_peak = pred.loc[pred["label"], "imu_peak"], pred.loc[~pred["label"], "imu_peak"]

    pooled.to_csv(OUT / "scores_13.csv", index=False)
    per.to_csv(OUT / "per_session_13.csv", index=False)
    spread_df.to_csv(OUT / "spread_13.csv", index=False)
    fold_df.to_csv(OUT / "folds_13.csv", index=False)
    pred.to_csv(OUT / "predictions_13.csv", index=False)
    summary = dict(script="13", window_s=w, detrend_s=config.FUSION_DETREND_S, lags=lags, weights=weights,
                   windows=n_win, positive_windows=n_pos, baselines=base,
                   pooled=pooled.to_dict("records"), spread=spread_df.to_dict("records"), folds=folds,
                   mean_imu_peak=dict(pothole_windows=float(pos_peak.mean()), other_windows=float(neg_peak.mean())),
                   problems=problems,
                   labels="Measured on hand-marked stretches (precision lower bound, false alarms upper bound); "
                          "window length, lag grid, detrend span, weights from config (Assumed / agreed 15 Dec 2026)")
    (OUT / "summary_13.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\n\nSUMMARY (13)  [RoadSens-4M; leave-one-session-out; labels are rough hand stretches]")
    print(f"{n_win} windows of {w:g} s, {n_pos} with a pothole stretch ({base['positive_share']:.1%}); "
          f"calling every window positive gives F1 {base['all_positive_f1']:.3f}")
    print(f"mean IMU peak: {pos_peak.mean():.2f} m/s2 in pothole windows, {neg_peak.mean():.2f} in the others")
    for scope in ("all sessions", f"without session {HELD_OUT_SENSITIVE}"):
        print(f"\nPooled windows, {scope}")
        print(f"{'arm':<12} {'calls':>6} {'TP':>5} {'FP':>5} {'FN':>5} {'precision':>9} {'recall':>7} {'F1':>7}")
        for _, r in pooled[pooled["scope"] == scope].iterrows():
            print(f"{ARM_NAME[r['arm']]:<12} {r['calls']:>6} {r['tp']:>5} {r['fp']:>5} {r['fn']:>5} "
                  f"{f3(r['precision']):>9} {f3(r['recall']):>7} {f3(r['f1']):>7}")
    print(f"\nAcross the {int(spread_df['sessions_with_pothole_windows'].iloc[0])} sessions that have pothole windows (min / median / max)")
    print(f"{'arm':<12} {'precision':>20} {'recall':>20} {'F1':>20}")
    for _, r in spread_df.iterrows():
        cell = lambda m: f"{f3(r[m + '_min'])} {f3(r[m + '_median'])} {f3(r[m + '_max'])}"  # noqa: E731
        print(f"{ARM_NAME[r['arm']]:<12} {cell('precision'):>20} {cell('recall'):>20} {cell('f1'):>20}")
    print("\nSettings chosen in each fold (tuned on the other sessions)")
    print(f"{'held out':>8} {'lag s':>6} {'camera thr':>10} {'IMU thr m/s2':>12} {'weighted thr':>12}")
    for fo in folds:
        print(f"{fo['held_out']:>8} {fo['lag']:>6.2f} {f3(fo['tc'] if fo['tc'] is not None else float('nan')):>10} "
              f"{f3(fo['ti'] if fo['ti'] is not None else float('nan')):>12} {f3(fo['tw'] if fo['tw'] is not None else float('nan')):>12}")
    print("\nPROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print(f"Files saved in {OUT}")
    print("RESULT: ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

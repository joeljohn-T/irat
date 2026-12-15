"""Phase 3 fusion: script 13 (windows, IMU feature, camera score, five arms, leave-one-session-out)."""
import csv
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fs13", ROOT / "scripts" / "13_fusion_scores.py")
f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)

W = {"camera": 1.0, "imu": 0.6}


def nan_eq(a, b):
    return (math.isnan(a) and math.isnan(b)) or a == pytest.approx(b)


# ---------------- config ----------------
def test_config_values_the_script_relies_on():
    from irat import config
    assert config.FUSION_NO_VIDEO == (99,) and set(config.FUSION_NO_VIDEO) <= set(config.FUSION_SESSIONS)
    assert config.FUSION_WINDOW_S == 2.0 and config.FUSION_DETREND_S == 1.0
    assert config.SENSOR_WEIGHT == {"camera": 1.0, "imu": 0.6}
    lags = f.lag_grid(config.FUSION_LAG_GRID_S)
    assert lags[0] == -1.0 and lags[-1] == 2.0 and len(lags) == 13 and 0.0 in lags


def test_lag_grid_includes_both_ends_and_rejects_bad_specs():
    assert f.lag_grid((0.0, 1.0, 0.25)) == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert f.lag_grid((1.0, 1.0, 0.5)) == [1.0]
    with pytest.raises(ValueError):
        f.lag_grid((0.0, 1.0, 0.0))
    with pytest.raises(ValueError):
        f.lag_grid((1.0, 0.0, 0.25))


# ---------------- IMU feature ----------------
def test_detrend_removes_a_constant_and_keeps_a_spike():
    x = np.full(300, 1.5)
    assert np.allclose(f.detrend(x, 0.01, 1.0), 0.0)
    x[150] += 5.0
    y = f.detrend(x, 0.01, 1.0)
    assert y[150] == pytest.approx(5.0 * (1 - 1 / 100), abs=1e-9)           # spike minus its 1/100 share of the mean
    assert abs(y[0]) < 1e-9 and abs(y[299]) < 1e-9


def test_detrend_skips_nan_and_keeps_it_nan():
    x = np.ones(50)
    x[10] = np.nan
    y = f.detrend(x, 0.01, 1.0)
    assert np.isnan(y[10]) and np.isfinite(np.delete(y, 10)).all()


def test_detrend_span_shorter_than_a_sample_is_one_sample():
    x = np.array([1.0, 3.0, 2.0])
    assert np.allclose(f.detrend(x, 0.01, 0.001), 0.0)
    with pytest.raises(ValueError):
        f.detrend(x, 0.0, 1.0)
    with pytest.raises(ValueError):
        f.detrend(x, 0.01, 0.0)


def test_window_peaks_use_absolute_value_and_half_open_windows():
    t = np.arange(0, 6, 0.5)                                # 0, 0.5, ..., 5.5
    v = np.zeros(len(t))
    v[3] = -4.0                                             # t = 1.5 -> window 0 [0, 2)
    v[4] = 2.0                                              # t = 2.0 -> window 1 [2, 4)
    out = f.window_peaks(t, v, np.array([0.0, 2.0, 4.0]), 2.0)
    assert out.tolist() == [4.0, 2.0, 0.0]


def test_window_peaks_nan_samples_skipped_and_empty_window_is_nan():
    t = np.arange(0, 4, 0.5)
    v = np.array([np.nan, np.nan, np.nan, np.nan, 1.0, 1.0, 1.0, 1.0])
    out = f.window_peaks(t, v, np.array([0.0, 2.0, 10.0]), 2.0)
    assert np.isnan(out[0]) and out[1] == 1.0 and np.isnan(out[2])


# ---------------- camera score ----------------
def test_camera_score_boundaries_and_lag():
    starts = np.array([0.0, 2.0, 4.0])
    ev = [(2.0, 0.5)]                                       # last frame exactly at the start of window 1
    assert f.camera_window_scores(starts, 2.0, ev, 0.0).tolist() == [0.0, 0.5, 0.0]
    assert f.camera_window_scores(starts, 2.0, ev, -0.25).tolist() == [0.5, 0.0, 0.0]
    assert f.camera_window_scores(starts, 2.0, ev, 2.0).tolist() == [0.0, 0.0, 0.5]


def test_camera_score_takes_the_highest_and_ignores_events_outside():
    starts = np.array([0.0, 2.0])
    ev = [(0.5, 0.4), (1.0, 0.9), (1.5, 0.6), (-0.1, 0.99), (4.0, 0.99), (7.0, 0.8)]
    assert f.camera_window_scores(starts, 2.0, ev, 0.0).tolist() == [0.9, 0.0]
    assert f.camera_window_scores(np.array([]), 2.0, ev, 0.0).tolist() == []


# ---------------- scoring ----------------
def test_confusion_and_prf_values():
    cf = f.confusion([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert cf == dict(tp=2, fp=1, fn=1, tn=1)
    p, r, F = f.prf(2, 1, 1)
    assert (p, r, F) == pytest.approx((2 / 3, 2 / 3, 2 / 3))


def test_prf_never_divides_by_zero():
    p, r, F = f.prf(0, 0, 0)
    assert math.isnan(p) and math.isnan(r) and math.isnan(F)
    p, r, F = f.prf(0, 3, 0)                                # false alarms, no pothole window
    assert p == 0.0 and math.isnan(r) and F == 0.0
    p, r, F = f.prf(0, 0, 4)                                # misses only
    assert math.isnan(p) and r == 0.0 and F == 0.0


def test_baselines():
    b = f.baselines([1, 0, 0, 0])
    assert b["positive_share"] == 0.25 and b["all_positive_f1"] == pytest.approx(2 * 1 / (2 + 3 + 0))
    b = f.baselines([1, 1, 0, 0, 0, 0])
    assert b["all_positive_f1"] == pytest.approx(0.5)
    assert math.isnan(f.baselines([])["positive_share"])
    assert f.baselines([0, 0])["all_positive_f1"] == 0.0


def test_spread_ignores_nan():
    assert f.spread([0.2, float("nan"), 0.6, 0.4]) == pytest.approx((0.2, 0.4, 0.6))
    assert all(math.isnan(x) for x in f.spread([float("nan")]))
    assert all(math.isnan(x) for x in f.spread([]))


# ---------------- thresholds ----------------
def test_best_threshold_finds_the_clean_split():
    s = [0.1, 0.2, 0.8, 0.9]
    y = [0, 0, 1, 1]
    t, F = f.best_threshold(s, y)
    assert t == 0.8 and F == 1.0


def test_best_threshold_best_f1_wins():
    # t=0.3: calls 4, tp 3 -> 6/7; t=0.6: calls 3, tp 3 -> 1.0; t=0.9: calls 2, tp 2 -> 4/5
    t, F = f.best_threshold([0.3, 0.6, 0.9, 0.9], [0, 1, 1, 1])
    assert t == 0.6 and F == 1.0


def test_best_threshold_exact_tie_goes_to_the_larger_threshold():
    # t=0.4: calls 4 (0.4,0.4,0.4,0.7), tp 2 -> 4/(4+2) = 2/3; t=0.7: calls 1, tp 1 -> 2/(1+2) = 2/3
    t, F = f.best_threshold([0.4, 0.4, 0.4, 0.7], [1, 0, 0, 1])
    assert t == 0.7 and F == pytest.approx(2 / 3)


def test_best_threshold_lowest_when_it_is_clearly_best():
    # t=0.2: calls 4, tp 2 -> 2/3; t=0.5: calls 2, tp 1 -> 1/2
    t, F = f.best_threshold([0.2, 0.5, 0.5, 0.2], [1, 1, 0, 0])
    assert t == 0.2 and F == pytest.approx(2 / 3)


def test_best_threshold_floor_and_no_candidates():
    t, F = f.best_threshold([0.0, 0.0], [1, 0])
    assert t is None and math.isnan(F)
    t, _ = f.best_threshold([0.1, 0.5, 0.9], [1, 1, 1], floor=0.4)
    assert t == 0.5
    t, F = f.best_threshold([], [])
    assert t is None and math.isnan(F)
    t, F = f.best_threshold([0.5, np.nan, 0.7], [1, 0, 1])
    assert t == 0.5 and F == 1.0                                 # a NaN score is never a candidate


def test_best_threshold_without_positives_gives_zero_f1():
    t, F = f.best_threshold([0.2, 0.4], [0, 0])
    assert t == 0.4 and F == 0.0                                  # all F1 zero -> larger threshold


def test_pick_lag_prefers_best_f1_then_lag_nearest_zero():
    y = np.array([0, 1, 0, 1])
    good = np.array([0.0, 0.6, 0.0, 0.7])
    bad = np.array([0.6, 0.0, 0.7, 0.0])
    lag, t, F = f.pick_lag_and_threshold({-0.5: bad, 0.0: bad, 0.5: good, 1.0: good}, y, [-0.5, 0.0, 0.5, 1.0])
    assert lag == 0.5 and t == 0.6 and F == 1.0                  # tie between 0.5 and 1.0 -> nearest 0
    lag, t, F = f.pick_lag_and_threshold({-0.5: good, 0.5: good}, y, [-0.5, 0.5])
    assert lag == -0.5                                           # same distance -> smaller lag


def test_pick_lag_with_no_camera_scores():
    y = np.array([0, 1])
    z = np.zeros(2)
    lag, t, F = f.pick_lag_and_threshold({-1.0: z, 0.0: z, 1.0: z}, y, [-1.0, 0.0, 1.0])
    assert lag == 0.0 and t is None and math.isnan(F)


# ---------------- arms ----------------
def test_imu_score_caps_at_one_and_rejects_bad_threshold():
    assert f.imu_score(np.array([1.0, 2.0, 8.0, np.nan]), 2.0).tolist() == [0.5, 1.0, 1.0, 0.0]
    for bad in (0, -1.0, None):
        with pytest.raises(ValueError):
            f.imu_score(np.array([1.0]), bad)


def test_weighted_score_formula_and_weight_checks():
    assert f.weighted_score([1.0, 0.0, 0.5], [0.0, 1.0, 1.0], 1.0, 0.6).tolist() == pytest.approx(
        [1 / 1.6, 0.6 / 1.6, 1.1 / 1.6])
    with pytest.raises(ValueError):
        f.weighted_score([1.0], [1.0], 0.0, 0.0)
    with pytest.raises(ValueError):
        f.weighted_score([1.0], [1.0], -1.0, 1.0)


def test_five_arms_on_four_windows():
    cam = np.array([0.8, 0.8, 0.0, 0.0])
    peak = np.array([5.0, 0.5, 5.0, 0.5])
    args = dict(cam=cam, peak=peak, tc=0.5, ti=2.0, tw=0.5, weights=W)
    assert f.calls("camera", **args).tolist() == [1, 1, 0, 0]
    assert f.calls("imu", **args).tolist() == [1, 0, 1, 0]
    assert f.calls("or", **args).tolist() == [1, 1, 1, 0]
    assert f.calls("and", **args).tolist() == [1, 0, 0, 0]
    # weighted: imu score = min(1, peak/2) = [1, .25, 1, .25]; score = (cam + .6 imu)/1.6
    # = [1.0, (0.8+.15)/1.6=.594, .6/1.6=.375, .15/1.6=.094]
    assert f.calls("weighted", **args).tolist() == [1, 1, 0, 0]
    with pytest.raises(ValueError):
        f.calls("nope", **args)


def test_arms_with_a_missing_threshold_call_nothing():
    cam, peak = np.array([0.9, 0.9]), np.array([9.0, 9.0])
    for arm in f.ARMS:
        out = f.calls(arm, cam, peak, None, None, None, W)
        assert not out.any(), arm
    assert f.calls("camera", cam, peak, 0.5, None, None, W).all()
    assert f.calls("imu", cam, peak, None, 1.0, None, W).all()
    assert not f.calls("and", cam, peak, 0.5, None, None, W).any()
    assert f.calls("or", cam, peak, None, 1.0, None, W).all()


def test_nan_imu_peak_is_never_a_call():
    out = f.calls("imu", np.zeros(2), np.array([np.nan, 5.0]), None, 1.0, None, W)
    assert out.tolist() == [False, True]


# ---------------- tuning and leave-one-session-out ----------------
def make_data(n_sessions=4, n=12, seed=0):
    rng = np.random.default_rng(seed)
    lags = [0.0, 1.0]
    data = {}
    for k in range(n_sessions):
        label = np.zeros(n, bool)
        label[[2, 3, 7]] = True
        peak = np.where(label, 5.0, 1.0) + np.where(label, 0.0, rng.uniform(0, 0.5, n))
        cam0 = np.where(label, 0.7, 0.0)
        cam1 = np.roll(cam0, 1)
        data[100 + k] = dict(label=label, peak=peak, start=np.arange(n) * 2.0, cam={0.0: cam0, 1.0: cam1})
    return data, lags


def test_tune_fold_on_clean_data_finds_clean_thresholds():
    data, lags = make_data()
    train = dict(label=np.concatenate([d["label"] for d in data.values()]),
                 peak=np.concatenate([d["peak"] for d in data.values()]),
                 cam={lag: np.concatenate([d["cam"][lag] for d in data.values()]) for lag in lags})
    p = f.tune_fold(train, lags, W)
    assert p["lag"] == 0.0 and p["tc"] == pytest.approx(0.7) and p["f1_camera"] == 1.0
    assert 1.5 < p["ti"] <= 5.2 and p["f1_imu"] == 1.0
    assert p["tw"] is not None and p["f1_weighted"] == 1.0


def test_leave_one_out_scores_every_window_once_and_never_tunes_on_the_held_out_session():
    data, lags = make_data()
    folds, rows = f.leave_one_out(data, lags, W)
    assert [x["held_out"] for x in folds] == sorted(data)
    assert not any(x["tuning_has_held_out"] for x in folds)
    assert all(x["tuning_sessions"] == 3 for x in folds)
    assert len(rows) == sum(len(d["label"]) for d in data.values())
    assert {r["session"] for r in rows} == set(data)
    assert all(r["call_camera"] == r["label"] and r["call_imu"] == r["label"] for r in rows)


def test_held_out_labels_do_not_change_that_folds_thresholds():
    data, lags = make_data()
    folds_a, _ = f.leave_one_out(data, lags, W)
    changed = {s: dict(d) for s, d in data.items()}
    changed[100]["label"] = ~data[100]["label"]                                  # scramble only session 100
    changed[100]["peak"] = data[100]["peak"][::-1].copy()
    folds_b, _ = f.leave_one_out(changed, lags, W)
    assert folds_a[0] == folds_b[0]                                              # fold 100 unchanged
    assert folds_a[1] != folds_b[1]                                              # others do see session 100


def test_score_tables_pooled_per_session_and_without_101():
    rows = []
    for s, (lab, cam, imu) in {100: ([1, 0], [1, 0], [1, 1]), 101: ([1, 1], [0, 0], [1, 0])}.items():
        for k in range(2):
            rows.append(dict(session=s, start=2.0 * k, label=bool(lab[k]), imu_peak=0.0, camera_score=0.0, weighted_score=0.0,
                             call_camera=bool(cam[k]), call_imu=bool(imu[k]), call_or=bool(cam[k] or imu[k]),
                             call_and=bool(cam[k] and imu[k]), call_weighted=False))
    pooled, per = f.score_tables(rows)
    p = pooled[(pooled["scope"] == "all sessions") & (pooled["arm"] == "camera")].iloc[0]
    assert (p["tp"], p["fp"], p["fn"], p["tn"]) == (1, 0, 2, 1) and p["recall"] == pytest.approx(1 / 3)
    q = pooled[(pooled["scope"] == "without session 101") & (pooled["arm"] == "camera")].iloc[0]
    assert (q["tp"], q["fp"], q["fn"], q["tn"], q["windows"]) == (1, 0, 0, 1, 2) and q["f1"] == 1.0
    w = pooled[(pooled["scope"] == "all sessions") & (pooled["arm"] == "weighted")].iloc[0]
    assert w["calls"] == 0 and math.isnan(w["precision"]) and w["f1"] == 0.0
    s101 = per[(per["session"] == 101) & (per["arm"] == "imu")].iloc[0]
    assert (s101["tp"], s101["fn"]) == (1, 1) and s101["precision"] == 1.0
    assert len(per) == 2 * 5


def test_per_session_without_positives_has_no_recall():
    rows = [dict(session=88, start=0.0, label=False, call_camera=True, call_imu=False, call_or=True, call_and=False,
                 call_weighted=False)]
    _, per = f.score_tables(rows)
    r = per[(per["session"] == 88) & (per["arm"] == "camera")].iloc[0]
    assert math.isnan(r["recall"]) and r["f1"] == 0.0 and r["fp"] == 1
    r = per[(per["session"] == 88) & (per["arm"] == "imu")].iloc[0]
    assert math.isnan(r["f1"])                                                    # no call and no positive: undefined


# ---------------- whole run on the real IMU rows with made-up tracks ----------------
def test_whole_run_with_made_up_tracks(tmp_path, monkeypatch, capsys):
    from irat import config
    if not f.fc10.session_file(88).exists():
        pytest.skip("IMU files are not on this machine")
    tdir = tmp_path / "tracks"
    tdir.mkdir()
    rows = [dict(session=s, track=1, t0=10.0, t1=10.5, frames=10, max_score=0.6, mean_score=0.5, place="left",
                 last_x1=0, last_y1=0, last_x2=1, last_y2=1, band_w=2160) for s in config.FUSION_SESSIONS if s not in config.FUSION_NO_VIDEO]
    with open(tdir / "tracks_12.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with open(tdir / "sessions_12.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["session"])
        wr.writeheader()
        wr.writerows([dict(session=s) for s in config.FUSION_SESSIONS if s not in config.FUSION_NO_VIDEO])
    monkeypatch.setattr(f, "TRACKS_DIR", tdir)
    monkeypatch.setattr(f, "OUT", tmp_path / "out")
    f.main()
    text = capsys.readouterr().out
    assert "RESULT: ALL CHECKS PASSED" in text
    sm = json.loads((tmp_path / "out" / "summary_13.json").read_text())
    assert sm["windows"] == 1236 and sm["positive_windows"] == 238
    assert sm["baselines"]["all_positive_f1"] == pytest.approx(476 / 1474, abs=0.001)
    assert 99 not in {fo["held_out"] for fo in sm["folds"]} and len(sm["folds"]) == 13


def test_run_stops_when_script_12_output_is_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(f, "TRACKS_DIR", tmp_path / "nothing")
    with pytest.raises(SystemExit):
        f.main()
    assert "run scripts/12" in capsys.readouterr().out

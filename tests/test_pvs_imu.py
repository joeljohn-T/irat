"""Tests for scripts/kaggle/15_pvs_imu_test.py (made-up signals only; no PVS data)."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("im15", ROOT / "scripts" / "kaggle" / "15_pvs_imu_test.py")
im = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(im)


# ---------- small pieces ----------
def test_detrend_removes_a_constant_and_keeps_a_spike():
    x = np.full(1000, 9.8)
    x[500] += 5.0
    d = im.detrend(x, 0.01, 1.0)
    assert abs(d[100]) < 1e-9
    assert d[500] == pytest.approx(5.0 - 5.0 / 100, abs=1e-9)        # spike minus 1/100 of itself (100-sample mean)


def test_detrend_nan_stays_nan_and_does_not_poison_neighbours():
    x = np.full(300, 2.0)
    x[150] = np.nan
    d = im.detrend(x, 0.01, 1.0)
    assert np.isnan(d[150]) and np.isfinite(np.delete(d, 150)).all()


def test_detrend_rejects_bad_settings():
    with pytest.raises(ValueError):
        im.detrend([1, 2, 3], 0.0, 1.0)
    with pytest.raises(ValueError):
        im.detrend([1, 2, 3], 0.01, 0.0)


def test_vertical_axis_picks_gravity_and_flags_unclear():
    col, ok = im.vertical_axis({"acc_x": 0.3, "acc_y": -0.5, "acc_z": -9.7})
    assert col == "acc_z" and ok
    assert im.vertical_axis({"a": 5.0, "b": 4.0, "c": 1.0})[1] is False
    assert im.vertical_axis({"a": 0.0, "b": 0.0, "c": 0.0})[1] is False      # no division by zero


def test_runs_counts_unbroken_stretches():
    assert im.runs([0, 1, 1, 0, 1, 0, 0, 1, 1, 1]) == 3
    assert im.runs([0, 0, 0]) == 0 and im.runs([1, 1]) == 1 and im.runs([]) == 0


def test_confusion_prf_no_division_by_zero():
    cf = im.confusion([1, 1, 0, 0], [1, 0, 1, 0])
    assert cf == dict(tp=1, fp=1, fn=1, tn=1)
    p, r, f = im.prf(0, 0, 0)
    assert math.isnan(p) and math.isnan(r) and math.isnan(f)
    assert im.prf(0, 3, 2)[2] == 0.0
    assert im.prf(2, 0, 0) == (1.0, 1.0, 1.0)


def test_best_threshold_known_case_and_tie_goes_to_larger():
    s = np.array([0.1, 0.2, 0.3, 0.9, 1.0, 1.1])
    y = np.array([0, 0, 0, 1, 1, 1], bool)
    assert im.best_threshold(s, y) == (0.9, 1.0)
    # two thresholds (0.9 and 1.0) give the same F1 when the last window is the only positive one -> larger wins
    t, f = im.best_threshold(np.array([0.5, 1.0, 1.0]), np.array([0, 1, 1], bool))
    assert t == 1.0 and f == 1.0
    assert im.best_threshold([0.5, 0.7, 0.9], [0, 0, 0])[0] is None            # nothing to tune on without a positive window
    assert im.best_threshold(np.zeros(5), np.ones(5, bool))[0] is None
    assert im.best_threshold([np.nan, 0.0], [1, 0])[0] is None


def test_auroc_values():
    assert im.auroc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert im.auroc([4, 3, 2, 1], [0, 0, 1, 1]) == 0.0
    assert im.auroc([1, 1, 1, 1], [0, 0, 1, 1]) == 0.5               # ties count half
    assert math.isnan(im.auroc([1, 2], [1, 1])) and math.isnan(im.auroc([1, 2], [0, 0]))
    # hand count: positives {3, 5}, negatives {1, 4}: pairs (3>1) (3<4) (5>1) (5>4) = 3 of 4
    assert im.auroc([3, 5, 1, 4], [1, 1, 0, 0]) == pytest.approx(0.75)


def test_decide():
    assert im.decide([0.9, 0.8, 0.71]).startswith("FEATURE WORKS")
    assert im.decide([0.9, 0.69, 0.9]).startswith("SUSPECT")
    assert im.decide([0.9, float("nan"), 0.9]).startswith("UNDEFINED")
    assert im.decide([]).startswith("UNDEFINED")
    assert im.decide([0.70, 0.70, 0.70]).startswith("FEATURE WORKS")         # exactly at the limit counts


# ---------- windows ----------
def _drive(seconds=20.0, hz=100):
    n = int(seconds * hz)
    t = 1.0e9 + np.arange(n) / hz
    z = np.zeros(n, bool)
    return t, n, z


def test_window_cut_peak_and_labels_known_case():
    t, n, z = _drive(20.0)
    vert = np.full(n, 9.8)
    vert[int(5.5 * 100)] += 4.0                         # spike inside window 2 (4 to 6 s)
    bump = z.copy(); bump[int(5.4 * 100):int(5.6 * 100)] = True
    bad = z.copy(); bad[int(10 * 100):int(13 * 100)] = True          # 10 to 13 s: window 5 full, window 6 half
    reg = z.copy(); reg[int(14 * 100):int(15 * 100)] = True
    surf = {"asphalt": ~bad, "cobblestone": z.copy(), "dirt": bad.copy()}
    w, dropped = im.build_windows(t, vert, bump, bad, reg, surf, np.full(n, 10.0))
    assert dropped == 0 and len(w) == 10 and (w["n_rows"] == 200).all()
    assert w["start"].iloc[1] == pytest.approx(t[0] + 2.0)
    assert w.loc[2, "peak"] == pytest.approx(4.0 - 4.0 / 100, abs=1e-6) and w.loc[2, "bump"]
    assert w["bump"].sum() == 1
    assert w.loc[5, "frac_bad"] == pytest.approx(1.0) and w.loc[6, "frac_bad"] == pytest.approx(0.5)
    assert w.loc[5, "surface"] == "dirt" and w.loc[0, "surface"] == "asphalt"
    assert w.loc[7, "frac_reg"] == pytest.approx(0.5)
    assert np.allclose(w["frac_bad"] + w["frac_reg"] + w["frac_good"], 1.0)
    assert w["speed"].iloc[0] == pytest.approx(10.0)


def test_incomplete_last_window_is_not_used():
    t, n, z = _drive(19.0)
    w, _ = im.build_windows(t, np.full(n, 9.8), z, z, z, {"asphalt": ~z, "cobblestone": z, "dirt": z}, np.zeros(n))
    assert len(w) == 9 and w["start"].max() + 2.0 <= t[-1] + 0.011


def test_window_with_a_gap_is_dropped_and_counted():
    t, n, z = _drive(20.0)
    keep = ~((t - t[0] >= 6.3) & (t - t[0] < 7.5))                     # 1.2 s of rows missing: windows 3 (6 to 8) loses 60%
    surf = {"asphalt": ~z, "cobblestone": z, "dirt": z}
    w, dropped = im.build_windows(t[keep], np.full(keep.sum(), 9.8), z[keep], z[keep], z[keep],
                                  {k: v[keep] for k, v in surf.items()}, np.zeros(keep.sum()))
    assert dropped >= 1 and 6.0 + t[0] not in set(np.round(w["start"], 6))


def test_all_nan_window_is_dropped_not_zero():
    t, n, z = _drive(10.0)
    vert = np.full(n, 9.8)
    vert[200:400] = np.nan                                              # whole of window 1 (2 to 4 s)
    w, dropped = im.build_windows(t, vert, z, z, z, {"asphalt": ~z, "cobblestone": z, "dirt": z}, np.zeros(n))
    assert dropped == 1 and w["peak"].notna().all()


def test_nan_speed_is_skipped():
    t, n, z = _drive(6.0)
    sp = np.full(n, 8.0)
    sp[:100] = np.nan
    w, _ = im.build_windows(t, np.full(n, 9.8), z, z, z, {"asphalt": ~z, "cobblestone": z, "dirt": z}, sp)
    assert w["speed"].iloc[0] == pytest.approx(8.0)
    sp[:] = np.nan
    w, _ = im.build_windows(t, np.full(n, 9.8), z, z, z, {"asphalt": ~z, "cobblestone": z, "dirt": z}, sp)
    assert w["speed"].isna().all()


# ---------- tasks and folds ----------
def _table():
    return pd.DataFrame(dict(
        drive=[1, 1, 1, 1], route=["A"] * 4, peak=[0.1, 0.2, 0.3, 0.4], bump=[True, False, False, False],
        frac_bad=[0.0, 0.5, 0.49, 0.0], frac_reg=[0.0, 0.0, 0.51, 0.6], frac_good=[1.0, 0.5, 0.0, 0.4]))


def test_task_labels():
    t = _table()
    assert list(im.task_labels(t, "bump")[1]) == [True, False, False, False]
    assert list(im.task_labels(t, "bad")[1]) == [False, True, False, False]            # exactly half counts as bad
    used, y = im.task_labels(t, "bad_side")
    assert list(used.index) == [0, 1] and list(y) == [False, True]                      # regular-heavy windows 2 and 3 dropped
    with pytest.raises(ValueError):
        im.task_labels(t, "pothole")


def _windows(seed=0, effect=3.0):
    """Nine drives, 100 windows each. Positive windows (bump, bad) have a higher peak by `effect`."""
    rng = np.random.default_rng(seed)
    parts = []
    for d in range(1, 10):
        lab = rng.random(100) < 0.2
        peak = np.abs(rng.normal(1.0, 0.3, 100)) + effect * lab
        parts.append(pd.DataFrame(dict(drive=d, start=np.arange(100) * 2.0, peak=peak, bump=lab,
                                       frac_bad=np.where(lab, 0.9, 0.0), frac_reg=0.0,
                                       frac_good=np.where(lab, 0.1, 1.0), speed=8.0, surface="asphalt")))
    w = pd.concat(parts, ignore_index=True)
    route_of = {d: r for r, ds in im.ROUTES.items() for d in ds}
    return w.assign(route=w["drive"].map(route_of))


def test_routes_are_a_partition_of_the_nine_drives():
    flat = sorted(d for ds in im.ROUTES.values() for d in ds)
    assert flat == list(range(1, 10)) and im.ROUTES["A"] == (1, 4, 7) and im.ROUTES["B"] == (2, 5, 8) and im.ROUTES["C"] == (3, 6, 9)


def test_fold_with_a_real_effect_scores_high_and_never_tunes_on_the_test_route():
    w = _windows(effect=3.0)
    for held in im.ROUTES:
        r = im.run_fold(w, "bump", held)
        assert r["auroc"] > 0.95 and r["f1"] > 0.9
        assert r["tuning_windows"] == 600 and r["test_windows"] == 300
        assert r["tp"] + r["fp"] + r["fn"] + r["tn"] == r["test_windows"]


def test_fold_with_no_effect_is_near_chance():
    w = _windows(effect=0.0, seed=3)
    r = im.run_fold(w, "bump", "A")
    assert 0.35 < r["auroc"] < 0.65 and r["f1"] <= r["all_positive_f1"] + 0.15


def test_threshold_comes_from_the_other_routes_only():
    """Route C's windows are all huge; if they leaked into tuning the threshold for fold A would be huge too."""
    w = _windows(effect=3.0)
    w.loc[w["route"] == "C", "peak"] += 100.0
    assert im.run_fold(w, "bump", "A")["threshold"] > 50                 # C is a tuning route for A, so it does matter there
    t_a = im.run_fold(w, "bump", "C")["threshold"]
    assert t_a < 10                                                       # tuned on A and B only
    # test route C scores are shifted far above that threshold, so everything is called positive
    r = im.run_fold(w, "bump", "C")
    assert r["fp"] + r["tp"] == r["test_windows"]


def test_fold_without_positives_is_nan_not_a_crash():
    w = _windows()
    w["bump"] = False
    r = im.run_fold(w, "bump", "A")
    assert math.isnan(r["auroc"]) and r["threshold"] is None and r["tp"] == 0


# ---------- whole script on a fake PVS folder ----------
def _fake_pvs(root, seed=0, effect=3.0, gravity_col="acc_z_dashboard"):
    rng = np.random.default_rng(seed)
    hz, seconds = 100, 120
    n = hz * seconds
    for d in range(1, 10):
        folder = root / f"PVS {d}"
        folder.mkdir(parents=True)
        t = 1.57e9 + np.arange(n) / hz
        bump = np.zeros(n, bool)
        for s in rng.choice(np.arange(10, 110), 8, replace=False):
            bump[int(s * hz):int(s * hz) + 40] = True
        bad = np.zeros(n, bool)
        bad[int(30 * hz):int(50 * hz)] = True
        acc = {f"acc_{a}_dashboard": rng.normal(0, 0.2, n) for a in "xyz"}
        acc[gravity_col] = 9.8 + rng.normal(0, 0.5, n) + effect * bump + 1.5 * effect / 3 * bad * rng.normal(0, 1, n)
        pd.DataFrame(dict(timestamp=t, speed=np.full(n, 10.0), **acc)).to_csv(folder / "dataset_gps_mpu_left.csv", index=False)
        lab = pd.DataFrame(dict(
            good_road_left=(~bad).astype(int), regular_road_left=0, bad_road_left=bad.astype(int),
            good_road_right=(~bad).astype(int), regular_road_right=0, bad_road_right=bad.astype(int),
            asphalt_road=(~bad).astype(int), cobblestone_road=0, dirt_road=bad.astype(int),
            no_speed_bump=(~bump).astype(int), speed_bump_asphalt=bump.astype(int), speed_bump_cobblestone=0))
        lab.to_csv(folder / "dataset_labels.csv", index=False)


def test_whole_script_on_a_fake_folder(tmp_path, monkeypatch, capsys):
    _fake_pvs(tmp_path / "in")
    monkeypatch.setattr(im, "INPUT_ROOT", str(tmp_path / "in"))
    monkeypatch.setattr(im, "OUT", str(tmp_path / "out"))
    im.main()
    out = capsys.readouterr().out
    assert "RESULT: ALL CHECKS PASSED" in out and "SUMMARY (15)" in out
    assert "FEATURE WORKS" in out
    assert "PROBLEM  " not in out
    for f in ("windows_15.csv", "folds_15.csv", "summary_15.json"):
        assert (tmp_path / "out" / f).exists()
    win = pd.read_csv(tmp_path / "out" / "windows_15.csv")
    assert len(win) == 9 * 60 and set(win["route"]) == {"A", "B", "C"}


def test_whole_script_with_no_effect_suspects_the_feature(tmp_path, monkeypatch, capsys):
    _fake_pvs(tmp_path / "in", effect=0.0)
    monkeypatch.setattr(im, "INPUT_ROOT", str(tmp_path / "in"))
    monkeypatch.setattr(im, "OUT", str(tmp_path / "out"))
    im.main()
    out = capsys.readouterr().out
    assert "SUSPECT THE FEATURE" in out


def test_whole_script_stops_on_a_missing_column(tmp_path, monkeypatch, capsys):
    _fake_pvs(tmp_path / "in")
    p = tmp_path / "in" / "PVS 4" / "dataset_gps_mpu_left.csv"
    pd.read_csv(p).drop(columns=["acc_z_dashboard"]).to_csv(p, index=False)
    monkeypatch.setattr(im, "INPUT_ROOT", str(tmp_path / "in"))
    monkeypatch.setattr(im, "OUT", str(tmp_path / "out"))
    with pytest.raises(SystemExit):
        im.main()
    assert "missing columns" in capsys.readouterr().out


def test_whole_script_stops_when_label_and_sensor_rows_differ(tmp_path, monkeypatch):
    _fake_pvs(tmp_path / "in")
    p = tmp_path / "in" / "PVS 2" / "dataset_labels.csv"
    pd.read_csv(p).iloc[:-5].to_csv(p, index=False)
    monkeypatch.setattr(im, "INPUT_ROOT", str(tmp_path / "in"))
    monkeypatch.setattr(im, "OUT", str(tmp_path / "out"))
    with pytest.raises(SystemExit):
        im.main()

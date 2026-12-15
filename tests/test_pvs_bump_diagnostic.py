"""Tests for scripts/kaggle/15b_pvs_bump_diagnostic.py (made-up signals only; no PVS data)."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "kaggle" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


bd = _load("bd15b", "15b_pvs_bump_diagnostic.py")
im = _load("im15", "15_pvs_imu_test.py")


def test_feature_is_the_same_as_script_15():
    x = np.random.default_rng(0).normal(9.8, 1.0, 3000)
    x[100] = np.nan
    assert np.allclose(bd.detrend(x, 0.01, 1.0), im.detrend(x, 0.01, 1.0), equal_nan=True)
    m = {"a": 0.2, "b": -9.7, "c": 1.0}
    assert bd.vertical_axis(m) == im.vertical_axis(m)
    assert bd.DETREND_S == im.DETREND_S


def test_event_runs():
    assert bd.event_runs([0, 1, 1, 0, 1, 0, 0, 1]) == [(1, 3), (4, 5), (7, 8)]
    assert bd.event_runs([0, 0]) == [] and bd.event_runs([1, 1]) == [(0, 2)]


def test_span_max_clips_and_handles_nan():
    x = np.array([1.0, np.nan, 5.0, 2.0])
    assert bd.span_max(x, -3, 2) == 1.0 and bd.span_max(x, 1, 10) == 5.0
    assert math.isnan(bd.span_max(x, 1, 2)) and math.isnan(bd.span_max(x, 4, 9))


def test_matched_share_and_auroc():
    assert bd.matched_share(3.0, [1, 2, 3, 4]) == pytest.approx((2 + 0.5) / 4)
    assert math.isnan(bd.matched_share(3.0, [])) and math.isnan(bd.matched_share(float("nan"), [1.0]))
    assert bd.matched_share(3.0, [np.nan, 1.0]) == 1.0
    assert bd.matched_auroc([1.0, 0.0, np.nan]) == 0.5 and math.isnan(bd.matched_auroc([np.nan]))


def _drive(n=6000):
    surf = np.zeros(n, int)
    surf[3000:] = 1                                   # first half asphalt (0), second half cobblestone (1)
    speed = np.full(n, 30.0)
    speed[1000:2000] = 10.0
    bump = np.zeros(n, bool)
    bump[1500:1600] = True
    return n, surf, speed, bump


def test_controls_match_surface_speed_and_keep_away_from_bumps():
    n, surf, speed, bump = _drive()
    rng = np.random.default_rng(0)
    c = bd.matched_controls(n, 200, surf, 0, speed, 30.0, bump, 1000, rng, step=50, tol=5, gap=1000)
    assert len(c) > 0
    for s in c:
        assert (surf[s:s + 200] == 0).mean() > 0.5
        assert abs(speed[s:s + 200].mean() - 30.0) <= 5
        assert not bump[max(0, s - 1000):s + 200 + 1000].any()
    # slow bump: controls must also be slow, and the only slow stretch is next to the bump -> none
    assert len(bd.matched_controls(n, 200, surf, 0, speed, 10.0, bump, 20, rng, step=50, tol=5, gap=1000)) == 0
    # cobblestone controls only from the second half
    c2 = bd.matched_controls(n, 200, surf, 1, speed, 30.0, bump, 1000, rng, step=50, tol=5, gap=1000)
    assert len(c2) > 0 and (c2 >= 2900).all()


def test_controls_capped_at_k_and_reproducible():
    n, surf, speed, bump = _drive()
    a = bd.matched_controls(n, 200, surf, 0, speed, 30.0, bump, 5, np.random.default_rng(1), step=50, tol=5, gap=100)
    b = bd.matched_controls(n, 200, surf, 0, speed, 30.0, bump, 5, np.random.default_rng(1), step=50, tol=5, gap=100)
    assert len(a) == 5 and (a == b).all()


def test_controls_degenerate_inputs():
    n, surf, speed, bump = _drive()
    rng = np.random.default_rng(0)
    assert len(bd.matched_controls(n, 0, surf, 0, speed, 30.0, bump, 5, rng)) == 0
    assert len(bd.matched_controls(100, 200, surf[:100], 0, speed[:100], 30.0, bump[:100], 5, rng)) == 0
    sp = np.full(n, np.nan)                            # no speed anywhere: mean is NaN, nothing matches, no crash
    assert len(bd.matched_controls(n, 200, surf, 0, sp, 30.0, bump, 5, rng)) == 0


def test_trace_bins_places_a_spike_in_the_right_bin():
    x = np.zeros(3000)
    x[1000 + 150] = 25.0                               # 1.5 s after the anchor at row 1000
    s, m, c = bd.trace_bins(x, [1000], spec=(-1.0, 3.0, 0.25))
    k = int(np.argmax(m))
    assert s[k] == pytest.approx(1.5) and m[k] == pytest.approx(1.0) and (c == 1).all()


def test_trace_bins_skips_bins_outside_the_drive():
    s, m, c = bd.trace_bins(np.ones(500), [100], spec=(-5.0, 1.0, 0.5))
    assert np.isnan(m[0]) and c[0] == 0 and m[-1] == 1.0


# ---------- whole script on a fake PVS folder ----------
def _fake(root, dash_effect, below_effect, seed=0):
    rng = np.random.default_rng(seed)
    n = 100 * 300
    for d in range(1, 10):
        f = root / f"PVS {d}"
        f.mkdir(parents=True)
        bump = np.zeros(n, bool)
        speed = np.full(n, 10.0)                       # m/s
        starts = [3000 + 4000 * k for k in range(6)] + ([27000] if d <= 6 else [])   # 7 + 7 + ... = 60 over 9 drives
        for s in starts:
            bump[s:s + 300] = True
            speed[s - 500:s + 800] = 4.0               # slow down for the bump
        speed[1000:2000] = 4.0                         # some slow driving with no bump, for controls
        speed[15500:16500] = 4.0
        cols = {}
        for pos, eff in (("dashboard", dash_effect), ("above_suspension", dash_effect), ("below_suspension", below_effect)):
            base = 0.5 + speed / 10.0                  # faster = rougher
            z = 9.8 + rng.normal(0, 1, n) * base
            for s in starts:
                z[s + 50:s + 70] += eff
            cols.update({f"acc_x_{pos}": rng.normal(0, 0.2, n), f"acc_y_{pos}": rng.normal(0, 0.2, n), f"acc_z_{pos}": z})
        pd.DataFrame(dict(timestamp=1.57e9 + np.arange(n) / 100, speed=speed, **cols)).to_csv(f / "dataset_gps_mpu_left.csv", index=False)
        pd.DataFrame(dict(asphalt_road=1, cobblestone_road=0, dirt_road=0, speed_bump_asphalt=bump.astype(int),
                          speed_bump_cobblestone=0, index=np.arange(n))).drop(columns="index").to_csv(f / "dataset_labels.csv", index=False)


def test_whole_script_finds_bumps_on_one_position_only(tmp_path, monkeypatch, capsys):
    _fake(tmp_path / "in", dash_effect=0.0, below_effect=15.0)
    monkeypatch.setattr(bd, "INPUT_ROOT", str(tmp_path / "in"))
    monkeypatch.setattr(bd, "OUT", str(tmp_path / "out"))
    bd.main()
    out = capsys.readouterr().out
    assert "SUMMARY (15b)" in out and "RESULT: ALL CHECKS PASSED" in out, out[-3000:]
    s = pd.read_json(tmp_path / "out" / "summary_15b.json", typ="series")
    res = {r["position"]: r for r in s["results"]}
    assert res["below_suspension"]["auroc_all"] > 0.9
    assert 0.3 < res["dashboard"]["auroc_all"] < 0.7
    tr = pd.read_csv(tmp_path / "out" / "trace_15b.csv")
    below = tr[tr["position"] == "below_suspension"]
    peak = below.loc[(below["bump_mean"] / below["control_mean"]).idxmax(), "from_s"]
    assert 0.25 <= peak <= 0.75                        # spike put at 0.5 to 0.7 s after the label start


def test_whole_script_skips_a_missing_position(tmp_path, monkeypatch, capsys):
    _fake(tmp_path / "in", dash_effect=10.0, below_effect=10.0)
    for d in range(1, 10):
        p = tmp_path / "in" / f"PVS {d}" / "dataset_gps_mpu_left.csv"
        pd.read_csv(p).drop(columns=["acc_x_below_suspension", "acc_y_below_suspension", "acc_z_below_suspension"]).to_csv(p, index=False)
    monkeypatch.setattr(bd, "INPUT_ROOT", str(tmp_path / "in"))
    monkeypatch.setattr(bd, "OUT", str(tmp_path / "out"))
    bd.main()
    out = capsys.readouterr().out
    assert "position below_suspension skipped" in out and "RESULT: ALL CHECKS PASSED" in out

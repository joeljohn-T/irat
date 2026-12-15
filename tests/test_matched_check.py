"""Tests for scripts/13b_roadsens_matched_check.py (made-up signals only)."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("mc13b", ROOT / "scripts" / "13b_roadsens_matched_check.py")
mc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mc)


def _gps(n, kmh, lat0=12.97, lon0=77.59):
    """Row times (0.01 s) and a straight GPS track going east at a steady speed (km/h; scalar or per row)."""
    t = np.arange(n) / 100.0
    v = np.broadcast_to(np.asarray(kmh, float), (n,)) / 3.6
    x = np.cumsum(v) / 100.0
    lon = lon0 + x / (111320.0 * math.cos(math.radians(lat0)))
    return t, np.full(n, lat0), lon


def test_speed_from_gps_steady():
    t, la, lo = _gps(3000, 36.0)
    v = mc.speed_kmh_rows(t, la, lo)
    assert np.isfinite(v).all() and np.allclose(v[200:-200], 36.0, atol=0.5)


def test_speed_follows_a_change_and_survives_one_bad_gps_jump():
    t, la, lo = _gps(6000, np.where(np.arange(6000) < 3000, 20.0, 50.0))
    v = mc.speed_kmh_rows(t, la, lo)
    assert abs(v[1500] - 20) < 1 and abs(v[4500] - 50) < 1
    lo2 = lo.copy()
    lo2[2000:] += 0.001                                    # one jump of about 100 m at 20 s
    v2 = mc.speed_kmh_rows(t, la, lo2)
    assert abs(v2[1000] - 20) < 1 and abs(v2[2500] - 20) < 1.5       # the median hides the single spike


def test_speed_degenerate_inputs_give_nan_not_a_crash():
    assert np.isnan(mc.speed_kmh_rows([0.0], [1.0], [1.0])).all()
    assert np.isnan(mc.speed_kmh_rows(np.arange(100) / 100, np.full(100, np.nan), np.full(100, np.nan))).all()
    t = np.arange(150) / 100.0                              # 1.5 s: only two 1 s points, no usable pair median but still defined
    v = mc.speed_kmh_rows(t, np.full(150, 12.97), np.full(150, 77.59))
    assert len(v) == 150 and (np.nan_to_num(v) == 0).all()
    t, la, lo = _gps(600, 400.0)                            # 400 km/h is not a car: NaN
    assert np.isnan(mc.speed_kmh_rows(t, la, lo)).all()


def test_span_max_and_label_mask():
    x = np.array([1.0, np.nan, 5.0, 2.0])
    assert mc.span_max(x, -3, 2) == 1.0 and mc.span_max(x, 1, 10) == 5.0 and math.isnan(mc.span_max(x, 1, 2))
    m = mc.label_mask(np.arange(10.0), [(2, 3), (7, 7)])
    assert list(np.where(m)[0]) == [2, 3, 7]


def test_controls_respect_speed_gap_length_and_cap():
    n = 6000
    sp = np.full(n, 30.0)
    sp[1000:2000] = 10.0
    lab = np.zeros(n, bool)
    lab[1500:1600] = True
    rng = np.random.default_rng(0)
    c = mc.matched_controls(n, 200, sp, 30.0, lab, 1000, rng, step=50, tol=5, gap=1000)
    assert len(c) > 0
    for s in c:
        assert s + 200 <= n and abs(sp[s:s + 200].mean() - 30.0) <= 5 and not lab[max(0, s - 1000):s + 1200].any()
    assert len(mc.matched_controls(n, 200, sp, 10.0, lab, 20, rng, step=50, tol=5, gap=1000)) == 0     # slow road is next to the label
    assert len(mc.matched_controls(n, 200, sp, 30.0, lab, 5, rng, step=50, tol=5, gap=100)) == 5
    assert len(mc.matched_controls(n, 0, sp, 30.0, lab, 5, rng)) == 0
    assert len(mc.matched_controls(100, 200, sp[:100], 30.0, lab[:100], 5, rng)) == 0
    assert len(mc.matched_controls(n, 200, sp, float("nan"), lab, 5, rng)) == 0
    assert len(mc.matched_controls(n, 200, np.full(n, np.nan), 30.0, lab, 5, rng)) == 0


def test_controls_reject_a_half_fast_half_slow_window():
    n = 4000
    sp = np.full(n, 10.0)
    sp[2000:] = 40.0
    lab = np.zeros(n, bool)
    c = mc.matched_controls(n, 600, sp, 25.0, lab, 50, np.random.default_rng(0), step=50, tol=20, gap=0)
    assert len(c) == 0                                    # windows straddling 10 and 40 km/h average 25 but are not "25 km/h"
    c = mc.matched_controls(n, 600, sp, 25.0, lab, 50, np.random.default_rng(0), step=50, tol=20, gap=0, band=20)
    assert len(c) > 0


def test_share_and_auroc():
    assert mc.matched_share(3.0, [1, 2, 3, 4]) == pytest.approx(0.625)
    assert math.isnan(mc.matched_share(3.0, [])) and math.isnan(mc.matched_share(float("nan"), [1.0]))
    assert mc.matched_auroc([1.0, 0.0, np.nan]) == 0.5 and math.isnan(mc.matched_auroc([np.nan]))


def test_cluster_bootstrap():
    lo, hi = mc.cluster_bootstrap({1: [0.9, 0.95], 2: [0.85], 3: [1.0, 0.9], 4: [0.8]})
    assert 0.75 < lo <= hi <= 1.0
    lo, hi = mc.cluster_bootstrap({1: [0.2], 2: [0.8], 3: [0.3], 4: [0.7], 5: [0.5]})
    assert lo < 0.5 < hi
    assert all(math.isnan(x) for x in mc.cluster_bootstrap({1: [0.7]}))
    assert all(math.isnan(x) for x in mc.cluster_bootstrap({1: [np.nan], 2: [np.nan]}))
    assert mc.cluster_bootstrap({1: [0.6], 2: [0.7]}, seed=1) == mc.cluster_bootstrap({1: [0.6], 2: [0.7]}, seed=1)


def test_trace_spike_lands_in_its_bin():
    x = np.zeros(3000)
    x[1150] = 25.0
    s, m, c = mc.trace_bins(x, [1000], spec=(-1.0, 3.0, 0.25))
    assert s[int(np.argmax(m))] == pytest.approx(1.5) and m.max() == pytest.approx(1.0)


def _one_session(effect, slow_potholes, seed=0, n=60000):
    """Session with a speed-dependent roughness (faster = rougher) and 6 labelled pothole stretches of 3 s."""
    rng = np.random.default_rng(seed)
    kmh = np.full(n, 40.0)
    starts = [6000 + 8000 * k for k in range(6)]
    if slow_potholes:
        for s in starts:
            kmh[s - 300:s + 600] = 10.0                     # drivers slow down at potholes (3 s before, 3 s after)
    for s in (2000 + 8000 * k for k in range(6)):
        kmh[s:s + 600] = 10.0                           # slow driving with no label (queues, junctions)
    rough = 0.2 + kmh / 20.0
    z = 9.81 + rng.normal(0, 1, n) * rough
    for s in starts:
        z[s + 100:s + 120] += effect
    t, la, lo = _gps(n, kmh)
    ann = np.full(n, None, dtype=object)
    for s in starts:
        ann[s:s + 300] = "Pothole"
    d = pd.DataFrame(dict(seconds_elapsed=t, accelerometer_x=0.0, accelerometer_y=0.0, accelerometer_z=z,
                          gravity_x=0.0, gravity_y=0.0, gravity_z=9.81, location_latitude=la, location_longitude=lo,
                          annotation_text=ann))
    return d


def test_session_events_find_a_real_effect_and_ignore_the_speed_confound():
    d = _one_session(effect=12.0, slow_potholes=True)
    t = d["seconds_elapsed"].to_numpy()
    vert = mc.fc10.vertical_acc(d[mc.fc10.ACC].to_numpy(float), d[mc.fc10.GRAV].to_numpy(float))
    flat = np.abs(mc.fc13.detrend(vert, 0.01, 1.0))
    speed = mc.speed_kmh_rows(t, d["location_latitude"], d["location_longitude"])
    pot = mc.fc10.rs06b.runs(t, d["annotation_text"].tolist(), "pothole")
    assert len(pot) == 6
    rows, ev_a, ct_a = mc.session_events(t, flat, speed, pot, [], np.random.default_rng(0))
    assert len(rows) == 6 and len(ev_a) == 6 and len(ct_a) > 0
    assert all(r["controls"] > 0 and abs(r["speed_kmh"] - 10.0) < 3 for r in rows)
    assert mc.matched_auroc([r["share"] for r in rows]) > 0.95
    # without the effect the matched AUROC is near chance although the potholes were taken slowly
    d0 = _one_session(effect=0.0, slow_potholes=True)
    vert0 = mc.fc10.vertical_acc(d0[mc.fc10.ACC].to_numpy(float), d0[mc.fc10.GRAV].to_numpy(float))
    flat0 = np.abs(mc.fc13.detrend(vert0, 0.01, 1.0))
    rows0, _, _ = mc.session_events(t, flat0, speed, pot, [], np.random.default_rng(0))
    assert 0.1 < mc.matched_auroc([r["share"] for r in rows0]) < 0.9


def _write_folder(root, effect, slow, sessions=(88, 89, 100, 101, 102), seed0=0):
    for k, s in enumerate(sessions):
        _one_session(effect, slow, seed=seed0 + k).to_csv(root / f"{s}.csv", index=False)


def test_whole_script_on_fake_files(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "combined"
    folder.mkdir()
    _write_folder(folder, effect=12.0, slow=True)
    monkeypatch.setattr(mc, "COMBINED", folder)
    monkeypatch.setattr(mc.fc10, "session_file", lambda s, **k: folder / f"{int(s)}.csv")
    monkeypatch.setattr(mc, "OUT", tmp_path / "out")
    mc.main()
    out = capsys.readouterr().out
    assert "SUMMARY (13b)" in out and "RESULT: ALL CHECKS PASSED" in out, out[-2500:]
    assert "ABOVE 0.5" in out
    for f in ("events_13b.csv", "trace_13b.csv", "sessions_13b.csv", "summary_13b.json"):
        assert (tmp_path / "out" / f).exists()
    ev = pd.read_csv(tmp_path / "out" / "events_13b.csv")
    assert len(ev) == 30 and ev["session"].nunique() == 5


def test_short_session_uses_the_sensitivity_pass(tmp_path, monkeypatch, capsys):
    """A 60 s session with a 15 s stretch at 20 to 35 s: no control 10 s away fits, one 5 s away does."""
    folder = tmp_path / "combined"
    folder.mkdir()
    n = 6000
    rng = np.random.default_rng(0)
    t, la, lo = _gps(n, 30.0)
    z = 9.81 + rng.normal(0, 1, n)
    z[2500:2520] += 12.0
    ann = np.full(n, None, dtype=object)
    ann[2000:3500] = "Pothole"
    pd.DataFrame(dict(seconds_elapsed=t, accelerometer_x=0.0, accelerometer_y=0.0, accelerometer_z=z, gravity_x=0.0,
                      gravity_y=0.0, gravity_z=9.81, location_latitude=la, location_longitude=lo,
                      annotation_text=ann)).to_csv(folder / "88.csv", index=False)
    monkeypatch.setattr(mc, "COMBINED", folder)
    monkeypatch.setattr(mc.fc10, "session_file", lambda s, **k: folder / f"{int(s)}.csv")
    monkeypatch.setattr(mc, "OUT", tmp_path / "out")
    mc.main()
    out = capsys.readouterr().out
    ev = pd.read_csv(tmp_path / "out" / "events_13b.csv")
    assert ev["controls"].iloc[0] == 0 and ev["controls_sens"].iloc[0] > 0
    assert "SENSITIVITY" in out and "sensitivity pass" in out


def test_whole_script_no_effect_is_not_clearly_different(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "combined"
    folder.mkdir()
    _write_folder(folder, effect=0.0, slow=True, seed0=10)
    monkeypatch.setattr(mc, "COMBINED", folder)
    monkeypatch.setattr(mc.fc10, "session_file", lambda s, **k: folder / f"{int(s)}.csv")
    monkeypatch.setattr(mc, "OUT", tmp_path / "out")
    mc.main()
    assert "NOT CLEARLY DIFFERENT" in capsys.readouterr().out


def test_whole_script_stops_without_pothole_labels(tmp_path, monkeypatch):
    folder = tmp_path / "combined"
    folder.mkdir()
    d = _one_session(0.0, False)
    d["annotation_text"] = None
    d.to_csv(folder / "88.csv", index=False)
    monkeypatch.setattr(mc, "COMBINED", folder)
    monkeypatch.setattr(mc.fc10, "session_file", lambda s, **k: folder / f"{int(s)}.csv")
    monkeypatch.setattr(mc, "OUT", tmp_path / "out")
    with pytest.raises(SystemExit):
        mc.main()

"""Phase 4: virtual bus passes (irat/sim_passes.py). Small made-up inputs; no real files."""
import numpy as np
import pandas as pd
import pytest

from irat import config as C
from irat import sim_passes as P


def test_day_types():
    t = P.day_types("2027-04-01", 7)             # 1 April 2027 is a Thursday
    assert t.tolist() == [0, 0, 1, 2, 0, 0, 0]


def test_resample_lines_spacing_and_ends():
    x, y, k = np.array([0.0, 100.0, 0.0, 0.0]), np.zeros(4), np.array([1, 1, 2, 2])
    y[3] = 30.0
    px, py, pk = P.resample_lines(x, y, k, 12.5)
    a = np.sort(px[pk == 1])
    assert len(a) == 9 and a[0] == 0.0 and a[-1] == 100.0 and np.diff(a).max() <= 12.5 + 1e-9
    b = np.sort(py[pk == 2])
    assert len(b) == 4 and b[-1] == 30.0 and np.diff(b).max() <= 12.5 + 1e-9         # the segment 100,0 -> 0,0 never joins line 2


def test_piece_trips_counts_each_shape_once():
    # shape 0 runs along y=0 with points 5 m apart (many points in the buffer), shape 1 is 10 m away, shape 2 far away
    x0 = np.arange(0, 100, 5.0)
    px = np.r_[x0, x0, x0]
    py = np.r_[np.zeros(20), np.full(20, 10.0), np.full(20, 500.0)]
    code = np.r_[np.zeros(20, int), np.ones(20, int), np.full(20, 2)]
    trips = np.array([[10.0, 5, 1], [4.0, 2, 0], [100.0, 100, 100]])
    T = P.piece_trips(px, py, code, trips, np.array([50.0, 50.0]), np.array([0.0, 200.0]), 15.0)
    assert T[0].tolist() == [14.0, 7.0, 1.0]                 # shapes 0 and 1, once each
    assert T[1].tolist() == [0.0, 0.0, 0.0]
    T2 = P.piece_trips(px, py, code, trips, np.array([50.0]), np.array([0.0]), 5.0)
    assert T2[0].tolist() == [10.0, 5.0, 1.0]                # shape 1 is outside a 5 m buffer


def test_cell_passes():
    sc = pd.DataFrame({"shape_id": ["a", "a", "b", "c"], "cell": ["x", "x", "x", "y"], "ward_no": [1, 2, 1, 1],
                       "length_m": [100.0, 50.0, 300.0, 80.0]})
    tr = pd.DataFrame({"shape_id": ["a", "b", "c"], "trips_weekday": [10.0, 30.0, 5.0], "trips_sat": [4.0, 0, 5], "trips_sun": [0.0, 0, 5]})
    t = P.cell_passes(sc, tr).set_index("cell")
    assert t.loc["x", ["N_wd", "N_sat", "N_sun"]].tolist() == [40, 4, 0]       # shape a counted once although it has two ward rows
    assert t.loc["x", "Lbar_m"] == pytest.approx((14 * 150 + 30 * 300) / 44)   # weighted by trips over all day types
    assert t.loc["y", "Lbar_m"] == pytest.approx(80.0)


def test_jitter_stay():
    import h3
    from irat.geo import hex_cells
    lat, lon = np.array([12.97, 12.9701]), np.array([77.59, 77.5901])
    own = hex_cells(lat, lon, 9)
    s0, a0 = P.jitter_stay(lat, lon, own, 0.0, 9, C.UTM_BENGALURU)
    assert (s0 == 1).all() and (a0 == None).all()                     # noqa: E711
    s1, a1 = P.jitter_stay(lat, lon, own, 0.3, 9, C.UTM_BENGALURU)
    assert s1.min() >= 0.9
    s2, a2 = P.jitter_stay(lat, lon, own, 200.0, 9, C.UTM_BENGALURU)
    assert (s2 < 0.6).all() and all(a is not None and a != o for a, o in zip(a2, own))
    assert all(h3.is_valid_cell(a) for a in a2)


def _cov(N=(1, 1, 1), T=((1, 1, 1),), stay=(1.0,), alt=(None,), piece_cell=("a",), lbar=1000.0, cells=("a",)):
    ct = pd.DataFrame({"cell": list(cells), "N_wd": N[0], "N_sat": N[1], "N_sun": N[2], "Lbar_m": lbar})
    return P.build_coverage(9, list(piece_cell), np.array(T, float), ct, np.array(stay), np.array(alt, dtype=object))


def _truth(n=1, appear=0, repair=999, piece=0):
    return pd.DataFrame({"piece_idx": np.full(n, piece, np.int32), "appear_day": np.full(n, appear, np.int32),
                         "repair_day": np.full(n, repair, np.int64), "initial": True})


def test_build_coverage_f_clipped_and_alt_index():
    cov = _cov(N=(10, 10, 10), T=((4, 40, 0), (1, 1, 1)), stay=(0.5, 1.0), alt=("b", None), piece_cell=("a", "a"), cells=("a",))
    assert cov["f"][0].tolist() == [0.4, 1.0, 0.0]                    # clipped to 1; no trips -> 0
    assert list(cov["cells"]) == ["a", "b"] and cov["alt"].tolist() == [1, -1]
    assert cov["N"][:, 1].tolist() == [0, 0, 0]                       # the spill cell has no route of its own
    cov0 = _cov(N=(0, 0, 0), T=((3, 3, 3),))
    assert cov0["f"].sum() == 0


def test_passes_scale_with_share_and_no_events_without_potholes_or_false_alarms():
    cov = _cov(N=(200, 100, 50))
    empty = _truth(0)
    r = P.simulate_passes(1, empty, cov, share=0.1, fa_per_km=0.0, days=70, start_date="2027-04-01")
    assert r["n_events"].sum() == 0 and r["n_seen"].sum() == 0
    dt = P.day_types("2027-04-01", 70)
    want = 0.1 * np.where(dt == 0, 200, np.where(dt == 1, 100, 50)).sum()
    assert r["n_pass"].sum() == pytest.approx(want, rel=0.05)


def test_false_alarm_rate_per_pass_is_q():
    cov = _cov(N=(2000, 2000, 2000), lbar=500.0)            # 500 m of route per pass
    r = P.simulate_passes(2, _truth(0), cov, share=1.0, fa_per_km=0.4, days=30)
    q = 1 - np.exp(-0.4 * 0.5)
    assert r["q"][0] == pytest.approx(q)
    assert r["n_seen"].sum() / r["n_pass"].sum() == pytest.approx(q, rel=0.03)
    assert (r["n_seen"] <= r["n_events"]).all() and (r["n_seen"] <= r["n_pass"]).all()


def test_certain_detection_every_pass():
    cov = _cov(N=(1, 1, 1))
    r = P.simulate_passes(3, _truth(1, appear=2, repair=5), cov, share=1.0, d=1.0, fa_per_km=0.0, days=8)
    assert r["n_events"][:, 0].tolist() == [0, 0, 1, 1, 1, 0, 0, 0]       # exists on days 2, 3, 4
    assert r["n_seen"][:, 0].tolist() == r["n_events"][:, 0].tolist()
    assert (r["n_pass"][:, 0] == 1).all()


def test_no_detection_when_d_is_zero_or_pothole_off_route():
    cov = _cov(N=(5, 5, 5))
    assert P.simulate_passes(4, _truth(3), cov, share=1.0, d=0.0, fa_per_km=0.0, days=10)["n_events"].sum() == 0
    cov_off = _cov(N=(5, 5, 5), T=((0, 0, 0),))
    r = P.simulate_passes(4, _truth(3), cov_off, share=1.0, d=1.0, fa_per_km=0.0, days=10)
    assert r["n_events"].sum() == 0 and r["diag"]["on_route_potholes"] == 0


def test_detection_rate_per_pothole_pass_is_d():
    cov = _cov(N=(50, 50, 50))
    r = P.simulate_passes(5, _truth(20), cov, share=0.5, d=0.485, fa_per_km=0.0, days=60)
    dg = r["diag"]
    assert dg["pothole_detections"] / dg["pothole_passes"] == pytest.approx(0.485, rel=0.03)


def test_gps_spill_moves_events_and_conserves_them():
    cov = _cov(N=(20, 20, 20), stay=(0.4,), alt=("b",), cells=("a",))
    r = P.simulate_passes(6, _truth(5), cov, share=1.0, d=0.8, fa_per_km=0.0, days=40)
    assert r["diag"]["spilled"] > 0
    assert r["n_events"].sum() == r["diag"]["pothole_detections"]         # nothing created or lost
    assert r["n_events"][:, 1].sum() == r["diag"]["spilled"]
    assert r["n_events"][:, 1].sum() / r["diag"]["pothole_detections"] == pytest.approx(0.6, abs=0.05)
    assert (r["n_seen"][:, 1] == r["n_pass"][:, 1]).all()                 # a spilled detection is a seen pass


def test_repeat_lookalike_cells_raise_false_alarms():
    cov = _cov(N=(100, 100, 100), lbar=100.0)
    a = P.simulate_passes(7, _truth(0), cov, share=1.0, fa_per_km=0.0, repeat_share=0.0, days=20)
    b = P.simulate_passes(7, _truth(0), cov, share=1.0, fa_per_km=0.0, repeat_share=1.0, repeat_p=0.3, days=20)
    assert a["n_seen"].sum() == 0
    assert b["n_seen"].sum() / b["n_pass"].sum() == pytest.approx(0.3, rel=0.05) and b["repeat_cells"].all()


def test_same_seed_same_result_other_seed_differs():
    cov = _cov(N=(30, 30, 30))
    a = P.simulate_passes(8, _truth(4), cov, days=30)
    b = P.simulate_passes(8, _truth(4), cov, days=30)
    c = P.simulate_passes(9, _truth(4), cov, days=30)
    assert (a["n_events"] == b["n_events"]).all() and (a["n_pass"] == b["n_pass"]).all()
    assert not (a["n_pass"] == c["n_pass"]).all()


def test_sweep_constants():
    assert C.SIM_EQUIPPED_SHARE in C.SIM_EQUIPPED_SWEEP and C.SIM_GPS_SD_M in C.SIM_GPS_SWEEP and C.SIM_FA_PER_KM in C.SIM_FA_SWEEP
    assert C.SIM_DETECT_PER_PASS == pytest.approx(33 / 68) and C.SIM_DETECT_UPPER == pytest.approx(39 / 68)


def test_cell_passes_extra_pairs_add_trips_not_length():
    sc = pd.DataFrame({"shape_id": ["a"], "cell": ["x"], "ward_no": [1], "length_m": [100.0]})
    tr = pd.DataFrame({"shape_id": ["a", "b"], "trips_weekday": [10.0, 5.0], "trips_sat": [0.0, 0], "trips_sun": [0.0, 0]})
    extra = pd.DataFrame({"shape_id": ["a", "b", "b", "b"], "cell": ["x", "x", "x", "z"]})     # a is already in x; b beside x; b only beside z
    t = P.cell_passes(sc, tr, extra).set_index("cell")
    assert t.loc["x", "N_wd"] == 15 and t.loc["x", "Lbar_m"] == pytest.approx(100.0)           # b adds trips, not length
    assert t.loc["z", "N_wd"] == 5 and np.isnan(t.loc["z", "Lbar_m"])


def test_piece_trips_returns_unique_pairs_across_chunks():
    px, py, code = np.arange(0, 100, 5.0), np.zeros(20), np.zeros(20, int)
    T, pp_, ps = P.piece_trips(px, py, code, np.array([[2.0, 1, 0]]), np.array([20.0, 60.0, 500.0]), np.zeros(3), 15.0, chunk=2, return_pairs=True)
    assert pp_.tolist() == [0, 1] and ps.tolist() == [0, 0] and T[:, 0].tolist() == [2.0, 2.0, 0.0]


def test_spill_without_alternative_cell_stays():
    cov = _cov(N=(10, 10, 10), stay=(0.2,), alt=(None,))                    # stay < 1 but no other cell known: nothing moves
    r = P.simulate_passes(10, _truth(3), cov, share=1.0, d=1.0, fa_per_km=0.0, days=5)
    assert r["diag"]["spilled"] == 0 and r["n_events"][:, 0].sum() == r["diag"]["pothole_detections"]


def test_saved_summary_of_script_20_has_no_problems():
    import json
    f = C.RESULTS / "phase4_20_passes" / "summary_20.json"
    if not f.exists():
        pytest.skip("script 20 has not been run here")
    assert json.loads(f.read_text())["problems"] == []

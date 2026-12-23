import json

import h3
import numpy as np
import pandas as pd
import pytest

from irat import config as C
from irat import hard_misses as H
from irat import sim_eval as E
from irat import sim_map as M
from irat import sim_passes as P
from irat import sim_run as R
from irat import sim_truth as S

HAVE_DATA = all(p.exists() for p in H.input_files())
HAVE_RESULT = (C.MISS_RESULTS / "summary_52.json").exists()


def small_cov(n_trips=50, cells=("a",), piece_cell=("a",), lbar=1000.0):
    ct = pd.DataFrame({"cell": list(cells), "N_wd": n_trips, "N_sat": n_trips, "N_sun": n_trips, "Lbar_m": lbar})
    k = len(piece_cell)
    return P.build_coverage(9, list(piece_cell), np.full((k, 3), float(n_trips)), ct, np.ones(k), np.array([None] * k, dtype=object))


def potholes(n, appear=0, repair=999):
    return pd.DataFrame({"piece_idx": np.zeros(n, np.int32), "appear_day": np.full(n, appear, np.int32), "repair_day": np.full(n, repair, np.int64), "initial": True})


class SmallCity:
    def __init__(self):
        cells = sorted(h3.grid_disk(h3.latlng_to_cell(12.97, 77.59, 9), 2))
        n = len(cells)
        self.standing = 30
        ct = pd.DataFrame({"cell": cells, "N_wd": 60, "N_sat": 60, "N_sun": 60, "Lbar_m": 300.0})
        self._cov = P.build_coverage(9, cells, np.full((n, 3), 60.0), ct, np.ones(n), np.array([None] * n, dtype=object))
        self._cent = M.cell_centres_m(list(self._cov["cells"]))
        self._p = S.piece_probabilities(np.ones(n), np.full(n, 25.0), "P2")

    def cov(self, res, sd):
        return self._cov, self._cent

    def probs(self, mode):
        return self._p


GRID = dict(map=[0.5], b1=[8.0], b2=[(8.0, 2)])


@pytest.mark.parametrize("hidden", C.MISS_SHARES)
def test_average_detection_stays_the_same(hidden):
    p = H.visible_chance(C.SIM_DETECT_PER_PASS, hidden)
    assert 0 < p <= 1 and (1 - hidden) * p == pytest.approx(33 / 68)


def test_impossible_hidden_shares_are_refused():
    for u in (-0.1, 0.52, 1.0):
        with pytest.raises(ValueError):
            H.visible_chance(33 / 68, u)


def test_hidden_draw_is_fixed_nested_and_near_its_share():
    a, b = H.draw_visible(3, 20000, 0.2), H.draw_visible(3, 20000, 0.51)
    assert np.array_equal(a, H.draw_visible(3, 20000, 0.2)) and not (b & ~a).any()
    assert H.draw_visible(3, 20000, 0.0).all() and (~b).mean() == pytest.approx(0.51, abs=0.02)


def test_hidden_potholes_are_never_seen_and_visible_ones_more_often():
    cov, t = small_cov(), potholes(2)
    r = P.simulate_passes(1, t, cov, share=1.0, d=0.4, fa_per_km=0.0, days=60, d_each=[0.0, 0.0])
    assert r["n_events"].sum() == 0 and r["diag"]["pothole_passes"] == 2 * 50 * 60
    r = P.simulate_passes(1, t, cov, share=1.0, d=0.4, fa_per_km=0.0, days=60, d_each=[0.8, 0.0])
    assert r["diag"]["pothole_detections"] / (50 * 60) == pytest.approx(0.8, abs=0.03)
    for bad in ([0.5], [0.5, 1.2], [0.5, -0.1]):
        with pytest.raises(ValueError):
            P.simulate_passes(1, t, cov, days=3, d_each=bad)


def test_detection_chances_follow_the_pothole_when_some_are_off_the_route():
    ct = pd.DataFrame({"cell": ["a", "b"], "N_wd": [50, 0], "N_sat": [50, 0], "N_sun": [50, 0], "Lbar_m": 100.0})
    cov = P.build_coverage(9, ["a", "b"], np.array([[50.0] * 3, [0.0] * 3]), ct, np.ones(2), np.array([None, None], dtype=object))
    t = potholes(2)
    t["piece_idx"] = np.array([1, 0], np.int32)
    seen = P.simulate_passes(1, t, cov, share=1.0, fa_per_km=0.0, days=10, d_each=[0.0, 1.0])
    unseen = P.simulate_passes(1, t, cov, share=1.0, fa_per_km=0.0, days=10, d_each=[1.0, 0.0])
    assert seen["diag"]["pothole_detections"] == 500 and unseen["diag"]["pothole_detections"] == 0


def test_same_chance_for_all_equals_the_ordinary_simulator():
    cov, t = small_cov(), potholes(6, 2, 40)
    a = P.simulate_passes(4, t, cov, days=60)
    b = P.simulate_passes(4, t, cov, days=60, d_each=np.full(6, C.SIM_DETECT_PER_PASS))
    assert all(np.array_equal(a[k], b[k]) for k in ("n_pass", "n_seen", "n_events")) and a["diag"] == b["diag"]


def test_no_hidden_potholes_gives_the_ordinary_scores():
    city, cfg = SmallCity(), R.default_cfg()
    plain = pd.DataFrame(R.run_seed(1, cfg, city, GRID))
    opt = H.HiddenPotholes(0.0)
    pd.testing.assert_frame_equal(plain, pd.DataFrame(R.run_seed(1, cfg, city, GRID, pass_options=opt)))
    assert opt.info["hidden_share_real"] == 0 and opt.info["mean_detect_real"] == pytest.approx(33 / 68)
    other = pd.DataFrame(R.run_seed(1, cfg, city, GRID, pass_options=H.HiddenPotholes(0.51)))
    assert not other["flagged_cell_days"].equals(plain["flagged_cell_days"])


@pytest.mark.skipif(not HAVE_DATA, reason="simulator tables are not here")
def test_default_run_still_gives_the_saved_numbers_of_script_21():
    inp = H.load_inputs()[0]
    row = pd.DataFrame(R.run_seed(1, R.default_cfg(), inp, dict(map=[0.5])))
    old = pd.read_csv(H.TUNE_DIR / "tuning_grid.csv", dtype={"param": str})
    old = old[(old["seed"] == 1) & (old["method"] == "map") & (old["param"] == "0.5")]
    assert len(old) == 1
    for c in E.REPORTED:
        assert float(row[c].iloc[0]) == pytest.approx(float(old[c].iloc[0]), abs=1e-9)


@pytest.mark.skipif(not HAVE_DATA, reason="simulator tables are not here")
def test_methods_and_ward_shares_are_the_earlier_ones():
    s = H.chosen()
    assert H.method_grid(s) == dict(map=[0.5], b1=[8.0], b2=[(8.0, 2)])
    inp, _, same = H.load_inputs()
    assert inp.standing == 8523 and same in (None, True)
    w = pd.read_csv(H.WARD_TABLE).set_index("ward_no")["p1_share"]
    got = pd.Series(inp.probs("P1")).groupby(inp.pieces["ward_no"].to_numpy()).sum()
    assert np.abs(got.reindex(w.index).fillna(0) - w).max() < 1e-5


@pytest.mark.skipif(not HAVE_DATA, reason="simulator tables are not here")
def test_complaint_file_is_compared_with_the_ward_table(tmp_path):
    raw, table = tmp_path / "raw.csv", tmp_path / "wards.csv"
    pd.DataFrame({"Type_of_Wo": ["Pothole"] * 4 + ["Other"], "Status": ["Open", "Open", "Resolved", "Rejected", "Open"], "Ward_Name": ["A (1)", "A (1)", "B (2)", "B (2)", "B (2)"]}).to_csv(raw, index=False)
    pd.DataFrame({"ward_no": [1, 2, 3], "fms_potholes": [2, 1, 0]}).to_csv(table, index=False)
    inp, source, same = H.load_inputs(raw, table)
    assert (inp.standing, source, same) == (3, "complaint file", True)
    inp, source, same = H.load_inputs(tmp_path / "none.csv", table)
    assert (inp.standing, source, same) == (3, "ward table", None)
    pd.DataFrame({"ward_no": [1, 2, 3], "fms_potholes": [1, 2, 0]}).to_csv(table, index=False)
    assert H.load_inputs(raw, table)[2] is False
    with pytest.raises(FileNotFoundError):
        H.load_inputs(tmp_path / "none.csv", tmp_path / "none2.csv")


def test_crossing_by_hand():
    kind, at = H.crossing([0, 0.2, 0.4], [-0.3, -0.1, 0.1])
    assert kind == "at" and at == pytest.approx(0.3)
    assert H.crossing([0, 0.5], [0.0, 1.0]) == ("never better", 0.0)
    assert H.crossing([0, 0.5], [-1.0, -0.1]) == ("does not cross", 0.5)
    assert H.crossing([0, 0.5], [-1.0, float("nan")])[0] == "unknown"
    with pytest.raises(ValueError):
        H.crossing([0.5, 0.0], [1, 2])


def test_first_share_without_a_win():
    t = pd.DataFrame(dict(layout="P2", baseline=["B1"] * 3 + ["B2"] * 3, share=[0.4, 0.0, 0.2] * 2, verdict=["LOSE", "WIN", "MIXED"] + ["WIN"] * 3))
    a, b = H.first_not_win(t, "layout", "share")
    assert (a["share"], a["verdict"]) == (0.2, "MIXED") and b["share"] is None


def test_lock_refuses_other_settings(tmp_path):
    lock = dict(seeds=(201, 202), base=R.default_cfg(), variants=[dict(params=[28 / 68])])
    path = tmp_path / "study" / "lock.json"
    assert H.write_or_check_lock(path, lock) is True and H.write_or_check_lock(path, lock) is False
    with pytest.raises(ValueError, match="base"):
        H.write_or_check_lock(path, dict(lock, base=R.default_cfg(d=0.5)))
    path.unlink()
    (path.parent / "runs").mkdir()
    (path.parent / "runs" / "x.csv").write_text("a\n")
    with pytest.raises(ValueError):
        H.write_or_check_lock(path, lock)


def test_seed_rules():
    assert len(C.SIM_SEEDS_NEW) == 20 and not set(C.SIM_SEEDS_NEW) & (set(C.SIM_SEEDS_TEST) | set(C.SIM_SEEDS_TUNE))
    H.check_seeds(C.SIM_SEEDS_NEW, False)
    H.check_seeds(C.SIM_SEEDS_TUNE, True)
    for seeds, trial in (((101,), False), ((101,), True), ((1,), False), ((201,), True)):
        with pytest.raises(ValueError):
            H.check_seeds(seeds, trial)


def test_fingerprint_ignores_windows_line_ends(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_bytes(b"x\n1\n")
    b.write_bytes(b"x\r\n1\r\n")
    assert H.fingerprint(a) == H.fingerprint(b)


@pytest.mark.skipif(not HAVE_RESULT, reason="run scripts/52_repeated_misses.py first")
def test_saved_result_52_follows_its_rule():
    s = json.loads((C.MISS_RESULTS / "summary_52.json").read_text())
    t = pd.read_csv(C.MISS_RESULTS / "compare_52.csv")
    assert s["problems"] == [] and s["seeds"] == list(C.SIM_SEEDS_NEW)
    assert len(t) == len(C.MISS_LAYOUTS) * len(C.MISS_SHARES) * len(E.BASELINES) * len(C.EVAL_METRICS)
    for (variant, base), g in t.groupby(["variant", "baseline"]):
        assert E.verdict({r.metric: (r.diff, r.low, r.high) for r in g.itertuples()}) == s["verdicts"][variant][base]

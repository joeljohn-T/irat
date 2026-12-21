import ast
import io
import math
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from irat import config as C
from irat import sim_map as M
from irat import sim_recheck as RC

ROOT = Path(__file__).resolve().parents[1]
NEEDED = [C.PROCESSED / "osm" / "road_pieces.csv.gz", C.PROCESSED / "sim" / "jitter_res9_sd5.csv.gz", C.FAIR_DIR / "wards_35.csv",
          C.FAIR_DIR / "hazard_37.csv", Path(C.FIX_MY_STREET)]
HAVE_DATA = all(p.exists() for p in NEEDED)


def test_cell_tables_road_km_and_majority_ward():
    pieces = pd.DataFrame({"cell_res9": ["a", "a", "a", "b"], "length_m": [100.0, 300.0, 50.0, 1000.0]})
    km, cw = RC.cell_tables(pieces, ["a", "b", "c"], [0, 1, 1, 2])
    assert km.tolist() == [0.45, 1.0, 0.0] and cw.tolist() == [1, 2, -1]
    with pytest.raises(ValueError):
        RC.cell_tables(pieces, ["a"], [0, 1, 1, 2])


def test_scaled_prior_keeps_the_mean_stays_inside_bounds_and_flat_gives_base():
    cw = np.array([0, 0, 1, 1, 2, 2, 3, -1])
    mask = cw >= 0
    p = RC.scaled_prior([1.0, 2.0, 4.0, 8.0], cw, 0.2, 0.02, 0.45, mask)
    assert p[mask].mean() == pytest.approx(0.2, abs=1e-6) and p[mask].min() >= 0.02 and p[mask].max() <= 0.45 and p[7] == 0.2
    assert p[0] < p[2] < p[6]
    flat = RC.scaled_prior([3.0, 3.0, 3.0, 3.0], cw, 0.2, 0.02, 0.45, mask)
    assert np.allclose(flat, 0.2)
    skew = RC.scaled_prior([0.0, 1.0, 1.0, 40.0], cw, 0.2, 0.02, 0.45, mask)
    assert skew.max() <= 0.45 and skew[mask].min() >= 0.02 and skew[mask].mean() == pytest.approx(0.2, abs=1e-3)
    with pytest.raises(ValueError):
        RC.scaled_prior([0.0, 0.0, 0.0, 1000.0], cw, 0.2, 0.02, 0.45, mask)
    with pytest.raises(ValueError):
        RC.scaled_prior([-1.0, 1, 1, 1], cw, 0.2, 0.02, 0.45, mask)
    with pytest.raises(ValueError):
        RC.scaled_prior([0.0, 0, 0, 0], cw, 0.2, 0.02, 0.45, mask)


def test_van_q_rules():
    lbar = np.array([200.0, 400.0, 0.0, 0.0])
    route = np.array([True, True, False, False])
    q = RC.van_q(lbar, route, np.array([2.0, 2.0, 2.0, 0.5]), 0.5, "bus_like")
    assert q[0] == pytest.approx(1 - math.exp(-0.5 * 0.2)) and q[1] == pytest.approx(1 - math.exp(-0.5 * 0.4))
    assert q[2] == pytest.approx(1 - math.exp(-0.5 * 0.3)) and q[3] == q[2]
    per = RC.van_q(lbar, route, np.array([2.0, 2.0, 2.0, 0.5]), 0.5, "per_km")
    assert per[0] == pytest.approx(1 - math.exp(-1.0)) and per[3] == pytest.approx(1 - math.exp(-0.25))
    with pytest.raises(ValueError):
        RC.van_q(lbar, route, np.ones(4), 0.5, "x")


def test_tiebreak_stays_below_one_and_prefers_the_right_cells():
    road = np.array([1.0, 2.0, 4.0])
    assert RC.tiebreak_for("road", road, None).max() < 1 and RC.tiebreak_for("road", road, None).argmax() == 2
    tb = RC.tiebreak_for("pred", road, np.array([5.0, 9.0, 1.0]))
    assert tb.max() < 1 and tb.argmax() == 1
    with pytest.raises(ValueError):
        RC.tiebreak_for("x", road, None)


def test_van_visits_k_per_day_oldest_first_and_only_road_cells():
    days, ncell = 6, 8
    n_pass = np.zeros((days, ncell), int)
    n_pass[:, 0] = 1
    road = np.array([1.0, 1, 1, 1, 1, 1, 1, 0.0])
    count = np.zeros((days, ncell), int)
    tb = np.linspace(0.8, 0.0, ncell)
    vp, vs, vis = RC.van_visits(1, n_pass, count, road, tb, np.zeros(ncell), 0.5, 2)
    assert (vp.sum(axis=1) == 2).all() and (vis >= 0).all() and vp[:, 7].sum() == 0
    assert vis[0].tolist() == [0, 1] and vis[1].tolist() == [2, 3]
    assert sorted(vis[:3].ravel().tolist()) == [0, 1, 2, 3, 4, 5] and vis[3].tolist() == [6, 1]
    assert (vs == 0).all()


def test_van_visits_zero_cells_fewer_road_cells_than_k_and_detection_needs_a_pothole():
    n_pass = np.zeros((3, 4), int)
    road = np.array([1.0, 1.0, 0.0, 0.0])
    vp, vs, vis = RC.van_visits(1, n_pass, np.zeros((3, 4), int), road, np.zeros(4), np.zeros(4), 0.9, 0)
    assert vp.sum() == 0 and vis.shape == (3, 0)
    vp, vs, vis = RC.van_visits(1, n_pass, np.zeros((3, 4), int), road, np.zeros(4), np.zeros(4), 0.9, 5)
    assert (vp.sum(axis=1) == 2).all() and vs.sum() == 0
    full = np.full((3, 4), 50)
    vp, vs, vis = RC.van_visits(1, n_pass, full, road, np.zeros(4), np.zeros(4), 0.9, 5)
    assert (vs[vp == 1] == 1).all()
    allfa = RC.van_visits(1, n_pass, np.zeros((3, 4), int), road, np.zeros(4), np.ones(4), 0.9, 5)
    assert (allfa[1][allfa[0] == 1] == 1).all()


def test_van_visits_break_ties_by_cell_order():
    n_pass = np.zeros((3, 6), int)
    vp, vs, vis = RC.van_visits(1, n_pass, np.zeros((3, 6), int), np.ones(6), np.zeros(6), np.zeros(6), 0.5, 2)
    assert vis.tolist() == [[0, 1], [2, 3], [4, 5]]


def test_van_visits_repeatable_and_a_bus_pass_resets_the_clock():
    n_pass = np.zeros((10, 4), int)
    n_pass[0:9, 0] = 1
    road = np.ones(4)
    a = RC.van_visits(3, n_pass, np.ones((10, 4), int), road, np.zeros(4), np.full(4, 0.3), 0.5, 1)
    b = RC.van_visits(3, n_pass, np.ones((10, 4), int), road, np.zeros(4), np.full(4, 0.3), 0.5, 1)
    assert all((x == y).all() for x, y in zip(a, b))
    assert 0 not in a[2][1:9].ravel().tolist()


def test_open_complaints_open_until_repair_and_never_negative():
    cday = np.array([2, -1, 5])
    repair = np.array([6, 9, 5 + 1])
    cell = np.array([0, 1, 0])
    o = RC.open_complaints(cday, repair, cell, 10, 2)
    assert o[:, 0].tolist() == [0, 0, 1, 1, 1, 2, 0, 0, 0, 0] and o[:, 1].sum() == 0 and o.min() == 0
    late = RC.open_complaints(np.array([8]), np.array([400]), np.array([0]), 10, 1)
    assert late[:, 0].tolist() == [0] * 8 + [1, 1]


def test_posterior_matches_phase4_map_with_one_sensor_flat_prior_and_adds_extra():
    rng = np.random.default_rng(0)
    n_pass = rng.integers(0, 6, size=(30, 7))
    n_seen = np.minimum(n_pass, rng.integers(0, 3, size=(30, 7)))
    q = rng.uniform(0.02, 0.3, 7)
    ref = M.map_posterior(n_pass, n_seen, q, 0.4, 0.2, 0.001, 100.0)
    got = RC.posterior([(n_pass, n_seen, q)], 0.4, np.full(7, 0.2), 0.001, 100.0)
    assert np.allclose(ref, got)
    extra = np.zeros((30, 7), np.float32)
    extra[:, 3] = math.log(20)
    more = RC.posterior([(n_pass, n_seen, q)], 0.4, np.full(7, 0.2), 0.001, 100.0, extra)
    assert (more[:, 3] >= got[:, 3]).all() and (more[:, 3] > got[:, 3]).any() and np.allclose(np.delete(more, 3, axis=1), np.delete(got, 3, axis=1))
    assert more.max() <= 100 / 101 + 1e-6


def test_posterior_two_sensors_equal_two_updates_and_prior_matters_and_errors():
    n1, s1 = np.array([[2, 1]]), np.array([[1, 0]])
    n2, s2 = np.array([[1, 1]]), np.array([[1, 0]])
    q1, q2 = np.array([0.1, 0.1]), np.array([0.2, 0.2])
    both = RC.posterior([(n1, s1, q1), (n2, s2, q2)], 0.4, np.array([0.2, 0.2]), 0.001, 1e6)[0]
    L = math.log(0.25) + math.log(0.4 / 0.1) + math.log(0.6 / 0.9) + math.log(0.4 / 0.2)
    assert both[0] == pytest.approx(1 / (1 + math.exp(-L)), rel=1e-5)
    hi = RC.posterior([(n1, s1, q1)], 0.4, np.array([0.4, 0.2]), 0.001, 100.0)[0]
    lo = RC.posterior([(n1, s1, q1)], 0.4, np.array([0.1, 0.2]), 0.001, 100.0)[0]
    assert hi[0] > lo[0]
    with pytest.raises(ValueError):
        RC.posterior([(n1, s1, q1)], 0.4, np.array([0.0, 0.2]), 0.001, 100.0)
    with pytest.raises(ValueError):
        RC.posterior([(n1, s1, q1)], 1.0, np.array([0.2, 0.2]), 0.001, 100.0)


def test_known_delay_flag_while_standing_only():
    flags = np.zeros((10, 2), bool)
    flags[3:6, 0] = True
    flags[8, 1] = True
    appear = np.array([0, 4, 6, 2, 9])
    repair = np.array([3, 9, 9, 9, 20])
    cell = np.array([0, 0, 0, 1, 1])
    known, delay = RC.known_delay(flags, appear, repair, cell)
    assert known.tolist() == [False, True, False, True, False] and delay.tolist() == [-1, 0, -1, 6, -1]


def test_ward_rows_counts_and_median_and_empty_ward():
    known = np.array([True, False, True, True])
    delay = np.array([4, -1, 0, 10])
    w = RC.ward_rows(known, delay, np.array([0, 0, 2, 2]), np.array([True, True, False, True]), 3)
    assert w["potholes"].tolist() == [2, 0, 2] and w["known"].tolist() == [1, 0, 2]
    assert w["potholes_on_route"].tolist() == [2, 0, 1] and w["known_on_route"].tolist() == [1, 0, 1]
    assert w["delay_median"].iloc[0] == 4 and np.isnan(w["delay_median"].iloc[1]) and w["delay_median"].iloc[2] == 5


def test_spec_and_constants():
    assert set(RC.SPEC) == {"F0", "F1", "F2", "F3", "F4"} and C.FAIR_MODES == ("C0", "F0", "F1", "F2", "F3", "F4")
    assert not RC.SPEC["F0"]["van"] and RC.SPEC["F1"]["van"] and RC.SPEC["F1"]["prior"] == "flat" and RC.SPEC["F2"]["prior"] == "pred"
    assert RC.SPEC["F3"]["fusion"] and not RC.SPEC["F3"]["van"] and all(RC.SPEC["F4"][k] for k in ("van", "fusion")) and RC.SPEC["F4"]["order"] == "pred"
    assert C.RECHECK_CELLS_PER_DAY == 20 and C.COMPLAINT_LR == 20.0 and C.FAIR_PRIOR_MAX < 0.5 <= 1 and C.FAIR_PRIOR_MIN < C.MAP_PRIOR < C.FAIR_PRIOR_MAX


@pytest.fixture(scope="module")
def world():
    from irat import sim_complaints as SC
    from irat import sim_passes as P
    tab = pd.read_csv(C.FAIR_DIR / "wards_35.csv")
    hz = pd.read_csv(C.FAIR_DIR / "hazard_37.csv")
    inp = SC.load_inputs()
    order, idx = SC.ward_index(tab["ward_no"], inp["pieces"])
    tab = tab.set_index("ward_no").loc[order.to_numpy()].reset_index()
    hz = hz.set_index("ward_no").loc[order.to_numpy()]
    cov = P.load_coverage(9, 5.0, inp["pieces"], C.PROCESSED / "sim")
    hazard = {m: hz[f"h_{m}"].to_numpy() for m in C.FAIR_PLACEMENTS}
    ctx = RC.make_context(inp, cov, order, idx, hazard, tab[C.FAIR_PRED_COLUMN].to_numpy(), 0.5)
    return ctx, RC.prepare(1, "P2", ctx)


@pytest.mark.skipif(not HAVE_DATA, reason="simulation inputs missing")
def test_modes_switched_off_equal_f0_and_fusion_only_adds_flags(world):
    ctx, st = world
    f0 = RC.evaluate(st, "F0", ctx)["flags"]
    assert (RC.evaluate(st, "F1", ctx, k=0)["flags"] == f0).all()
    assert (RC.evaluate(st, "F2", ctx, k=0, flat_prior=True)["flags"] == f0).all()
    f3 = RC.evaluate(st, "F3", ctx)
    assert (f3["flags"] >= f0).all() and f3["visited"] is None
    f1 = RC.evaluate(st, "F1", ctx)
    assert f1["visited"].shape == (C.SIM_DAYS, C.RECHECK_CELLS_PER_DAY) and (f1["visited"] >= 0).all()
    assert ctx["road_cell"][f1["visited"]].all()


@pytest.mark.skipif(not HAVE_DATA, reason="simulation inputs missing")
def test_score_c0_and_f0_columns_and_potholes_equal_across_modes(world):
    ctx, st = world
    wc, cc = RC.score(st, None, ctx, "C0")
    e = RC.evaluate(st, "F0", ctx)
    wf, cf = RC.score(st, e["flags"], ctx, "F0")
    assert (wc["potholes"] == wf["potholes"]).all() and cc["potholes"] == cf["potholes"] == len(st["appear"])
    assert cc["known"] == int((st["cday"] >= 0).sum()) and cc["fa_cell_days"] == 0
    assert (wf["known"] <= wf["potholes"]).all() and cf["fa_cell_days"] > 0 and cf["visits"] == 0


@pytest.mark.skipif(not HAVE_DATA, reason="simulation inputs missing")
def test_prepare_is_repeatable_and_does_not_change_the_truth(world):
    ctx, st = world
    again = RC.prepare(1, "P2", ctx)
    assert (again["appear"] == st["appear"]).all() and (again["cday"] == st["cday"]).all() and (again["ps"]["n_pass"] == st["ps"]["n_pass"]).all()
    assert (st["cday"] < 0).sum() > 0.9 * len(st["cday"])


def test_script_uses_tuning_seeds_only_and_new_files_have_no_comments_or_docstrings():
    src = (ROOT / "scripts" / "38_fairness_tune.py").read_text()
    assert "C.SIM_SEEDS_TUNE" in src and "for seed in C.SIM_SEEDS_TEST" not in src and "seeds = list(C.SIM_SEEDS_TEST)" not in src
    for p in (ROOT / "irat" / "sim_recheck.py", ROOT / "scripts" / "38_fairness_tune.py", Path(__file__)):
        text = p.read_text()
        assert tokenize.COMMENT not in [t.type for t in tokenize.generate_tokens(io.StringIO(text).readline)]
        assert not [n for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(n)]

import ast
import importlib.util
import io
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from irat import config as C
from irat import sim_complaints as SC

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sim37", ROOT / "scripts" / "37_sim_complaints.py")
s37 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s37)

HAVE_DATA = (C.PROCESSED / "osm" / "road_pieces.csv.gz").exists() and Path(C.FIX_MY_STREET).exists()


def test_days_standing_clips_to_the_year_and_never_negative():
    m = SC.days_standing([0, 10, 360, 5], [3, 400, 700, 5], 365)
    assert m.tolist() == [3, 355, 5, 0]


def test_expected_by_ward_matches_the_formula_and_edge_hazards():
    ward = np.array([0, 0, 1, 1, 1])
    m = np.array([10, 20, 5, 5, 0])
    e = SC.expected_by_ward(ward, m, np.array([0.1, 0.0]), 2, 1)
    assert e[0] == pytest.approx((1 - 0.9 ** 10) + (1 - 0.9 ** 20)) and e[1] == 0.0
    full = SC.expected_by_ward(ward, m, np.array([1.0, 1.0]), 2, 1)
    assert full.tolist() == [2.0, 2.0]
    assert SC.expected_by_ward(ward, m, np.array([0.1, 0.1]), 2, 2)[0] == pytest.approx(e[0] / 2)


def test_solve_hazard_hits_the_target_zero_target_and_unreachable_ward():
    ward = np.array([0] * 100 + [1] * 50 + [3] * 10)
    m = np.full(len(ward), 30)
    target = np.array([20.0, 5.0, 0.0, 50.0])
    h, exp, cap, matched = SC.solve_hazard(ward, m, target, 4, 1)
    assert exp[0] == pytest.approx(20.0, rel=1e-6) and exp[1] == pytest.approx(5.0, rel=1e-6)
    assert h[2] == 0.0 and exp[2] == 0.0 and matched[2]
    assert h[3] == 1.0 and not matched[3] and cap[3] == pytest.approx(10.0)
    assert matched[:3].all()


def test_solve_hazard_ward_without_potholes_and_with_complaints_is_unmatched_not_nan():
    h, exp, cap, matched = SC.solve_hazard(np.array([0, 0]), np.array([5, 5]), np.array([1.0, 3.0]), 2, 1)
    assert h[1] == 1.0 and exp[1] == 0.0 and not matched[1] and np.isfinite(h).all()


def test_complaint_days_extreme_hazards_and_window():
    appear = np.array([0, 5, 10, 300])
    repair = np.array([40, 8, 11, 900])
    ward = np.zeros(4, int)
    always = SC.complaint_days(1, appear, repair, ward, np.array([1.0]))
    assert always.tolist() == [0, 5, 10, 300]
    never = SC.complaint_days(1, appear, repair, ward, np.array([0.0]))
    assert (never == -1).all()
    late = SC.complaint_days(1, np.array([364]), np.array([900]), np.zeros(1, int), np.array([1.0]))
    assert late.tolist() == [364]
    outside = SC.complaint_days(1, np.array([0]), np.array([900]), np.zeros(1, int), np.array([1e-12]), days=365)
    assert outside.tolist() == [-1]


def test_complaint_days_never_after_repair_never_before_appearance_and_geometric_mean():
    rng = np.random.default_rng(0)
    n = 200000
    appear = rng.integers(0, 300, n)
    repair = appear + rng.integers(1, 200, n)
    ward = np.zeros(n, int)
    c = SC.complaint_days(5, appear, repair, ward, np.array([0.02]))
    got = c >= 0
    assert (c[got] >= appear[got]).all() and (c[got] < np.minimum(repair, 365)[got]).all()
    m = SC.days_standing(appear, repair, 365)
    assert got.mean() == pytest.approx((1 - 0.98 ** m).mean(), abs=0.004)
    wait = (c - appear)[got]
    one = np.full(n, 0)
    free = SC.complaint_days(5, one, np.full(n, 10 ** 6), ward, np.array([0.02]), days=10 ** 6)
    assert (free - one).mean() + 1 == pytest.approx(1 / 0.02, rel=0.02)
    assert wait.min() >= 0


def test_complaint_days_use_their_own_stream_and_are_repeatable():
    a = np.arange(50)
    r = a + 100
    w = np.zeros(50, int)
    x = SC.complaint_days(3, a, r, w, np.array([0.05]))
    assert (x == SC.complaint_days(3, a, r, w, np.array([0.05]))).all()
    assert not (x == SC.complaint_days(4, a, r, w, np.array([0.05]))).all()
    assert SC.STREAM not in (20,) and SC.STREAM == 37


def test_counts_and_known_share_by_ward_with_an_empty_ward():
    ward = np.array([0, 0, 0, 2])
    cday = np.array([4, -1, 7, -1])
    assert SC.counts_by_ward(cday, ward, 3).tolist() == [2, 0, 0]
    share, n = SC.known_share_by_ward(cday, ward, 3)
    assert share[0] == pytest.approx(2 / 3) and np.isnan(share[1]) and share[2] == 0.0 and n.tolist() == [3, 0, 1]


def test_target_per_year_mean_dup_share_and_bad_input():
    t = pd.DataFrame({f"citizen_{y}": [10, 0] for y in C.FAIR_COMPLAINT_YEARS})
    t.loc[0, "citizen_2024"] = 20
    assert SC.target_per_year(t).tolist() == [12.0, 0.0]
    assert SC.target_per_year(t, dup_share=0.5).tolist() == [6.0, 0.0]
    with pytest.raises(ValueError):
        SC.target_per_year(t, dup_share=0.0)
    with pytest.raises(ValueError):
        SC.target_per_year(t, dup_share=1.5)


def test_ward_index_order_and_unknown_ward():
    pieces = pd.DataFrame({"ward_no": [5, 3, 5, 9]})
    order, idx = SC.ward_index([9, 3, 5], pieces)
    assert order.tolist() == [3, 5, 9] and idx.tolist() == [1, 0, 1, 2]
    with pytest.raises(ValueError):
        SC.ward_index([3, 5], pieces)


def test_constants():
    assert C.FAIR_PLACEMENTS == ("P2", "P1")
    assert C.FAIR_COMPLAINT_YEARS == tuple(range(C.COMPLAINT_YEARS[0], C.COMPLAINT_YEARS[1] + 1))
    assert C.COMPLAINT_DUP_SHARE == 1.0 and C.COMPLAINT_CALIB_TOL == 0.10 and 0.5 in C.COMPLAINT_DUP_SWEEP
    assert set(C.SIM_SEEDS_TUNE).isdisjoint(C.SIM_SEEDS_TEST)


@pytest.mark.skipif(not HAVE_DATA, reason="road pieces or Fix My Street file missing")
def test_truth_has_the_same_potholes_in_both_placements_and_complaints_leave_it_alone():
    inp = SC.load_inputs()
    a = SC.truth_for(1, "P2", inp)
    b = SC.truth_for(1, "P1", inp)
    assert len(a) == len(b) and (a["appear_day"] == b["appear_day"]).all() and (a["repair_day"] == b["repair_day"]).all()
    assert not (a["piece_idx"] == b["piece_idx"]).all()
    again = SC.truth_for(1, "P2", inp)
    wards = np.sort(inp["pieces"]["ward_no"].unique())
    _, idx = SC.ward_index(wards, inp["pieces"])
    SC.complaint_days(1, a["appear_day"].to_numpy(), a["repair_day"].to_numpy(), idx[a["piece_idx"].to_numpy()], np.full(len(wards), 0.001))
    assert (again["piece_idx"] == a["piece_idx"]).all()


@pytest.mark.skipif(not HAVE_DATA, reason="road pieces or Fix My Street file missing")
def test_pieces_only_use_the_198_wards_and_p1_skips_wards_without_fms_potholes():
    inp = SC.load_inputs()
    wards = np.sort(inp["pieces"]["ward_no"].unique())
    assert len(wards) == 198
    probs = SC.piece_probs(inp, "P1")
    by_ward = pd.Series(probs).groupby(inp["pieces"]["ward_no"].to_numpy()).sum()
    empty = [w for w in wards if w not in inp["counts"].index or inp["counts"].get(w, 0) == 0]
    assert len(empty) >= 1 and (by_ward.reindex(empty).fillna(0) == 0).all()
    assert probs.sum() == pytest.approx(1.0)


def test_script_uses_tuning_seeds_only_and_no_comments_or_docstrings():
    src = (ROOT / "scripts" / "37_sim_complaints.py").read_text()
    assert "SIM_SEEDS_TEST" in src and "SIM_SEEDS_TUNE" in src and "SIM_SEEDS_TEST)" in src
    assert "for s in C.SIM_SEEDS_TEST" not in src and "seeds = tuple(C.SIM_SEEDS_TUNE)" in src
    for p in (ROOT / "irat" / "sim_complaints.py", ROOT / "scripts" / "37_sim_complaints.py", Path(__file__)):
        text = p.read_text()
        assert tokenize.COMMENT not in [t.type for t in tokenize.generate_tokens(io.StringIO(text).readline)]
        assert not [n for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(n)]

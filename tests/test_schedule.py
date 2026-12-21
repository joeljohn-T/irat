import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sched33", ROOT / "scripts" / "33_schedule.py")
s33 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s33)
from irat import config as C
from irat import schedule as S


def test_to_int_scores_and_costs():
    assert list(S.to_int_scores([0.2504, 1.0])) == [250, 1000]
    assert list(S.to_int_costs([2.82, 100.0, 100.0000000001])) == [3, 100, 100]


def test_budget_from_share():
    assert S.budget_from_share(1000, 0.25) == 250
    assert S.budget_from_share(999, 0.25) == 249
    assert S.budget_from_share(0, 0.25) == 0


def test_ranked_list_skips_and_continues():
    score = np.array([100, 90, 80, 70])
    cost = np.array([6, 6, 3, 3])
    sel = S.ranked_list(score, cost, np.arange(4), budget=10, cap=10)
    assert list(sel) == [True, False, True, False]


def test_ranked_list_crew_cap_and_tie_break_by_id():
    score = np.array([5, 5, 5, 5])
    cost = np.array([1, 1, 1, 1])
    sel = S.ranked_list(score, cost, np.array([40, 10, 30, 20]), budget=100, cap=2)
    assert list(sel) == [False, True, False, True]


def test_greedy_ratio_prefers_cheap():
    score = np.array([100, 60, 50])
    cost = np.array([100, 10, 10])
    sel = S.greedy_ratio(score, cost, np.arange(3), budget=100, cap=10)
    assert list(sel) == [False, True, True]


def test_greedy_zero_cost_guard():
    sel = S.greedy_ratio(np.array([5, 4]), np.array([0, 3]), np.arange(2), budget=3, cap=5)
    assert sel[1]


def test_empty_and_zero_limits():
    e = np.array([], dtype=int)
    assert len(S.ranked_list(e, e, e, 10, 10)) == 0
    sel, info = S.cpsat_solve(e, e, 10, 10)
    assert len(sel) == 0 and info["status"] == "EMPTY"
    sel, info = S.cpsat_solve(np.array([5]), np.array([3]), 0, 5)
    assert not sel.any() and info["status"] == "EMPTY"
    assert not S.ranked_list(np.array([5]), np.array([3]), np.arange(1), 0, 5).any()


def test_cpsat_matches_brute_force_on_15_items():
    rng = np.random.default_rng(7)
    for trial in range(4):
        n = 15
        score = rng.integers(100, 1000, n)
        cost = rng.integers(10, 100, n)
        budget = int(cost.sum() * 0.35)
        cap = 5
        best, _ = S.brute_force_best(score, cost, budget, cap)
        sel, info = S.cpsat_solve(score, cost, budget, cap, time_s=20, workers=1)
        assert info["status"] == "OPTIMAL" and info["gap"] == 0.0
        assert int(score[sel].sum()) == best
        assert cost[sel].sum() <= budget and sel.sum() <= cap


def test_cpsat_never_worse_than_its_hint():
    rng = np.random.default_rng(3)
    score = rng.integers(100, 1000, 40)
    cost = rng.integers(10, 100, 40)
    budget, cap = int(cost.sum() * 0.3), 8
    hint = S.ranked_list(score, cost, np.arange(40), budget, cap)
    sel, _ = S.cpsat_solve(score, cost, budget, cap, hint=hint, time_s=10, workers=1)
    assert score[sel].sum() >= score[hint].sum()


def test_greedy_and_ranked_never_beat_optimum():
    rng = np.random.default_rng(11)
    score = rng.integers(100, 1000, 14)
    cost = rng.integers(10, 100, 14)
    budget, cap = int(cost.sum() * 0.4), 6
    best, _ = S.brute_force_best(score, cost, budget, cap)
    for f in (S.ranked_list, S.greedy_ratio):
        sel = f(score, cost, np.arange(14), budget, cap)
        assert score[sel].sum() <= best and cost[sel].sum() <= budget and sel.sum() <= cap


def test_binding():
    cost = np.array([5, 5, 5, 5])
    assert S.binding(np.array([1, 1, 0, 0], bool), cost, 100, 2) == "crew"
    assert S.binding(np.array([1, 1, 0, 0], bool), cost, 12, 10) == "budget"
    assert S.binding(np.array([1, 1, 1, 1], bool), cost, 100, 10) == "all taken"
    assert S.binding(np.array([1, 1, 0, 0], bool), cost, 11, 2) == "crew+budget"


def test_outcome():
    sel = np.array([True, False, True, False])
    o = S.outcome(sel, np.array([10, 20, 30, 40]), np.array([1, 2, 3, 4]), np.array([40, 150, 100, 75]), np.array([1, 1, 2, 3]),
                  np.array(["A", "A", "B", "B"]), np.array([0.25, 1.0, 0.75, 0.5]))
    assert o["repaired"] == 2 and o["total_score"] == 40 and o["spent"] == 4 and o["deep_repaired"] == 1
    assert o["mean_severity"] == pytest.approx(0.5) and o["wards_with_repair"] == 2
    assert o["zone_share"] == {"A": 0.5, "B": 0.5}


def test_outcome_nothing_selected():
    o = S.outcome(np.zeros(2, bool), np.array([1, 2]), np.array([1, 2]), np.array([40, 40]), np.array([1, 2]), np.array(["A", "A"]), np.array([0.25, 0.25]))
    assert o["repaired"] == 0 and np.isnan(o["mean_severity"]) and o["wards_with_repair"] == 0


def test_exit_verdict():
    assert S.exit_verdict(106, 100, 10, 10, 0.05) == "OR-TOOLS WORTH IT"
    assert S.exit_verdict(106, 100, 9, 10, 0.05) == "TRADE-OFF"
    assert S.exit_verdict(104, 100, 20, 10, 0.05) == "RANKED LIST IS ENOUGH"
    assert S.exit_verdict(105, 100, 10, 10, 0.05) == "OR-TOOLS WORTH IT"
    assert S.exit_verdict(5, 0, 1, 1, 0.05) == "NOT COMPUTED"


def test_lock_matches(tmp_path):
    lock = dict(severity=s33.as_json(C.TIER4_SEVERITY_VALUE), road=s33.as_json(C.TIER4_ROAD_VALUE), ahp_pairwise=s33.as_json(C.AHP_PAIRWISE),
                ahp_weights=s33.as_json(C.AHP_WEIGHTS), fuzzy_spread=C.FUZZY_SPREAD, top_k=C.TOP_K, seeds=list(C.CONF_SEEDS), potholes_31b_sha256="abc")
    assert s33.lock_matches(lock, "abc") == []
    assert s33.lock_matches(lock, "xyz") == ["potholes_31b_sha256"]
    lock["fuzzy_spread"] = 2.0
    assert "fuzzy_spread" in s33.lock_matches(lock, "abc")


def test_scores_for_and_run_all_on_small_input():
    import pandas as pd
    n = 60
    rng = np.random.default_rng(5)
    p = pd.DataFrame({"fms_row": np.arange(n), "S": rng.choice([0.25, 0.5, 0.75, 1.0], n), "T": rng.choice([0.33, 0.67, 1.0], n),
                      "R": np.where(rng.random(n) < 0.2, np.nan, rng.random(n)), "repair_mm": rng.choice([40, 75, 100, 150], n),
                      "ward_no": rng.integers(1, 6, n), "zone": rng.choice(["A", "B"], n)})
    for sd in C.CONF_SEEDS:
        p[f"conf_s{sd:02d}"] = rng.uniform(0.35, 0.85, n)
    sc = s33.scores_for(p, 1)
    assert set(sc) == {"crisp", "chang", "buckley", "topsis", "harm"} and np.isnan(sc["harm"]).sum() == p["R"].isna().sum()
    cost = rng.integers(50, 500, n)
    si = S.to_int_scores(sc["crisp"])
    budget, cap = int(cost.sum() * 0.3), 10
    sels, info = s33.run_all(p, si, cost, budget, cap, time_s=10)
    totals = {k: int(si[v].sum()) for k, v in sels.items()}
    assert totals["OR-Tools CP-SAT"] >= max(totals["ranked list"], totals["greedy per rupee"])
    assert all(cost[v].sum() <= budget and v.sum() <= cap for v in sels.values())


def test_constants():
    assert C.BUDGET_CENTRAL in C.BUDGET_SHARES and C.CREW_CENTRAL in C.CREW_CAPACITY
    assert C.OR_MIN_GAIN == 0.05 and C.OR_GREEDY_GAIN == 0.01 and C.CPSAT_TIME_S == 120 and C.DEEP_REPAIR_MM == (100, 150)

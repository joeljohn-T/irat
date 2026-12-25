import ast
import io
import math
import sys
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from irat import config as C
from irat import fair_baselines as F
from irat import real_rates as Q
from irat import sim_map as M


def test_factors_by_hand():
    seen, silent = Q.pass_factors(np.array([0.5]), 0.6)
    assert seen[0] == pytest.approx((1 - 0.4 * 0.5) / 0.5) and silent[0] == pytest.approx(0.4)


def test_factors_match_counted_passes():
    rng = np.random.default_rng(0)
    n, q, d = 400_000, 0.79, 0.62
    alarm = rng.random(n) < q
    seen_with, seen_without = (rng.random(n) < d) | alarm, rng.random(n) < q
    seen, silent = Q.pass_factors(np.array([q]), d)
    assert seen_with.mean() / seen_without.mean() == pytest.approx(seen[0], abs=0.01)
    assert (1 - seen_with.mean()) / (1 - seen_without.mean()) == pytest.approx(silent[0], abs=0.02)


@pytest.mark.parametrize("q", [0.001, 0.1, 0.5, 0.8, 0.99, 1.0])
def test_a_report_never_lowers_the_odds(q):
    seen, silent = Q.pass_factors(np.array([q]), 0.62)
    assert seen[0] > 1 > silent[0]


def test_present_formula_turns_round():
    one, none = np.ones((1, 1), int), np.zeros((1, 1), int)
    old = [M.map_posterior(one, s, np.array([0.8]), 0.62, 0.2, 0.001, 100.0)[0, 0] for s in (one, none)]
    new = [Q.map_posterior_fixed(one, s, np.array([0.8]), 0.62, 0.2, 100.0)[0, 0] for s in (one, none)]
    assert old[0] < 0.2 < old[1] and new[1] < 0.2 < new[0]


def test_formulas_agree_without_false_alarms():
    rng = np.random.default_rng(1)
    n = rng.integers(0, 4, (30, 5))
    s = rng.binomial(n, 0.3)
    q = np.full(5, 0.001)
    assert np.allclose(M.map_posterior(n, s, q, 0.5, 0.2, 0.001, 100.0), Q.map_posterior_fixed(n, s, q, 0.5, 0.2, 100.0), atol=0.002)


def test_posterior_by_hand_and_ceiling():
    p = Q.map_posterior_fixed(np.array([[2]]), np.array([[1]]), np.array([0.5]), 0.6, 0.2, 100.0)[0, 0]
    odds = 0.25 * 1.6 * 0.4
    assert p == pytest.approx(odds / (1 + odds), abs=1e-6)
    top = Q.map_posterior_fixed(np.full((9, 1), 50), np.full((9, 1), 50), np.array([0.1]), 0.6, 0.2, 100.0)[-1, 0]
    assert top == pytest.approx(100 / 101) and top >= max(C.RATE_MAP_GRID)


@pytest.mark.parametrize("bad", [0.0, 1.0, 1.24])
def test_impossible_hit_rate(bad):
    with pytest.raises(ValueError):
        Q.pass_factors(np.array([0.5]), bad)


@pytest.mark.parametrize("share", C.RATE_FIXED_SHARES)
def test_average_alarm_rate_is_kept(share):
    km = np.full(200_000, 0.3)
    rate, spots = Q.alarm_rates(1, km, 6.7, share, 0.62)
    mean = (1 - share) * 6.7 + spots.sum() * 0.62 / km.sum()
    assert mean == pytest.approx(6.7, rel=0.01)
    k = int(spots.max())
    if share:
        got = 1 - math.exp(-rate[spots.argmax()] * 0.3)
        assert got == pytest.approx(1 - (1 - 0.62) ** k * math.exp(-(1 - share) * 6.7 * 0.3))
    else:
        assert k == 0 and np.allclose(rate, 6.7)


def test_alarm_rates_edges():
    rate, spots = Q.alarm_rates(1, np.array([0.0, 0.2]), 6.7, 1.0, 0.62)
    assert spots[0] == 0 and np.isfinite(rate).all()
    assert (Q.alarm_rates(3, np.full(50, 0.3), 6.7, 0.5, 0.62)[1] == Q.alarm_rates(3, np.full(50, 0.3), 6.7, 0.5, 0.62)[1]).all()
    with pytest.raises(ValueError):
        Q.alarm_rates(1, np.ones(2), 6.7, 1.2, 0.62)
    with pytest.raises(ValueError):
        Q.alarm_rates(1, np.ones(2), 6.7, 0.5, 1.0)


def curves(rows):
    return pd.DataFrame([dict(param=p, false_share=a, found_share=b, detect_route_never=n, grid_order=i) for i, (p, a, b, n) in enumerate(rows)])


def test_pick():
    c = curves([("a", 0.12, 0.9, 0.0), ("b", 0.10, 0.6, 0.2), ("c", 0.05, 0.6, 0.1), ("d", 0.01, 0.3, 0.5)])
    assert Q.pick(c, 0.10)["param"] == "c" and Q.pick(c, 0.2)["param"] == "a" and Q.pick(c, 0.02)["param"] == "d"
    none = Q.pick(c, 0.001)
    assert none["param"] is None and none["status"] == Q.OVER and none["lowest_false_share"] == 0.01
    with pytest.raises(ValueError):
        Q.pick(c.iloc[:0], 0.1)


@pytest.mark.parametrize("args,want", [((0.10, 0.5, 0.1), True), ((0.11, 0.5, 0.1), True), ((0.111, 0.9, 0.1), False), ((0.1, 0.49, 0.1), False), ((0.1, 0.5, 0.0), False), ((math.nan, 0.5, 0.1), False)])
def test_useful(args, want):
    assert Q.useful(*args) is want


@pytest.mark.parametrize("seeds,stage", [([1], "test"), ([241], "tune"), ([241], "trial"), ([221], "test"), ([101], "tune"), ([201], "test"), ([], "test"), ([1], "other")])
def test_wrong_seeds(seeds, stage):
    with pytest.raises(ValueError):
        Q.check_seeds(seeds, stage)


def test_seeds_are_new():
    Q.check_seeds(C.RATE_SEEDS, "test")
    assert not set(C.RATE_SEEDS) & (set(Q.SPENT) | set(C.SIM_SEEDS_TUNE)) and len(set(C.RATE_SEEDS)) == 20


def test_rates_match_script_59():
    path = C.RESULTS / "phase8_59_ordinary_roads" / "rates_59.csv"
    if not path.exists():
        pytest.skip("no script 59 results here")
    t = pd.read_csv(path)
    t = t[t["table"] == "windows"].set_index(["setting", "rate"])
    hit, alarm, never = "hit rate, sure", "false alarms per km", "sure potholes with no box at all"
    assert C.RATE_PAIRS["main"] == pytest.approx((t.loc[("setting 1", hit), "value"], t.loc[("setting 1", alarm), "value"]))
    assert C.RATE_PAIRS["low"][1] == pytest.approx(t.loc[("setting 1", alarm), "low"])
    assert C.RATE_PAIRS["merged"] == pytest.approx((t.loc[("setting 2", hit), "value"], t.loc[("setting 2", alarm), "value"]))
    assert C.RATE_HIDDEN == pytest.approx(t.loc[("setting 1", never), "value"])
    b = C.RATE_BELIEFS
    assert (b["alarms_low"]["map_fa"], b["alarms_high"]["map_fa"]) == pytest.approx(tuple(t.loc[("setting 1", alarm), ["low", "high"]]))
    assert (b["hits_low"]["map_d"], b["hits_high"]["map_d"]) == pytest.approx(tuple(t.loc[("setting 1", hit), ["low", "high"]]))


def test_cases_and_grids():
    names = [c["name"] for c in Q.cases()]
    assert len(names) == len(set(names)) == 17 and len(Q.test_worlds()) == 11 and len(Q.tuning_worlds()) == 9
    assert {c["tuned"] for c in Q.cases()} <= {w["name"] for w in Q.tuning_worlds()}
    assert set(F.share_grid()) <= set(Q.share_grid()) <= set(Q.fine_grid()) and set(F.fine_grid()) <= set(Q.fine_grid())


def test_limit_table():
    rows = []
    for w in Q.limit_worlds() + Q.tuning_worlds():
        for m in ("map_fixed", "share_fine"):
            rows.append(dict(world=w["name"], method=m, param="a", false_share=0.02 + w["share"], found_share=0.6, detect_route_never=0.1, grid_order=0))
    t = Q.limit_table(pd.DataFrame(rows))
    assert len(t) == 3 * 7 * 3 * 2
    one = t[(t["pair"] == "main") & (t["budget"] == 0.1) & (t["method"] == "map_fixed")].set_index("fixed_share")["reaches_bar"]
    assert one.loc[[0.0, 0.05]].all() and not one.loc[[0.1, 0.5, 1.0]].any()


def small_table(seeds, shift):
    rows = []
    for m, extra in (("map_fixed", 0.0), ("share", shift), ("share_fine", shift)):
        for s in seeds:
            j = 0.001 * (s % 3)
            rows.append(dict(case="main_fixed0", budget=0.1, seed=s, method=m, fa_cell_days=1000 + s, detect_route_never=0.2 + extra + j, repair_never=0.3 + 2 * j * (extra == 0), unflagged_share=0.4 - j * (extra > 0)))
    return pd.DataFrame(rows)


def test_compare_and_claim(monkeypatch):
    case = [dict(name="main_fixed0", tuned="x", belief={}, methods=["map_fixed", "share", "share_fine"])]
    monkeypatch.setattr(Q, "cases", lambda: case)
    ok, no = dict(param="1", status=Q.REACHED), dict(param=None, status=Q.OVER, lowest_false_share=0.3)
    picks = {"x": {"0.1": dict(map_fixed=ok, share=ok, share_fine=ok)}}
    c = Q.compare_table(small_table(range(241, 251), 0.2), picks)
    assert set(c["verdict"]) == {"WIN"} and Q.claims(c) == {"main_fixed0 at 0.1": True}
    c = Q.compare_table(small_table(range(241, 251), 0.01), picks)
    assert set(c["verdict"]) == {"TIE"} and not any(Q.claims(c).values())
    for a, b, want in ((no, ok, "MAP CANNOT REACH"), (ok, no, "BASELINE CANNOT REACH"), (no, no, "NEITHER REACHES")):
        c = Q.compare_table(small_table(range(241, 251), 0.2), {"x": {"0.1": dict(map_fixed=a, share=b, share_fine=b)}})
        assert set(c["verdict"]) == {want} and not any(Q.claims(c).values())


def fake_year(flags, count, seeable):
    y = Q.RealYear.__new__(Q.RealYear)
    y.seed, y.count, y.count_cov, y.route_cell = 1, count, seeable, np.array([True, True, False])
    y.appear, y.repair, y.cell_idx, y.on_route = np.array([1]), np.array([3]), np.array([0]), np.array([True])
    y.cell_days, y.empty = 2 * len(count), int((count[:, :2] == 0).sum())
    return y.score_flags(flags)


def test_shares_by_hand():
    count = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0], [0, 0, 5]])
    flags = np.array([[1, 0, 1], [0, 1, 1], [1, 0, 1], [0, 0, 1]], bool)
    r = fake_year(flags, count, count)
    assert r["false_share"] == pytest.approx(2 / 6) and r["found_share"] == pytest.approx(1 / 2) and r["flagged_share"] == pytest.approx(3 / 8)
    assert r["skill"] == pytest.approx(1 / 2 - 2 / 6)
    everything = fake_year(np.ones((4, 3), bool), count, count)
    assert everything["false_share"] == everything["found_share"] == 1 and everything["skill"] == 0


def test_no_empty_cells_gives_no_number():
    count = np.ones((3, 3), int)
    assert math.isnan(fake_year(np.ones((3, 3), bool), count, count)["false_share"])


def test_random_flags_have_no_skill():
    rng = np.random.default_rng(2)
    count = (rng.random((400, 3)) < 0.8).astype(int)
    assert abs(fake_year(rng.random((400, 3)) < 0.3, count, count)["skill"]) < 0.08


def test_no_comments_or_docstrings():
    for path in ("irat/real_rates.py", "scripts/61_real_rates.py", "tests/test_real_rates.py"):
        text = (C.ROOT / path).read_text(encoding="utf-8")
        assert not [t for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type == tokenize.COMMENT]
        assert not [n for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(n)]

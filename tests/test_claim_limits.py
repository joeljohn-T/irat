import io
import sys
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import claim_limits as K
from irat import schedule as S

MONTHS = [str(p) for p in pd.period_range("2020-01", "2021-12", freq="M")]


def hole(pid, a, b, place="left", sure=True):
    return dict(pothole_id=pid, first_s=a, last_s=b, place=place, sure=sure)


def track(i, a, b, *places):
    return dict(id=i, t0=a, t1=b, places=set(places))


def test_recency_mean_by_hand():
    out = K.recency_mean([[4.0, 0.0, 8.0]], 1)
    assert np.isnan(out[0, 0])
    assert out[0, 1] == pytest.approx(4.0)
    assert out[0, 2] == pytest.approx((0.5 * 4 + 0) / 1.5)
    assert out[0, 3] == pytest.approx((0.25 * 4 + 0.5 * 0 + 8) / 1.75)


def test_recency_mean_half_life():
    out = K.recency_mean([[1.0] + [0.0] * 6], 6)
    weights = 0.5 ** (np.arange(7) / 6)
    assert out[0, 7] == pytest.approx(0.5 / weights.sum())
    with pytest.raises(ValueError):
        K.recency_mean([[1.0]], 0)


def test_recency_mean_skips_an_empty_month():
    out = K.recency_mean([[4.0, np.nan, 8.0]], 1)
    assert out[0, 2] == pytest.approx(4.0)
    assert out[0, 3] == pytest.approx((0.25 * 4 + 8) / 1.25)


def test_no_score_uses_its_own_month_or_later():
    rng = np.random.default_rng(0)
    wide = pd.DataFrame(rng.poisson(3, (5, 24)).astype(float), columns=MONTHS)
    changed = wide.copy()
    changed.iloc[:, 15:] = 99.0
    a, b = K.rule_scores(wide, 6, True), K.rule_scores(changed, 6, True)
    assert np.allclose(a.iloc[:, 12:16], b.iloc[:, 12:16])
    assert not np.allclose(a.iloc[:, 16], b.iloc[:, 16])
    x, y = K.last_year_level(wide.to_numpy(), MONTHS), K.last_year_level(changed.to_numpy(), MONTHS)
    assert np.allclose(x[12:16], y[12:16]) and not np.allclose(x[16], y[16])


def test_season_level_by_hand():
    city = np.array([[10.0] * 12 + [20.0] + [10.0] * 11])
    city[0, 0] = 40.0
    level = K.season_level(city, MONTHS)
    past = city[0, :24]
    assert np.isnan(level[11])
    assert level[12] == pytest.approx(40 / past[:12].mean())
    assert level[24] == pytest.approx(30 / past.mean())


def test_last_year_level_by_hand():
    city = np.arange(1.0, 25.0)[None]
    level = K.last_year_level(city, MONTHS)
    assert np.isnan(level[11])
    assert level[12] == pytest.approx(1 / 6.5)
    assert level[23] == pytest.approx(12 / 17.5)


def test_month_matrix_keeps_gaps_and_refuses_bad_rows():
    d = pd.DataFrame(dict(u=["a", "b", "a", "b"], m=["2020-01", "2020-01", "2020-03", "2020-03"], y=[1, 2, 3, 4]))
    w = K.month_matrix(d, "u", "m", "y")
    assert list(w.columns) == ["2020-01", "2020-02", "2020-03"] and w["2020-02"].isna().all()
    with pytest.raises(ValueError):
        K.month_matrix(pd.concat([d, d.iloc[:1]]), "u", "m", "y")
    with pytest.raises(ValueError):
        K.month_matrix(d.iloc[:3], "u", "m", "y")


def test_look_up_joins_on_unit_and_month():
    t = pd.DataFrame([[1.0, 2.0], [3.0, np.nan]], index=["a", "b"], columns=["2020-01", "2020-02"])
    assert K.look_up(t, ["b", "a"], ["2020-01", "2020-02"]).tolist() == [3.0, 2.0]
    for unit, month in (("c", "2020-01"), ("b", "2020-02"), ("a", "2020-03")):
        with pytest.raises(ValueError):
            K.look_up(t, [unit], [month])


def test_shift_keeps_length_and_wraps():
    out = K.shift_tracks([track(1, 11.0, 12.0, "left"), track(2, 18.0, 18.5, "left")], 10.0, 20.0, 3.0)
    assert [(t["t0"], t["t1"]) for t in out] == [(14.0, 15.0), (11.0, 11.5)]
    with pytest.raises(ValueError):
        K.shift_tracks([], 5.0, 5.0, 1.0)


def test_hits_needs_time_third_window_and_sure():
    holes = [hole("a", 1, 2), hole("b", 4, 5, "right"), hole("c", 8, 9), hole("d", 1, 2, "centre", False)]
    tracks = [track(1, 1.0, 1.5, "left"), track(2, 4.0, 4.5, "left"), track(3, 8.0, 8.5, "left"), track(4, 1.0, 1.5, "centre")]
    assert K.hits(tracks, holes, 0, 10, 0.25) == 2
    assert K.hits(tracks, holes, 0, 7, 0.25) == 1


def test_chance_hits_known_levels():
    always = dict(tracks=[track(1, 0.0, 10.0, "left")], holes=[hole("a", 0, 30)], lo=0.0, hi=30.0, a=0, b=31)
    never = dict(tracks=[track(1, 0.0, 1.0, "right")], holes=[hole("a", 0, 30)], lo=0.0, hi=30.0, a=0, b=31)
    some = dict(tracks=[track(1, 0.0, 0.0, "left")], holes=[hole("a", 10, 16)], lo=0.0, hi=30.0, a=0, b=31)
    assert (K.chance_hits([always, always], 0.0, 50, 1) == 2).all()
    assert (K.chance_hits([never], 0.0, 50, 1) == 0).all()
    assert K.chance_hits([some], 0.0, 4000, 1).mean() == pytest.approx(6 / 26, abs=0.03)
    with pytest.raises(ValueError):
        K.chance_hits([dict(some, hi=3.0)], 0.0, 5, 1)


def test_above_chance():
    assert K.above_chance(36, 18, 58) == pytest.approx(0.45)
    assert K.above_chance(5, 5, 10) == 0
    assert np.isnan(K.above_chance(1, 10, 10))


def test_group_ratio_and_leave_one_out():
    r = K.group_ratio([2, 2, 2], [1, 1, 1], 200, 1, 0.95)
    assert (r["value"], r["low"], r["high"], r["groups"]) == (2.0, 2.0, 2.0, 3)
    r = K.group_ratio([0, 10], [1, 1], 2000, 1, 0.95)
    assert (r["value"], r["low"], r["high"]) == (5.0, 0.0, 10.0)
    assert K.leave_one_out([1, 0, 3], [2, 2, 4]).tolist() == pytest.approx([0.5, 4 / 6, 0.25])
    with pytest.raises(ValueError):
        K.leave_one_out([1, 0], [2, 0])


def test_count_interval_against_the_known_table():
    assert K.count_interval(2, 1.0, 0.95) == pytest.approx((0.2422, 7.2247), abs=1e-3)
    assert K.count_interval(0, 2.0, 0.95) == pytest.approx((0.0, 3.6889 / 2), abs=1e-3)
    with pytest.raises(ValueError):
        K.count_interval(1, 0, 0.95)


def test_price_rule_limits_and_distance_from_the_best():
    rng = np.random.default_rng(3)
    for _ in range(30):
        score, cost = rng.integers(1, 50, 12), rng.integers(1, 50, 12)
        budget, cap = int(cost.sum() * 0.4), 5
        sel, _ = K.price_rule(score, cost, np.arange(12), budget, cap)
        best, _ = S.brute_force_best(score, cost, budget, cap)
        assert cost[sel].sum() <= budget and sel.sum() <= cap
        assert best - 2 * score.max() <= score[sel].sum() <= best


def test_price_rule_prefers_cheap_repairs_when_money_is_short():
    sel, price = K.price_rule([10, 9, 9], [100, 10, 10], [1, 2, 3], 20, 3)
    assert sel.tolist() == [False, True, True] and price > 0
    sel, price = K.price_rule([10, 9, 9], [100, 10, 10], [1, 2, 3], 500, 2)
    assert sel.sum() == 2 and sel[0] and price == 0
    with pytest.raises(ValueError):
        K.price_rule([1], [0], [1], 1, 1)


def grid_pairs(n):
    at = lambda r, c: r * n + c
    return [(at(r, c), at(r + a, c + b)) for r in range(n) for c in range(n) for a, b in ((0, 1), (1, 0)) if r + a < n and c + b < n]


def test_blocks_are_connected_complete_and_even():
    pairs = grid_pairs(8)
    block = K.neighbour_blocks(np.arange(64), pairs, 8, np.random.default_rng(1))
    assert set(block) == set(range(8))
    for k in range(8):
        mine = set(np.flatnonzero(block == k).tolist())
        seen, todo = set(), [min(mine)]
        while todo:
            i = todo.pop()
            seen.add(i)
            todo += [b if a == i else a for a, b in pairs if i in (a, b) and (b if a == i else a) in mine - seen]
        assert seen == mine
    spread = [np.ptp(np.bincount(K.neighbour_blocks(np.arange(64), pairs, 8, np.random.default_rng(s)))) for s in range(20)]
    assert np.mean(spread) < 8


def test_blocks_place_a_ward_without_neighbours():
    block = K.neighbour_blocks([1, 2, 3, 99], [(1, 2), (2, 3)], 1, np.random.default_rng(1))
    assert (block == 0).all()
    with pytest.raises(ValueError):
        K.neighbour_blocks([1, 2], [], 3, np.random.default_rng(1))


def test_block_draws_take_whole_blocks():
    block = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    draws = K.block_draws(block, 50, np.random.default_rng(2))
    assert len({tuple(sorted(i)) for i in draws}) > 5
    for i in draws:
        counts = np.bincount(i, minlength=9).reshape(3, 3)
        assert len(i) == 9 and (counts == counts[:, :1]).all()


def test_gap_change_sign_and_pairing():
    x = np.arange(10.0)
    est, boots = K.gap_change(x, -x, x, [np.arange(10), np.arange(5)])
    assert est == pytest.approx(2.0) and np.allclose(boots, 2.0)
    est, boots = K.gap_change(x, x, x, [np.array([0, 3, 3, 7, 1])])
    assert est == 0 and boots[0] == 0


def test_ward_shares_join_on_ward_number():
    t = pd.DataFrame(dict(mode=["C0", "C0", "F0", "F0"], ward_no=[1, 2, 2, 1], potholes=[10, 20, 20, 10], known=[1, 2, 10, 9]))
    pot, share = K.ward_shares(t, np.array([1, 2]), "known")
    assert pot.tolist() == [10, 20] and share["C0"].tolist() == [0.1, 0.1] and share["F0"].tolist() == [0.9, 0.5]
    with pytest.raises(ValueError):
        K.ward_shares(t.assign(potholes=[10, 20, 21, 10]), np.array([1, 2]), "known")


def test_code_has_no_comments():
    for f in ("irat/claim_limits.py", "scripts/65_claim_limits.py", "tests/test_claim_limits.py"):
        text = (ROOT / f).read_text(encoding="utf-8")
        assert not [t for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type == tokenize.COMMENT]

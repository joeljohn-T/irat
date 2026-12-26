import io
import math
import sys
import tokenize
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import spot_test as T
from irat import spots as K
from irat import spots_fast as X
from irat import worn_roads as W


def test_whole_roads_are_worn_up_to_the_asked_share():
    rng = np.random.default_rng(1)
    road = np.repeat(np.arange(400), 5)
    km = np.where(rng.random(2000) < 0.6, rng.random(2000), 0.0)
    longest = np.bincount(road, weights=km).max()
    for share in (0.2, 0.5, 0.8):
        worn = W.draw_worn(3, share, road, km)
        assert share * km.sum() <= km[worn].sum() <= share * km.sum() + longest
        assert all(len(set(worn[road == r])) == 1 for r in range(400))
        assert np.array_equal(worn, W.draw_worn(3, share, road, km)) and not np.array_equal(worn, W.draw_worn(4, share, road, km))
    for bad in (0.0, 1.0):
        with pytest.raises(ValueError):
            W.draw_worn(3, bad, road, km)
    with pytest.raises(ValueError):
        W.draw_worn(3, 0.5, road, np.zeros(2000))


def test_potholes_only_on_worn_roads():
    inp = SimpleNamespace(standing=7, probs=lambda mode: np.array([0.1, 0.2, 0.3, 0.4]))
    only = W.OnlyWorn(inp, [True, False, False, True])
    assert only.probs("P2").tolist() == pytest.approx([0.2, 0, 0, 0.8]) and only.standing == 7
    with pytest.raises(ValueError):
        W.OnlyWorn(inp, [False] * 4).probs("P2")


def small(worn, good, bad, fixed=0.0, n=400, holes=False):
    trips = np.full((n, 3), 200.0)
    cov = dict(cells=["a"], N=np.full((3, 1), 200), Lbar_m=np.array([25.0 * n]), piece_cell=np.zeros(n, int))
    truth = pd.DataFrame(dict(piece_idx=np.arange(0, n, 8) if holes else np.zeros(0, int)))
    truth = truth.assign(appear_day=0, repair_day=10 ** 6)
    inp = SimpleNamespace(pieces=pd.DataFrame(dict(edge_id=np.zeros(n, int), length_m=np.full(n, 25.0))))
    cfg = dict(fa=6.7, d=0.6, gps_sd=0.0, share=0.05)
    roads, year = K.Roads(inp, cov, trips), SimpleNamespace(cov=cov)
    d = np.full(len(truth), 0.6)
    return W.year_on_roads(3, fixed, cfg, inp, roads, year, truth, d, worn, good, bad), (3, fixed, cfg, inp, roads, year, truth, d)


@pytest.mark.parametrize("fixed", [0.0, 0.5])
def test_each_kind_of_road_gets_its_own_rate(fixed):
    worn = np.arange(400) % 2 == 0
    y, _ = small(worn, 0.7, 12.1, fixed)
    per_km = [y.n_seen[:, w].sum() / (y.n_pass[:, w].sum() * 0.025) for w in (~worn, worn)]
    assert per_km[0] == pytest.approx(0.7, rel=0.5 if fixed else 0.05) and per_km[1] == pytest.approx(12.1, rel=0.25)
    assert y.true_rate[worn] == pytest.approx(12.1 * 0.025) and y.true_rate[~worn] == pytest.approx(0.7 * 0.025)


def test_the_map_believes_one_rate_and_the_measured_hit_rate():
    y, _ = small(np.arange(400) % 2 == 0, 0.7, 12.1)
    assert y.rate == pytest.approx(W.BELIEVED_FA * 0.025) and y.cfg["d"] == W.BELIEVED_HIT


def test_one_rate_everywhere_is_the_year_of_script_63():
    y, args = small(np.arange(400) % 2 == 0, 6.7, 6.7, 0.5, holes=True)
    old = K.SpotYear(*args)
    assert np.array_equal(y.n_seen, old.n_seen) and np.array_equal(y.n_pass, old.n_pass) and np.array_equal(y.hole, old.hole)


def test_very_many_look_alikes_do_not_break_the_year():
    y, _ = small(np.ones(400, bool), 1.0, 4000.0, 0.97)
    assert (y.n_seen <= y.n_pass).all() and y.n_seen.sum() == y.n_pass.sum() and np.isfinite(y.posterior(1e6, 0.65)).all()


def random_world(seed, days=80, n=300, ncell=40):
    rng = np.random.default_rng(seed)
    odds = np.clip(np.cumsum(rng.normal(0, 1, (days, n)), axis=0), -4, 4)
    return (np.round(odds * 2) / 2).astype(np.float32), rng.random((days, n)) < 0.3, rng.integers(0, ncell, n), ncell


def slow(odds, level, hole, cell, ncell, per_day, misses, fooled, reopen, recheck):
    days, n = odds.shape
    mute, again, since, sure = {}, {}, {}, set()
    flags, asked, wrong, shown, right = np.zeros((days, ncell), bool), [], 0, 0, 0
    for t in range(days):
        high = [i for i in range(n) if odds[t, i] >= level]
        since = {i: since.get(i, t) for i in high}
        sure &= set(high)
        able = sorted((i for i in high if mute.get(i, 0) <= t and again.get(i, 0) <= t), key=lambda i: (-odds[t, i], since[i], i))
        for i in able[:per_day]:
            error = misses[i] if hole[t, i] else fooled[i]
            wrong += bool(error)
            says = bool(hole[t, i]) != bool(error)
            asked.append((i, bool(hole[t, i]), says))
            if says:
                sure.add(i)
                again[i] = t + recheck
            else:
                sure.discard(i)
                mute[i] = t + reopen
        for i in sure:
            flags[t, cell[i]] = True
            shown += 1
            right += bool(hole[t, i])
    return flags, asked, wrong, shown, right


@pytest.mark.parametrize("theta", [0.05, 0.5, 0.95])
@pytest.mark.parametrize("per_day,share", [(0, 0.1), (1, 0.0), (7, 0.1), (60, 0.3), (400, 0.3)])
def test_repeating_mistakes_equal_a_slow_version(theta, per_day, share):
    for seed in (1, 2):
        odds, hole, cell, ncell = random_world(seed)
        c = X.Candidates(odds, X.map_level(0.05), hole, cell, ncell)
        got, extra = W.scan(c, X.map_level(theta), per_day, "repeat", share, seed, reopen=9, recheck=4)
        misses, fooled = W.wrong_spots(seed, c.n, share)
        flags, asked, wrong, shown, right = slow(odds, np.float32(X.map_level(theta)), hole, cell, ncell, per_day, misses, fooled, 9, 4)
        assert np.array_equal(got, flags) and extra["checks_done"] == len(asked)
        assert extra["checks_wrong_share"] == pytest.approx(wrong / len(asked) if asked else math.nan, nan_ok=True)
        assert extra["spot_right"] == pytest.approx(right / shown if shown else math.nan, nan_ok=True)
        for i in {a[0] for a in asked}:
            for real in (True, False):
                assert len({says for j, r, says in asked if j == i and r == real}) <= 1


def test_without_mistakes_both_kinds_are_the_same():
    odds, hole, cell, ncell = random_world(5)
    c = X.Candidates(odds, X.map_level(0.05), hole, cell, ncell)
    a, b = (W.scan(c, X.map_level(0.5), 7, kind, 0.0, 1)[0] for kind in ("random", "repeat"))
    assert np.array_equal(a, b)


def test_random_mistakes_are_the_checks_of_script_63():
    odds, hole, cell, ncell = random_world(6)
    c = X.Candidates(odds, X.map_level(0.05), hole, cell, ncell)
    got, extra = W.scan(c, X.map_level(0.5), 7, "random", 0.1, 1)
    _, proven, log, both = X.scan(c, X.map_level(0.5), 7, 0.1, 1)
    assert np.array_equal(got, proven) and extra["spot_right"] == both[1]["spot_right"]
    assert extra["checks_wrong_share"] == (log["muted_real"] + log["confirmed_wrong"]) / log["checks_done"]
    for kind, share, level in (("other", 0.1, 0.5), ("repeat", 1.0, 0.5), ("repeat", 0.1, 0.01)):
        with pytest.raises(ValueError):
            W.scan(c, X.map_level(level), 7, kind, share, 1)


def test_wrong_spots_have_the_asked_share_and_are_nested():
    a, b = W.wrong_spots(1, 100000, 0.1), W.wrong_spots(1, 100000, 0.05)
    assert a[0].mean() == pytest.approx(0.1, abs=0.005) and a[1].mean() == pytest.approx(0.1, abs=0.005) and (a[0] & a[1]).mean() == pytest.approx(0.01, abs=0.002)
    assert not (b[0] & ~a[0]).any() and not (b[1] & ~a[1]).any()


def test_road_length_rule_by_hand():
    count = np.array([[1, 0, 1, 0, 9], [1, 1, 0, 0, 9], [1, 0, 0, 0, 9], [1, 1, 0, 0, 9]])
    seen = np.array([[1, 0, 1, 0, 9], [1, 1, 0, 0, 9], [0, 0, 0, 0, 9], [1, 1, 0, 0, 9]])
    km, route = np.array([5.0, 4.0, 3.0, 2.0, 99.0]), np.array([True, True, True, True, False])
    rule = lambda x: W.length_rule(x, km, route, count, seen)
    assert rule(0.0) == pytest.approx(3 / 6) and rule(0.2) == pytest.approx(3 / 6)
    assert rule(2 / 9) == pytest.approx(5 / 6) and rule(5 / 9) == pytest.approx(1.0) and rule(1.0) == 1.0
    assert math.isnan(W.length_rule(0.1, km, route, np.ones((4, 5)), seen)) and math.isnan(W.length_rule(0.1, km, route, count, np.zeros((4, 5))))


def good_row(**change):
    return dict(dict(false_share=0.07, found_share=0.7, skill_low=0.6, gain=0.3, gain_low=0.29), **change)


@pytest.mark.parametrize("change,why", [({}, []), (dict(false_share=0.111), ["false alarms"]), (dict(found_share=0.49), ["found share"]), (dict(skill_low=-0.01), ["not above random"]), (dict(gain=0.099), ["gain over road length"]), (dict(gain_low=-0.01), ["gain over road length"]), (dict(false_share=0.11, found_share=0.5, gain=0.1), [])])
def test_useful_needs_all_four(change, why):
    row = good_row(**change)
    assert W.useful(row) == (not why) and W.reasons(row) == why


def test_an_empty_gain_is_not_useful():
    assert not W.useful(good_row(gain=math.nan)) and W.reasons(good_row(gain=math.nan)) == ["gain over road length"]


def fake_results(bad=()):
    rng, rows = np.random.default_rng(1), []
    for c in W.CASES:
        for setting in ("locked", "strict"):
            for kind, share in W.mistakes_of(c["name"]):
                for seed in W.TEST_SEEDS:
                    false = (0.2 if (c["name"], setting, kind) in bad else 0.05) + rng.random() * 0.01
                    rows.append(dict({k: 0.5 for k in W.SHOWN}, case=c["name"], setting=setting, mistakes=kind, mistake_share=share, seed=seed, false_share=false, found_share=0.7 + rng.random() * 0.01, rule_found=0.4, gain=0.3 + rng.random() * 0.01, skill=0.6))
    return W.result_table(pd.DataFrame(rows))


def test_the_answer_follows_the_rules():
    r = fake_results()
    assert len(r) == 2 * (2 * len(W.CASES) + 1) and (r["seeds"] == 20).all() and r["useful"].all()
    assert W.answer(r) == dict(headline_useful=True, rerun_fairness=False, locked_random="all", locked_repeat="all", strict_random="all", strict_repeat="all")
    a = W.answer(fake_results([("W50", "locked", "random"), ("W80", "strict", "repeat"), ("W20", "locked", "repeat"), ("W50", "locked", "repeat"), ("W80", "locked", "repeat")]))
    assert a == dict(headline_useful=False, rerun_fairness=True, locked_random="W20, W80", locked_repeat="none", strict_random="all", strict_repeat="W20, W50")


def test_seeds_are_kept_apart():
    W.check_seeds([1, 5], "tune")
    W.check_seeds([321, 340], "test")
    for seeds, stage in (([321], "tune"), ([1], "test"), ([320], "test"), ([101], "tune"), ([], "test"), ([1], "other")):
        with pytest.raises(ValueError):
            W.check_seeds(seeds, stage)
    for seed in (101, 201, 320):
        with pytest.raises(ValueError, match="spent"):
            W.check_seeds([seed], "test")
    assert not set(W.TEST_SEEDS) & (set(W.SPENT) | set(T.SPENT) | set(K.TEST_SEEDS) | set(C.SIM_SEEDS_TUNE)) and len(W.TEST_SEEDS) == 20


def test_cases_and_headline():
    names = [c["name"] for c in W.CASES]
    assert names[0] == W.MAIN == "W50" and len(set(names)) == 10 and W.SAME["name"] not in names
    head = W.CASES[0]
    assert (head["worn"], head["good"], head["bad"], head["fixed"], head["mode"], head["only_worn"]) == (0.5, 0.7, 12.1, 0.5, "P2", False)
    assert W.HIT_LOW == pytest.approx(0.4458, abs=1e-4)


@pytest.mark.skipif(not W.LOCK63.exists(), reason="no lock of script 63 here")
def test_the_locked_setting_is_the_one_of_script_63():
    assert W.locked_setting() == "(1000000.0, 1e-05)"


def test_no_comments_or_docstrings():
    for name in ("irat/worn_roads.py", "scripts/67_worn_roads.py", "tests/test_worn_roads.py"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert not [t for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type == tokenize.COMMENT] and '"' * 3 not in text

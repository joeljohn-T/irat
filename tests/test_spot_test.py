import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from irat import config as C
from irat import fair_baselines as F
from irat import sim_map as M
from irat import spot_test as T
from irat import spots as K
from irat import spots_fast as X


def by_cell(flags, cell, ncell):
    out = np.zeros((len(flags), ncell), bool)
    for t in range(len(flags)):
        out[t, cell[flags[t]]] = True
    return out


def random_world(seed, days=80, n=300, ncell=40, step=0.5):
    rng = np.random.default_rng(seed)
    odds = np.clip(np.cumsum(rng.normal(0, 1, (days, n)), axis=0), -4, 4)
    odds = (np.round(odds / step) * step).astype(np.float32)
    return odds, rng.random((days, n)) < 0.3, rng.integers(0, ncell, n), ncell


@pytest.mark.parametrize("theta", [0.05, 0.5, 0.95])
@pytest.mark.parametrize("per_day,error", [(0, 0.0), (1, 0.0), (7, 0.1), (60, 0.1), (400, 0.3)])
def test_the_fast_checks_equal_the_slow_ones(theta, per_day, error):
    for seed in (1, 2):
        odds, hole, cell, ncell = random_world(seed)
        shown, proven, log = K.run_checks(odds, theta, hole, per_day, error, seed, reopen=9, recheck=4)
        c = X.Candidates(odds, X.map_level(0.05), hole, cell, ncell)
        a, b, own, both = X.scan(c, X.map_level(theta), per_day, error, seed, reopen=9, recheck=4)
        assert (a == by_cell(shown, cell, ncell)).all() and (b == by_cell(proven, cell, ncell)).all() and own == log
        for flags, score in ((shown, both[0]), (proven, both[1])):
            assert score == pytest.approx(K.spot_scores(flags, hole), nan_ok=True)


def test_no_candidates_do_not_divide_by_zero():
    odds, hole = np.full((3, 4), -5, np.float32), np.zeros((3, 4), bool)
    a, b, log, both = X.scan(X.Candidates(odds, 0.0, hole, np.zeros(4, int), 1), 0.0, 5, 0.1, 1)
    assert not a.any() and not b.any() and log["checks_done"] == 0 and math.isnan(both[0]["spot_right"]) and math.isnan(both[1]["spot_found"])


def test_a_threshold_below_the_collected_one_is_refused():
    odds, hole, cell, ncell = random_world(1)
    c = X.Candidates(odds, 0.0, hole, cell, ncell)
    for level, k, e in ((-1.0, 1, 0.0), (0.0, -1, 0.0), (0.0, 1, 1.0)):
        with pytest.raises(ValueError):
            X.scan(c, level, k, e, 1)


class Reports:
    def __init__(self, seed=3, days=40, n=50):
        rng = np.random.default_rng(seed)
        self.n_pass = rng.integers(0, 12, (days, n)).astype(np.int16)
        self.n_seen = rng.binomial(self.n_pass, 0.3).astype(np.int16)


@pytest.mark.parametrize("days,least,share", [(1, 1, 0.05), (7, 2, 0.3), (14, 8, 0.7), (30, 4, 1.0), (3, 1, 0.2)])
def test_the_share_rule_per_spot_equals_the_approved_rule(days, least, share):
    r = Reports()
    want = F.share_rule(F.window_sums(r.n_pass, days), F.window_sums(r.n_seen, days), share, least, np.ones(50, bool))
    assert ((X.share_score(r, days, least) >= np.float32(X.share_level(share))) == want).all()


def test_a_spot_without_a_report_is_never_a_candidate():
    seen, score = np.zeros((4, 2), np.int16), np.zeros((4, 2), np.float32)
    seen[2, 1] = 1
    X._hide_unreported(score, seen, np.float32(X.NEVER))
    assert (score == 0).tolist() == [[False, False], [False, False], [False, True], [False, True]]


def test_the_light_scores_equal_the_full_ones():
    rng = np.random.default_rng(5)
    days, ncell, n = C.SIM_DAYS, 30, 400
    y = type("Y", (), {})()
    y.appear = rng.integers(-30, days, n)
    y.repair = y.appear + rng.integers(1, 90, n)
    y.appear, y.cell_idx, y.on_route = np.maximum(y.appear, 0), rng.integers(0, ncell, n), rng.random(n) < 0.7
    y.repair, y.route_cell = np.maximum(y.repair, y.appear + 1), rng.random(ncell) < 0.8
    y.on_route &= y.route_cell[y.cell_idx]
    y.count = M.cell_counts(y.appear, y.repair, y.cell_idx, days, ncell)
    on = y.on_route
    y.count_cov = M.cell_counts(y.appear[on], y.repair[on], y.cell_idx[on], days, ncell)
    flags = rng.random((days, ncell)) < 0.02
    full = M.score_flags(flags, y.count, y.appear, y.repair, y.cell_idx, on, y.route_cell, y.count_cov)
    light = X.Light(y).score(flags)
    empty = int((y.count[:, y.route_cell] == 0).sum())
    assert light["false_share"] == pytest.approx(full["fa_cell_days"] / empty)
    assert light["found_share"] == pytest.approx(1 - F.extra_scores(flags, y.count_cov, y.route_cell)["unflagged_share"])
    assert light["detect_route_never"] == pytest.approx(full["detect_route"]["never"])


def test_seeds_are_kept_apart():
    assert not set(K.TEST_SEEDS) & (set(C.SIM_SEEDS_TUNE) | set(T.SPENT)) and len(K.TEST_SEEDS) == 20
    T.check_seeds(C.SIM_SEEDS_TUNE, "tune")
    T.check_seeds(K.TEST_SEEDS, "test")
    for seeds, stage in (([261], "tune"), ([1], "test"), ([241], "test"), ([101], "tune"), ([], "test"), ([1], "trial")):
        with pytest.raises(ValueError):
            T.check_seeds(seeds, stage)


def test_the_grid_stays_inside_the_limits_of_the_odds():
    grid = T.map_grid()
    assert len(grid) == len(set(grid)) and all(1 / c < t / (1 - t) <= c for c, t in grid)
    assert min(t for c, t in grid if c == 1e6) == 1e-5 and min(t for c, t in grid if c == 1e2) == 0.01


def tuning(rows):
    return pd.DataFrame([dict(param=p, order=i, false_share=f, found_share=g, detect_route_never=n) for i, (p, f, g, n) in enumerate(rows)])


def test_pick_keeps_the_budget_and_breaks_ties():
    assert T.pick(tuning([("a", 0.05, 0.6, 0.2), ("b", 0.10, 0.6, 0.1), ("c", 0.11, 0.9, 0.0)]))["param"] == "b"
    out = T.pick(tuning([("a", 0.3, 0.9, 0.1), ("b", 0.2, 0.8, 0.1)]))
    assert out["param"] is None and out["lowest_param"] == "b"


def test_the_lock_cannot_change(tmp_path):
    path = tmp_path / "lock.json"
    assert T.write_or_check_lock(path, dict(a=1), tmp_path)
    assert not T.write_or_check_lock(path, dict(a=1), tmp_path)
    with pytest.raises(ValueError):
        T.write_or_check_lock(path, dict(a=2), tmp_path)


def test_test_runs_without_a_lock_are_refused(tmp_path):
    (tmp_path / "runs" / "test").mkdir(parents=True)
    (tmp_path / "runs" / "test" / "x.csv").write_text("a")
    with pytest.raises(ValueError):
        T.write_or_check_lock(tmp_path / "lock.json", dict(a=1), tmp_path)

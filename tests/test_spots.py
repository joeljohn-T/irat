import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from irat import config as C
from irat import spots as K


def logit(p):
    return math.log(p / (1 - p))


def test_neighbours_stay_on_the_same_road_and_skip_unused_pieces():
    before, after = K.neighbours([0, 0, 0, 1, 1, 1], [1, 1, 1, 1, 0, 1])
    assert before.tolist() == [-1, 0, 1, -1, -1]
    assert after.tolist() == [1, 2, -1, -1, -1]


def test_alarm_rate_keeps_the_alarms_of_every_cell():
    cell, trips, length = np.array([0, 0, 1]), np.array([10.0, 30.0, 5.0]), np.array([20.0, 25.0, 25.0])
    rate, lost = K.alarm_rate(6.7, cell, trips, length, [40, 5, 0], [300.0, 100.0, 0.0], 3)
    assert np.bincount(cell, weights=rate * trips).tolist() == pytest.approx([6.7 * 40 * 0.3, 6.7 * 5 * 0.1])
    assert lost == 0.0


def test_alarm_rate_reports_bus_km_without_a_piece():
    rate, lost = K.alarm_rate(1.0, np.array([0]), np.array([10.0]), np.array([25.0]), [10, 10], [100.0, 300.0], 2)
    assert lost == pytest.approx(0.75) and np.isfinite(rate).all()


def test_spill_at_the_edge_and_in_the_middle():
    back, ahead = K.spill([0.0, 12.5], [25.0, 25.0], 5.0)
    assert back[0] == pytest.approx(0.5) and ahead[0] < 1e-6
    assert back[1] == pytest.approx(ahead[1]) and back[1] == pytest.approx(0.00621, abs=1e-5)
    assert K.spill([1.0], [25.0], 0)[0][0] == 0


def world(days=6, n=3, high=(1, 2)):
    odds = np.full((days, n), -5.0, np.float32)
    odds[:, list(high)] = 5.0
    hole = np.zeros((days, n), bool)
    hole[:, 2] = True
    return odds, hole


def test_no_checks_flags_by_the_odds_only():
    odds, hole = world()
    shown, proven, log = K.run_checks(odds, 0.9, hole, 0, 0.0, 1)
    assert (shown == (odds >= logit(0.9))).all() and not proven.any() and log["checks_done"] == 0


def test_a_check_mutes_a_look_alike_and_keeps_a_pothole():
    odds, hole = world()
    odds[:, 1] = 6.0
    shown, proven, log = K.run_checks(odds, 0.9, hole, 1, 0.0, 1)
    assert shown[:, 1].tolist() == [False] * 6
    assert shown[:, 2].all() and proven[:, 2].tolist() == [False] + [True] * 5
    assert log["checks_done"] == 2 and log["muted"] == 1 and log["muted_real"] == 0


def test_a_muted_spot_opens_again_and_is_checked_again():
    odds, hole = world(days=8, high=(1,))
    shown, _, log = K.run_checks(odds, 0.9, hole, 5, 0.0, 1, reopen=3)
    assert not shown.any() and log["muted"] == 3


def test_a_confirmed_spot_is_checked_again_after_the_repair():
    odds, hole = world(days=8, high=(2,))
    hole[2:, 2] = False
    shown, proven, _ = K.run_checks(odds, 0.9, hole, 5, 0.0, 1, recheck=4)
    assert proven[:, 2].tolist() == [True] * 4 + [False] * 4 and shown[4:, 2].sum() == 0


def test_low_odds_end_a_confirmation():
    odds, hole = world(days=4, high=(2,))
    odds[2:, 2] = -5.0
    assert K.run_checks(odds, 0.9, hole, 5, 0.0, 1)[1][:, 2].tolist() == [True, True, False, False]


def test_wrong_checks_happen_at_the_asked_rate():
    odds, hole = np.full((1, 4000), 5.0, np.float32), np.ones((1, 4000), bool)
    log = K.run_checks(odds, 0.9, hole, 4000, 0.1, 1)[2]
    assert log["muted_real"] / 4000 == pytest.approx(0.1, abs=0.02)
    for bad in ((-1, 0.0), (1, 1.0)):
        with pytest.raises(ValueError):
            K.run_checks(odds, 0.9, hole, bad[0], bad[1], 1)


def test_spot_scores_without_flags_do_not_divide_by_zero():
    r = K.spot_scores(np.zeros((2, 2), bool), np.zeros((2, 2), bool))
    assert math.isnan(r["spot_right"]) and math.isnan(r["spot_found"])


def test_pick_respects_the_budget():
    rows = [dict(false_share=f, found_share=g, detect_route_never=0.1) for f, g in ((0.05, 0.3), (0.10, 0.5), (0.12, 0.9))]
    assert K.pick(rows)["found_share"] == 0.5 and K.pick(rows)["reached"]
    worst = K.pick(rows, 0.01)
    assert not worst["reached"] and worst["false_share"] == 0.05


class Pieces:
    def __init__(self, n):
        import pandas as pd
        self.pieces = pd.DataFrame(dict(edge_id=np.zeros(n, int), length_m=np.full(n, 25.0)))


def small_year(share, d, n=400, fa=6.7):
    import pandas as pd
    trips = np.full((n, 3), 200.0)
    cov = dict(cells=["a"], N=np.full((3, 1), 200), Lbar_m=np.array([25.0 * n]), piece_cell=np.zeros(n, int))
    year = type("Y", (), dict(cov=cov))()
    truth = pd.DataFrame(dict(piece_idx=np.arange(0, n, 8), appear_day=0, repair_day=10 ** 6))
    inp = Pieces(n)
    cfg = dict(fa=fa, d=C.RATE_FIXED_P, gps_sd=0.0, share=0.05)
    return K.SpotYear(3, share, cfg, inp, K.Roads(inp, cov, trips), year, truth, np.full(len(truth), d))


@pytest.mark.parametrize("share", [0.0, 0.5, 1.0])
def test_false_alarm_rate_is_the_same_at_every_share(share):
    y = small_year(share, 0.0)
    per_km = y.n_seen.sum() / (y.n_pass.sum() * 0.025)
    assert per_km == pytest.approx(6.7, rel=0.25 if share else 0.10)
    assert (y.fixed_total > 0) == (share > 0)


def test_potholes_are_seen_at_the_asked_rate():
    y = small_year(0.0, 0.6, fa=1e-6)
    on = y.hole
    assert y.n_seen[on].sum() / y.n_pass[on].sum() == pytest.approx(0.6, abs=0.01) and y.n_seen[~on].sum() <= 5


def test_the_map_separates_potholes_from_random_alarms():
    y = small_year(0.0, 0.6)
    odds = y.posterior(1e6, 0.65)[30:]
    assert (odds[y.hole[30:]] > 0).mean() > 0.97 and (odds[~y.hole[30:]] > 0).mean() < 0.03

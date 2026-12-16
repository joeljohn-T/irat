"""Phase 4: the map, the two baselines and the scores (irat/sim_map.py). Hand-made numbers; one formula per test."""
import math

import numpy as np
import pandas as pd
import pytest

from irat import config as C
from irat import sim_map as M
from irat import sim_passes as P


def _post(n, s, q=0.1, d=0.5, prior=0.2, floor=0.001, clip=100.0):
    n, s = np.array(n).reshape(-1, 1), np.array(s).reshape(-1, 1)
    return M.map_posterior(n, s, np.array([q]), d, prior, floor, clip)[:, 0]


def _odds(p):
    return p / (1 - p)


def test_bayes_update_by_hand():
    o0 = 0.2 / 0.8
    p = _post([1, 1, 3], [1, 0, 1])                      # one seen pass, one empty pass, then 3 passes with 1 seen
    o1 = o0 * 0.5 / 0.1
    o2 = o1 * 0.5 / 0.9
    o3 = o2 * (0.5 / 0.1) * (0.5 / 0.9) ** 2
    assert [_odds(x) for x in p] == pytest.approx([o1, o2, o3], rel=1e-5)


def test_empty_passes_lower_and_no_pass_changes_nothing():
    p = _post([0, 4, 0], [0, 0, 0])
    assert p[0] == pytest.approx(0.2, rel=1e-5) and p[1] < 0.2 and p[2] == p[1]


def test_clip_and_floor_and_recovery():
    hi = _post([50], [50])[0]
    lo = _post([50], [0])[0]
    assert hi == pytest.approx(100 / 101, rel=1e-5) and lo == pytest.approx(1 / 101, rel=1e-4)
    assert np.isfinite(_post([1], [1], q=0.0)).all()                   # q = 0 is floored, odds clipped, no overflow
    p = _post([50, 3, 3], [50, 0, 0], q=0.1)
    assert p[2] < p[0]                                               # a clipped cell comes back down with empty passes


def test_posterior_input_errors():
    with pytest.raises(ValueError):
        M.map_posterior(np.zeros((1, 1)), np.zeros((1, 1)), np.array([0.1]), 1.0, 0.2, 0.001, 100.0)


def test_decayed_score_formula_and_cap():
    ev = np.zeros((12, 2))
    ev[0, 0] = 1
    ev[0, 1] = 2
    s = M.decayed_score(ev, 0.1)
    assert s[3, 0] == pytest.approx(math.exp(-0.3), rel=1e-5)
    assert s[3, 1] == pytest.approx(2 * math.exp(-0.3), rel=1e-5) and s[11, 1] == pytest.approx(2 * math.exp(-1.1), rel=1e-5)
    conf = np.minimum(s, 1.0)                                                # the minor project's confidence, sum(w exp)/max(sum exp, 1)
    assert conf[6, 1] == 1.0 and conf[11, 1] == pytest.approx(2 * math.exp(-1.1), rel=1e-5) and conf[3, 0] == s[3, 0]
    flags_cap, flags_s = conf[:, 1] >= 0.8, s[:, 1] >= 0.8                  # a threshold up to 1 flags the same cells on S
    ev2 = np.zeros((4, 1))
    ev2[0, 0], ev2[2, 0] = 1, 1
    got = M.decayed_score(ev2, 0.1)[:, 0]
    assert got[3] == pytest.approx(math.exp(-0.3) + math.exp(-0.1), rel=1e-5)
    assert (flags_cap == flags_s).all()


def test_b2_clears_after_n_empty_passes():
    ev = np.zeros((6, 1)); ev[0, 0] = 1
    npass = np.full((6, 1), 3.0); nseen = np.zeros((6, 1)); nseen[0, 0] = 1
    plain = M.decayed_score(ev, 0.1)[:, 0]
    b2 = M.decayed_score(ev, 0.1, clear_after=5, n_pass=npass, n_seen=nseen)[:, 0]
    assert b2[0] == plain[0] and b2[1] == plain[1]       # 3 empty passes: not yet cleared
    assert b2[2] == 0.0 and b2[5] == 0.0                 # 6 empty passes >= 5: cleared; stays cleared
    assert plain[2] > 0.5
    ev[3, 0] = 1; nseen[3, 0] = 1                          # a new detection after clearing starts again
    again = M.decayed_score(ev, 0.1, clear_after=5, n_pass=npass, n_seen=nseen)[:, 0]
    assert again[3] == pytest.approx(1 * math.exp(0), rel=1e-5) and again[3] > 0


def _disk():
    import h3
    c0 = h3.latlng_to_cell(12.97, 77.59, 9)
    near = list(h3.grid_disk(c0, 2))                       # 19 neighbouring cells
    far = h3.latlng_to_cell(13.10, 77.70, 9)
    return near, far


def test_zone_cells_keep_clusters_drop_noise_and_small_sets():
    near, far = _disk()
    cells = near + [far]
    cen = M.cell_centres_m(cells)
    got = M.zone_cells(np.arange(len(cells)), cen, 3, 3)
    assert set(got) <= set(range(19)) and len(got) >= 3 and 19 not in got
    assert len(M.zone_cells(np.array([0, 1]), cen, 3, 3)) == 0


def test_baseline_flags_use_threshold_and_cache():
    near, far = _disk()
    cells = near + [far]
    cen = M.cell_centres_m(cells)
    n = len(cells)
    score = np.zeros((3, n), np.float32)
    score[1, :] = 0.9                                      # day 1: every cell active; day 2: the near cells at 0.2
    score[2, :n - 1] = 0.2
    route = np.ones(n, bool)
    f = M.baseline_flags(score, 0.5, cen, route, (3, 3))
    assert not f[0].any() and f[1, :n - 1].sum() >= 3 and not f[1, n - 1] and not f[2].any()
    cache = {}
    g = M.baseline_flags(score, 0.1, cen, route, (3, 3), cache)
    assert g[2, :n - 1].sum() >= 3 and len(cache) == 2
    route2 = np.zeros(n, bool)
    assert not M.baseline_flags(score, 0.1, cen, route2, (3, 3)).any()


def test_cell_counts_brute_force():
    appear, repair, cell = np.array([0, 2, 2, 5]), np.array([3, 4, 9, 6]), np.array([0, 1, 1, 0])
    got = M.cell_counts(appear, repair, cell, 8, 2)
    want = np.array([[sum(a <= t < r and c == k for a, r, c in zip(appear, repair, cell)) for k in range(2)] for t in range(8)])
    assert (got == want).all()


def test_next_true():
    m = np.array([[0, 1], [0, 0], [1, 0], [0, 1]], bool)
    assert M.next_true(m).tolist() == [[2, 0], [2, 3], [2, 3], [M.BIG, 3]]


def test_score_flags_delays_false_alarms_and_repair_delay():
    days = 14
    flags = np.zeros((days, 1), bool); flags[4:10, 0] = True          # flagged on days 4 to 9
    appear, repair = np.array([2]), np.array([8])                      # exists on days 2 to 7
    count = M.cell_counts(appear, repair, np.array([0]), days, 1)
    r = M.score_flags(flags, count, appear, repair, np.array([0]), np.array([True]), np.array([True]))
    assert r["detect_route"]["median"] == 2.0 and r["detect_route"]["never"] == 0.0
    assert r["fa_cell_days"] == 2                                      # days 8 and 9: flagged, nothing there
    assert r["repair"]["n"] == 1 and r["repair"]["median"] == 2.0      # last pothole gone on day 8, flag drops on day 10
    assert r["flagged_cell_days"] == 6


def test_cell_appearance_events_use_visible_potholes_only():
    days = 12
    appear, repair = np.array([2, 6]), np.array([5, 12])             # visible one on days 2-4, then an off-route one from day 6
    cell = np.array([0, 0]); onr = np.array([True, False])
    count = M.cell_counts(appear, repair, cell, days, 1)
    cov_ = M.cell_counts(appear[onr], repair[onr], cell[onr], days, 1)
    late = np.zeros((days, 1), bool); late[4:8, 0] = True              # flagged on day 4, after the pothole is there since day 2
    r = M.score_flags(late, count, appear, repair, cell, onr, np.array([True]), cov_)
    assert r["appear"]["n"] == 1 and r["appear"]["median"] == 2.0      # appears day 2, flagged day 4
    miss = np.zeros((days, 1), bool); miss[5:, 0] = True               # flagged only after the visible pothole is repaired (day 5)
    r2 = M.score_flags(miss, count, appear, repair, cell, onr, np.array([True]), cov_)
    assert r2["appear"]["n"] == 1 and r2["appear"]["never"] == 1.0
    already = np.ones((days, 1), bool)
    assert M.score_flags(already, count, appear, repair, cell, onr, np.array([True]), cov_)["appear"]["median"] == 0.0


def test_score_flags_never_detected_off_route_and_new_only():
    days = 10
    appear, repair = np.array([0, 3, 3]), np.array([9, 9, 9])          # first exists from day 0 (not scored), two new
    cell = np.array([0, 0, 1]); onr = np.array([True, True, False])
    count = M.cell_counts(appear, repair, cell, days, 2)
    flags = np.zeros((days, 2), bool); flags[5:, 0] = True              # only cell 0 is ever flagged
    r = M.score_flags(flags, count, appear, repair, cell, onr, np.array([True, True]))
    assert r["detect_route"]["n"] == 1 and r["detect_route"]["median"] == 2.0     # the covered new one
    assert r["detect_all"]["n"] == 2 and r["detect_all"]["never"] == 0.5          # the cell-1 pothole is never found
    assert r["fa_cell_days"] == 1                                       # day 9: flagged, both potholes of cell 0 repaired


def test_repair_event_needs_a_flag_and_ignores_refilled_cells():
    days = 12
    appear, repair = np.array([0, 6]), np.array([4, 12])               # cell empties on day 4, a new pothole comes on day 6
    count = M.cell_counts(appear, repair, np.array([0, 0]), days, 1)
    flags = np.ones((days, 1), bool)                                    # never cleared
    r = M.score_flags(flags, count, appear, repair, np.array([0, 0]), np.array([True, True]), np.array([True]))
    assert r["repair"]["n"] == 1 and r["repair"]["never"] == 1.0
    none = M.score_flags(np.zeros((days, 1), bool), count, appear, repair, np.array([0, 0]), np.array([True, True]), np.array([True]))
    assert none["repair"]["n"] == 0                                     # nothing was flagged, so nothing to clear


def test_match_threshold_closest_and_ties_larger():
    assert M.match_threshold({0.2: 900, 0.5: 400, 0.9: 100}, 380) == 0.5
    assert M.match_threshold({0.2: 300, 0.5: 500}, 400) == 0.5


def test_constants():
    assert C.MATCH_FA_THRESHOLD in C.MAP_THRESHOLD_GRID and C.MAP_PRIOR in C.MAP_PRIOR_SWEEP
    assert C.BASELINE_HDBSCAN == (3, 3) and C.BASELINE_DECAY_PER_DAY == 0.1


def test_load_coverage_roundtrip(tmp_path):
    pieces = pd.DataFrame({"piece_id": [0, 1, 2], "cell_res9": ["a", "a", "b"]})
    pd.DataFrame({"piece_id": [0, 1, 2], "T_wd": [4.0, 0, 2], "T_sat": [4.0, 0, 2], "T_sun": [4.0, 0, 2]}).to_csv(tmp_path / "piece_trips.csv.gz", index=False)
    pd.DataFrame({"cell": ["a", "b"], "N_wd": [10, 2], "N_sat": [10, 2], "N_sun": [10, 2], "Lbar_m": [300.0, np.nan]}).to_csv(tmp_path / "cover_cells_res9.csv.gz", index=False)
    pd.DataFrame({"piece_id": [0], "stay": [0.7], "alt_cell": ["c"]}).to_csv(tmp_path / "jitter_res9_sd5.csv.gz", index=False)
    cov = P.load_coverage(9, 5.0, pieces, tmp_path)
    assert list(cov["cells"]) == ["a", "b", "c"] and cov["N"][0].tolist() == [10, 2, 0]
    assert cov["f"][0, 0] == pytest.approx(0.4) and cov["f"][1, 0] == 0 and cov["f"][2, 0] == 1.0     # capped at 1
    assert cov["stay"].tolist() == [0.7, 1.0, 1.0] and cov["alt"].tolist() == [2, -1, -1]
    assert cov["Lbar_m"][1] == 300.0                                                                  # missing length: the median


def test_summarise_median_with_never_counted_as_cap():
    d, ok = np.array([1.0, 2.0, 3.0, 99.0]), np.array([True, True, True, False])
    s = M.summarise(d, ok, cap=365.0)
    assert s["median"] == 2.0 and s["never"] == 0.25 and s["median_cens"] == 2.5
    s2 = M.summarise(np.array([5.0, 0.0, 0.0]), np.array([True, False, False]), cap=365.0)
    assert s2["median_cens"] == 365.0 and s2["median"] == 5.0

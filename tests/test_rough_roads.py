import json

import numpy as np
import pandas as pd
import pytest

from irat import config as C
from irat import hard_misses as H
from irat import sim_eval as E
from irat import sim_map as M
from irat import sim_passes as P
from irat import sim_run as R
from test_repeated_misses import GRID, SmallCity, potholes, small_cov

HAVE_RESULT = (C.ROUGH_RESULTS / "summary_53.json").exists()


def test_candidates_have_the_right_number_and_lie_on_routes():
    route = np.array([True] * 40 + [False] * 10)
    sets = {s: H.rough_candidates(5, route, s) for s in C.ROUGH_SHARES}
    assert [int(sets[s].sum()) for s in C.ROUGH_SHARES] == [0, 2, 4, 8, 16]
    assert not any((v & ~route).any() for v in sets.values()) and not (sets[0.1] & ~sets[0.4]).any()
    assert np.array_equal(sets[0.2], H.rough_candidates(5, route, 0.2)) and not np.array_equal(sets[0.4], H.rough_candidates(6, route, 0.4))
    assert H.rough_candidates(5, np.zeros(3, bool), 0.4).sum() == 0
    with pytest.raises(ValueError):
        H.rough_candidates(5, route, 1.5)


def test_rough_state_by_hand():
    count = np.array([[0, 1, 1], [2, 0, 1], [0, 0, 0]])
    cand = np.array([True, True, False])
    assert H.rough_state("patched_smooth", cand, count).tolist() == [[False, True, False], [True, False, False], [False, False, False]]
    assert H.rough_state("stays_rough", cand, count).tolist() == [[True, True, False]] * 3
    with pytest.raises(ValueError):
        H.rough_state("other", cand, count)
    assert H.false_rates(np.array([True, False]), 0.52, 14.3).tolist() == [14.3, 0.52]


def test_false_alarms_start_and_stop_with_the_rough_days():
    cov = small_cov(n_trips=4000, lbar=100.0)
    fa = np.zeros((30, 1))
    fa[10:20] = 14.3
    r = P.simulate_passes(1, potholes(0), cov, share=1.0, days=30, fa_by_day=fa)
    e = r["n_events"][:, 0]
    q = 1 - np.exp(-14.3 * 0.1)
    assert e[:10].sum() == 0 and e[20:].sum() == 0
    assert e[10:20].sum() / 40000 == pytest.approx(q, abs=0.01) and np.abs(e[10:20] / 4000 - q).max() < 0.05
    assert np.array_equal(r["n_seen"], r["n_events"])


def test_every_day_and_cell_uses_its_own_rate():
    ct = pd.DataFrame({"cell": ["a", "b"], "N_wd": 4000, "N_sat": 4000, "N_sun": 4000, "Lbar_m": [1000.0, 200.0]})
    cov = P.build_coverage(9, ["a", "b"], np.full((2, 3), 4000.0), ct, np.ones(2), np.array([None, None], dtype=object))
    fa = np.array([[0.1, 14.3], [0.52, 0.52], [2.0, 0.0]])
    r = P.simulate_passes(3, potholes(0), cov, share=1.0, days=3, fa_by_day=fa)
    assert np.abs(r["n_events"] / 4000 - (1 - np.exp(-fa * np.array([1.0, 0.2])))).max() < 0.03


def test_rate_drops_on_the_repair_day():
    cov = small_cov(n_trips=4000, lbar=1000.0)
    city = potholes(1, appear=5, repair=9)
    opt = H.RoughRoads(1.0, "patched_smooth")
    fa = opt(1, city, cov, R.default_cfg(fa=0.0), days=15)["fa_by_day"]
    assert np.flatnonzero(fa[:, 0]).tolist() == [5, 6, 7, 8] and opt.info == dict(rough_share_real=pytest.approx(4 / 15), rough_empty_share_real=0.0)
    r = P.simulate_passes(1, city, cov, share=1.0, d=0.0, days=15, fa_by_day=fa)
    assert np.flatnonzero(r["n_events"][:, 0]).tolist() == [5, 6, 7, 8]
    opt = H.RoughRoads(1.0, "stays_rough")
    assert (opt(1, city, cov, R.default_cfg(), days=15)["fa_by_day"] == 14.3).all() and opt.info["rough_empty_share_real"] == pytest.approx(11 / 15)


def test_constant_rate_equals_the_ordinary_simulator():
    cov, t = small_cov(lbar=300.0), potholes(6, 2, 40)
    a = P.simulate_passes(4, t, cov, days=60, repeat_share=1.0, repeat_p=0.3)
    b = P.simulate_passes(4, t, cov, days=60, repeat_share=1.0, repeat_p=0.3, fa_by_day=np.full((60, 1), C.SIM_FA_PER_KM))
    assert all(np.array_equal(a[k], b[k]) for k in ("n_pass", "n_seen", "n_events")) and a["diag"] == b["diag"]


def test_bad_rates_are_refused():
    for bad in (np.zeros((4, 1)), np.full((5, 1), -1.0), np.full((5, 1), np.nan)):
        with pytest.raises(ValueError):
            P.simulate_passes(1, potholes(1), small_cov(), days=5, fa_by_day=bad)


@pytest.mark.parametrize("version", C.ROUGH_VERSIONS)
def test_no_rough_roads_gives_the_ordinary_scores(version):
    city, cfg = SmallCity(), R.default_cfg()
    plain = pd.DataFrame(R.run_seed(2, cfg, city, GRID))
    pd.testing.assert_frame_equal(plain, pd.DataFrame(R.run_seed(2, cfg, city, GRID, pass_options=H.RoughRoads(0.0, version))))


def test_map_keeps_believing_the_good_road_rate(monkeypatch):
    seen = []
    real = M.map_posterior
    monkeypatch.setattr(M, "map_posterior", lambda n, s, q, *a: seen.append(q) or real(n, s, q, *a))
    city = SmallCity()
    R.run_seed(2, R.default_cfg(), city, dict(map=[0.5]), pass_options=H.RoughRoads(0.4, "stays_rough"))
    assert np.allclose(seen[0], 1 - np.exp(-0.52 * city._cov["Lbar_m"] / 1000))


def test_rough_roads_add_false_alarms_to_empty_cells_only_when_they_stay_rough():
    city, cfg = SmallCity(), R.default_cfg()
    fa = {v: pd.DataFrame(R.run_seed(2, cfg, city, GRID, pass_options=H.RoughRoads(0.4, v))).set_index("method")["fa_cell_days"] for v in C.ROUGH_VERSIONS}
    plain = pd.DataFrame(R.run_seed(2, cfg, city, GRID)).set_index("method")["fa_cell_days"]
    assert fa["stays_rough"]["map"] > fa["patched_smooth"]["map"] and fa["stays_rough"]["map"] > plain["map"]


@pytest.mark.skipif(not HAVE_RESULT, reason="run scripts/53_rough_roads.py first")
def test_saved_result_53_follows_its_rule():
    s = json.loads((C.ROUGH_RESULTS / "summary_53.json").read_text())
    t = pd.read_csv(C.ROUGH_RESULTS / "compare_53.csv")
    assert s["problems"] == [] and s["seeds"] == list(C.SIM_SEEDS_NEW)
    assert len(t) == len(C.ROUGH_VERSIONS) * len(C.ROUGH_SHARES) * len(E.BASELINES) * len(C.EVAL_METRICS)
    for (version, variant, base), g in t.groupby(["version", "variant", "baseline"]):
        assert E.verdict({r.metric: (r.diff, r.low, r.high) for r in g.itertuples()}) == s["verdicts"][variant][base]

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from irat import chicago_replay as G
from irat import config as C
from irat import fair_baselines as F
from irat import real_rates as Q
from irat import sim_map as M
from irat import spot_test as T


def test_seeds_and_years_are_kept_apart():
    assert not set(G.TEST_SEEDS) & (set(G.SPENT) | set(C.SIM_SEEDS_TUNE)) and len(G.TEST_SEEDS) == 20 and G.TUNE_YEAR not in G.TEST_YEARS
    G.check_seeds(C.SIM_SEEDS_TUNE, [2021], "tune")
    G.check_seeds(G.TEST_SEEDS, G.TEST_YEARS, "test")
    for seeds, years, stage in (([1], [2022], "tune"), ([281], [2021], "test"), ([1], [2022], "test"), ([281], [2021], "tune"), ([261], [2022], "test"), ([], [2022], "test"), ([1], [], "tune")):
        with pytest.raises(ValueError):
            G.check_seeds(seeds, years, stage)


def test_the_calendar_is_put_back_even_after_an_error():
    before = C.SIM_START_DATE, C.SIM_DAYS
    with G.calendar(2024):
        assert (C.SIM_START_DATE, C.SIM_DAYS) == ("2024-01-01", 366)
    with pytest.raises(RuntimeError):
        with G.calendar(2022):
            raise RuntimeError
    assert (C.SIM_START_DATE, C.SIM_DAYS) == before


def test_every_case_has_its_own_name_and_a_tuned_setting():
    names = [w["name"] for w in G.TEST_WORLDS]
    tuned = {w["name"] for w in G.TUNE_WORLDS}
    assert len(names) == len(set(names)) == 13 and all(w["tuned"] in tuned for w in G.TEST_WORLDS) and G.MAIN_WORLD in tuned
    assert all(G.HEAD in G.variants_of(w) and G.RIVAL in G.variants_of(w) for w in G.TEST_WORLDS)
    assert {w["name"] for w in G.DECIDING_WORLDS} == {n for n in names if G.variants_of(next(w for w in G.TEST_WORLDS if w["name"] == n)) == G.VARIANTS}


def fake_year(seed=5, days=60, ncell=20, n=300):
    rng = np.random.default_rng(seed)
    y = Q.RealYear.__new__(Q.RealYear)
    y.seed, y.appear = seed, np.maximum(rng.integers(-10, days, n), 0)
    y.repair, y.cell_idx = y.appear + rng.integers(1, 15, n), rng.integers(0, ncell, n)
    y.route_cell = rng.random(ncell) < 0.7
    y.on_route = (rng.random(n) < 0.6) & y.route_cell[y.cell_idx]
    on = y.on_route
    y.count = M.cell_counts(y.appear, y.repair, y.cell_idx, days, ncell)
    y.count_cov = M.cell_counts(y.appear[on], y.repair[on], y.cell_idx[on], days, ncell)
    y.cell_days, y.empty = days * int(y.route_cell.sum()), int((y.count[:, y.route_cell] == 0).sum())
    return y, rng.random((days, ncell)) < 0.4


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_scores_per_cell_add_up_to_the_full_scores(seed):
    y, flags = fake_year(seed)
    full, total = y.score_flags(flags), dict(zip(G.PARTS, G.cell_parts(flags, y).sum(axis=1)))
    assert total["false"] == full["fa_cell_days"]
    for k, (a, b) in G.RATIOS.items():
        assert total[a] / total[b] == pytest.approx(full[k])


def test_the_bootstrap_returns_the_plain_scores_with_equal_weights():
    y, flags = fake_year()
    parts = np.stack([G.cell_parts(flags, y), G.cell_parts(~flags, y)])
    idx = np.arange(parts.shape[2]) % 4
    blocks = G.by_block(parts, idx, 4)
    assert (blocks.sum(axis=2) == parts.sum(axis=2)).all()
    out = G.boot_scores(blocks, np.array([[1.0, 0.0], [0.0, 1.0]]), np.ones((2, 4)))
    for i, f in enumerate((flags, ~flags)):
        full = y.score_flags(f)
        assert out["found_share"][i] == pytest.approx(full["found_share"]) and out["skill"][i] == pytest.approx(full["skill"])


def test_an_empty_draw_is_skipped_and_not_divided_by_zero():
    out = G.boot_scores(np.zeros((1, len(G.PARTS), 2)), np.ones((3, 1)), np.ones((3, 2)))
    assert np.isnan(out["false_share"]).all() and G.interval(out["false_share"])["skipped"] == 3
    assert G.interval(np.array([0.0, 1.0, np.nan]))["skipped"] == 1


def test_draws_keep_the_number_of_blocks():
    w = G.draw_weights(np.random.default_rng(1), 50, 7)
    assert w.shape == (50, 7) and (w.sum(axis=1) == 7).all()


class SmallCity(G.City):
    def __init__(self, table):
        self.table = table


def small_table():
    d = pd.to_datetime
    return pd.DataFrame(dict(piece_idx=[0, 1, 2], created_date=d(["2021-01-10", "2020-12-01", "2021-03-01"]), closed_date=d(["2022-01-10", "2021-01-05", "2021-12-01"]), batch_closing=[False, False, True]))


def test_the_caps_shorten_the_repair_day_and_drop_nothing():
    city = SmallCity(small_table())
    for reading, want in (("cap_180", [189, 4, 239]), ("cap_90", [99, 4, 149]), ("cap_30", [39, None, 89]), ("as_recorded", [374, 4, 334])):
        t = city.truth(2021, reading)
        assert dict(zip(t["piece_idx"], t["repair_day"])) == {i: v for i, v in enumerate(want) if v is not None}
    assert city.truth(2021, "cap_180", "batch")["repair_day"].tolist() == [189, 4, 89]


def test_the_bengaluru_settings_are_carried_over_at_the_same_effort(tmp_path):
    base = {T.label(v): dict(param=f"p{v[1]}") for v in T.VARIANTS}
    path = tmp_path / "lock.json"
    path.write_text(json.dumps(dict(settings={T.MAIN: base})))
    got = G.carried_over(path)
    assert got["M3|100|0.1"]["param"] == "p200" and got["S2|50|0"]["param"] == "p100" and got["M2|200|0.1"]["param"] == "p400" and got["S1|0|0"]["param"] == "p0"


def tables(useful, verdict):
    names = [G.world(r, 0.5)["name"] for r in G.DECIDING]
    m = pd.DataFrame([dict(world=n, source="own", method="M3", checks=100, error=0.1, year=y, useful=True) for n in names for y in G.TEST_YEARS])
    c = m.drop(columns=["useful", "method"]).assign(verdict="WIN")
    m.loc[4, "useful"], c.loc[2, "verdict"] = useful, verdict
    return m, c


def test_one_failed_year_or_reading_stops_the_claim():
    assert all(G.claims(*tables(True, "WIN")).values())
    assert list(G.claims(*tables(False, "MIXED")).values()) == [False, False]
    m, c = tables(True, "WIN")
    with pytest.raises(ValueError):
        G.claims(m.iloc[1:], c)

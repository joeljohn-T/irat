import io
import sys
import tokenize
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from irat import config as C
from irat import fairness_spots as A
from irat import sim_passes as P
from irat import spot_test as T
from irat import spots as K
from irat import spots_fast as X


def small_year(trips, appear, repair, n=80):
    trips = np.tile(np.asarray(trips, float), (n, 1))
    cov = dict(cells=["a"], N=trips[:1].T.astype(int), Lbar_m=np.array([25.0 * n]), piece_cell=np.zeros(n, int))
    truth = pd.DataFrame(dict(piece_idx=np.arange(n), appear_day=appear, repair_day=repair))
    inp = SimpleNamespace(pieces=pd.DataFrame(dict(edge_id=np.zeros(n, int), length_m=np.full(n, 25.0))))
    cfg = dict(fa=1e-6, d=0.6, gps_sd=0.0, share=0.05)
    return K.SpotYear(3, 0.0, cfg, inp, K.Roads(inp, cov, trips), SimpleNamespace(cov=cov), truth, np.full(n, 0.6))


def test_a_repaired_pothole_is_not_seen_any_more():
    y = small_year([200, 200, 200], 50, 120)
    assert y.n_seen[:50].sum() == 0 and y.n_seen[120:].sum() == 0
    assert y.n_seen[50:120].sum() / y.n_pass[50:120].sum() == pytest.approx(0.6, abs=0.02)
    assert y.hole[50:120].all() and not y.hole[:50].any() and not y.hole[120:].any()


def test_each_day_uses_the_timetable_of_its_own_kind():
    y = small_year([400, 100, 20], 0, 400)
    kind = P.day_types(C.SIM_START_DATE, C.SIM_DAYS)
    assert [y.n_pass[kind == k].mean() for k in range(3)] == pytest.approx([20.0, 5.0, 1.0], rel=0.05)


def random_scores(days=40, n=60, ncell=12, seed=2):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, (days, n)).astype(np.float32), rng.random((days, n)) < 0.3, rng.integers(0, ncell, n), ncell


def test_only_m3_and_s2_wait_for_a_confirmed_spot():
    score, hole, cell, ncell = random_scores()
    score = np.abs(score)
    world = SimpleNamespace(seed=1, candidates=lambda kind, source, lowest: X.Candidates(score, lowest, hole, cell, ncell))
    wanted = [(m, 5, 0.1, (1e6, 0.6) if m[0] == "M" else (3, 1, 0.4)) for m in ("M2", "M3", "S2", "S2b")]
    got = {key[0]: flags for key, flags, _ in T.World.results(world, wanted)}
    for a, b, level in (("M2", "M3", X.map_level(0.6)), ("S2b", "S2", X.share_level(0.4))):
        shown, proven, _, _ = X.scan(X.Candidates(score, level, hole, cell, ncell), level, 5, 0.1, 1)
        assert not np.array_equal(shown, proven)
        assert np.array_equal(got[a], shown) and np.array_equal(got[b], proven)


class SmallWorld:
    def __init__(self, seed, placement, share, inp, trips):
        rng = np.random.default_rng(7)
        self.days, npiece, ncell = C.SIM_DAYS, 60, 12
        use = np.arange(npiece) % 3 != 0
        piece_cell = np.arange(npiece) // 5
        spots = int(use.sum())
        self.roads = SimpleNamespace(of_piece=np.where(use, np.cumsum(use) - 1, -1), n=spots, cell=piece_cell[use])
        self.piece = rng.integers(0, npiece, 300)
        appear = rng.integers(0, 300, 300)
        repair = appear + rng.integers(1, 60, 300)
        cell_idx = piece_cell[self.piece]
        self.year = SimpleNamespace(route_cell=np.ones(ncell, bool), appear=appear, repair=repair, cell_idx=cell_idx, on_route=use[self.piece], count=np.zeros((self.days, ncell), int))
        self.score, self.hole = np.abs(rng.normal(0, 1, (self.days, spots))).astype(np.float32), rng.random((self.days, spots)) < 0.4
        self.ncell = ncell
        self.spot = SimpleNamespace(cells=self.cells)
        self.light = SimpleNamespace(score=lambda flags: dict(false_share=0.0, found_share=0.0))

    def cells(self, spots):
        out = np.zeros((self.days, self.ncell), bool)
        for t in range(self.days):
            out[t, self.roads.cell[spots[t]]] = True
        return out

    def candidates(self, method, source, lowest):
        return X.Candidates(self.score, lowest, self.hole, self.roads.cell, self.ncell)


def test_the_strict_count_and_the_checks_per_ward(monkeypatch):
    monkeypatch.setattr(A, "World", SmallWorld)
    monkeypatch.setattr(A, "CHECKS", 6)
    ward_of_piece = np.arange(60) // 20
    data = dict(inp=None, trips=None, order=np.array([4, 8, 9]), ward_of_piece=ward_of_piece, hazard=dict(P2=np.zeros(3)))
    settings = dict(M3="(1000000.0, 0.7)", S2="(3, 1, 0.9)")
    wards, city = A.run_world(1, "P2", 0.5, settings, data)
    w = SmallWorld(1, "P2", 0.5, None, None)
    level = X.map_level(0.7)
    proven, asked = A.confirmed_spots(w.candidates("M3", 1e6, level), level, 6, A.ERROR, 1)
    flags = w.cells(proven)
    y, last = w.year, np.minimum(w.year.repair, w.days)
    known = np.array([flags[a:b, c].any() for a, b, c in zip(y.appear, last, y.cell_idx)])
    f0 = city[(city["method"] == "M3") & (city["mode"] == "F0")].iloc[0]
    assert f0["known"] == known.sum() and f0["known_strict"] == (known & y.on_route).sum() < known.sum() < (known | y.on_route).sum()
    own = np.bincount(ward_of_piece[w.roads.of_piece >= 0], weights=asked, minlength=3)
    rows = wards[(wards["method"] == "M3") & (wards["mode"] == "F0")]
    assert rows["checks"].tolist() == own.tolist() and rows["ward_no"].tolist() == [4, 8, 9]


def test_no_comments_or_docstrings():
    text = Path(__file__).read_text(encoding="utf-8")
    assert not [t for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type == tokenize.COMMENT]

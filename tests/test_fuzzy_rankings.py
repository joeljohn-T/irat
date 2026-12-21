import importlib.util
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import kendalltau

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rank32", ROOT / "scripts" / "32_rankings.py")
r32 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r32)
from irat import config as C
from irat import fuzzy as F


def test_crisp_weights_from_matrix():
    m = np.asarray(C.AHP_PAIRWISE)
    w = (m / m.sum(axis=0)).mean(axis=1)
    assert np.allclose(w, [0.571, 0.286, 0.143], atol=0.0006)


@pytest.mark.parametrize("spread, expected", [(0.5, [1.0, 0.0, 0.0]), (1.0, [0.678, 0.322, 0.0]), (2.0, [0.529, 0.354, 0.117])])
def test_chang_weights(spread, expected):
    assert np.allclose(F.chang_weights(C.AHP_PAIRWISE, spread), expected, atol=0.0006)


@pytest.mark.parametrize("spread, expected", [(1.0, [0.552, 0.299, 0.150]), (0.5, [0.567, 0.288, 0.144]), (2.0, [0.556, 0.295, 0.149])])
def test_buckley_weights(spread, expected):
    assert np.allclose(F.buckley_weights(C.AHP_PAIRWISE, spread), expected, atol=0.0006)


def test_fuzzy_weights_sum_to_one():
    for s in (0.5, 1.0, 2.0):
        assert F.chang_weights(C.AHP_PAIRWISE, s).sum() == pytest.approx(1)
        assert F.buckley_weights(C.AHP_PAIRWISE, s).sum() == pytest.approx(1)


def test_fuzzy_matrix_shape_and_reciprocals():
    m = F.fuzzy_matrix(C.AHP_PAIRWISE, 1.0)
    assert m.shape == (3, 3, 3)
    assert tuple(m[0, 1]) == (1.0, 2.0, 3.0) and tuple(m[0, 2]) == (3.0, 4.0, 5.0)
    assert np.allclose(m[1, 0], (1 / 3, 1 / 2, 1 / 1)) and np.allclose(m[2, 0], (1 / 5, 1 / 4, 1 / 3))
    assert np.all(m[np.arange(3), np.arange(3)] == 1)


def test_equal_matrix_gives_equal_weights():
    ones = np.ones((3, 3))
    assert np.allclose(F.chang_weights(ones, 1.0), 1 / 3)
    assert np.allclose(F.buckley_weights(ones, 1.0), 1 / 3)


def test_weighted_score():
    assert F.weighted_score([[1, 0.5, 0]], [0.5, 0.25, 0.25])[0] == pytest.approx(0.625)


def test_topsis_hand_worked():
    x = np.array([[3.0, 4.0], [0.0, 0.0]])
    w = np.array([0.5, 0.5])
    got = F.topsis_score(x, w)
    assert got[0] == pytest.approx(1.0) and got[1] == pytest.approx(0.0)


def test_topsis_middle_value():
    x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    got = F.topsis_score(x, np.array([0.6, 0.4]))
    assert got[2] == pytest.approx(1.0) and got[0] > got[1]
    assert np.all((got >= 0) & (got <= 1))


def test_topsis_guards():
    same = F.topsis_score(np.ones((4, 3)), np.array([0.5, 0.3, 0.2]))
    assert np.all(same == 0.5)
    zeros = F.topsis_score(np.zeros((3, 3)), np.array([0.5, 0.3, 0.2]))
    assert np.all(zeros == 0.5)
    assert len(F.topsis_score(np.zeros((0, 3)), np.array([0.5, 0.3, 0.2]))) == 0


def test_harm_score():
    assert F.harm_score([0.5], [1.0], [0.4])[0] == pytest.approx(0.2)
    assert np.isnan(F.harm_score([0.5], [1.0], [np.nan])[0])


def test_top_count():
    assert F.top_count(100) == 10 and F.top_count(3) == 1 and F.top_count(0) == 0


def test_topk_weights_no_ties():
    w = F.topk_weights([0.1, 0.9, 0.5, 0.7], 2)
    assert list(w) == [0, 1, 0, 1]


def test_topk_weights_ties_fractional():
    w = F.topk_weights([0.9, 0.5, 0.5, 0.5, 0.1], 2)
    assert w[0] == 1 and w[4] == 0 and w[1:4].sum() == pytest.approx(1.0) and np.allclose(w[1:4], 1 / 3)
    assert w.sum() == pytest.approx(2)


def test_topk_weights_all_tied_and_edges():
    assert np.allclose(F.topk_weights(np.ones(10), 3), 0.3)
    assert F.topk_weights([1, 2], 0).sum() == 0
    assert len(F.topk_weights([], 3)) == 0
    assert F.topk_weights([1, 2, 3], 10).sum() == pytest.approx(3)


def test_overlap():
    a = F.topk_weights([5, 4, 3, 2, 1], 2)
    assert F.overlap(a, a) == 1.0
    assert F.overlap(a, F.topk_weights([1, 2, 3, 4, 5], 2)) == 0.0
    assert F.overlap(a, F.topk_weights([5, 1, 2, 4, 3], 2)) == pytest.approx(0.5)
    assert np.isnan(F.overlap(np.zeros(3), a[:3]))


def test_overlap_same_scores_with_ties_is_one():
    s = np.array([3, 2, 2, 2, 1.0])
    a = F.topk_weights(s, 2)
    assert F.overlap(a, F.topk_weights(s.copy(), 2)) == 1.0


def test_tau_b_matches_scipy_and_brute_force():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 4, 40).astype(float)
    b = rng.integers(0, 4, 40).astype(float)
    conc = disc = ta = tb = 0
    for i, j in combinations(range(40), 2):
        da, db = np.sign(a[i] - a[j]), np.sign(b[i] - b[j])
        conc += da * db > 0
        disc += da * db < 0
        ta += da != 0
        tb += db != 0
    brute = (conc - disc) / np.sqrt(ta * tb)
    assert F.tau_b(a, b) == pytest.approx(brute) and F.tau_b(a, b) == pytest.approx(kendalltau(a, b)[0])


def test_tau_b_guards():
    assert np.isnan(F.tau_b([1, 1, 1], [1, 2, 3]))
    assert np.isnan(F.tau_b([1], [1]))
    assert F.tau_b([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)


def test_verdict():
    assert F.verdict(0.85, 0.95, 0.8) == "SAME LIST"
    assert F.verdict(0.5, 0.7, 0.8) == "DIFFERENT LIST"
    assert F.verdict(0.7, 0.9, 0.8) == "UNCLEAR"
    assert F.verdict(np.nan, 0.9, 0.8) == "NOT COMPUTED"


def test_ward_groups_and_resample():
    ward = np.array([1, 1, 2, 3, 3, 3])
    g = r32.ward_groups(ward, np.arange(6))
    assert {k: list(v) for k, v in g.items()} == {1: [0, 1], 2: [2], 3: [3, 4, 5]}
    idx = r32.resample(g, np.random.default_rng(1))
    assert set(ward[idx]) <= {1, 2, 3}
    g2 = r32.ward_groups(ward, np.array([0, 2, 5]))
    assert sorted(g2) == [1, 2, 3] and len(g2[3]) == 1


def test_seed_scores_and_chang_ignores_confidence():
    import pandas as pd
    p = pd.DataFrame({"S": [0.25, 1.0, 0.5], "T": [1.0, 0.33, 0.67], "R": [0.5, 1.0, np.nan]})
    for s in C.CONF_SEEDS:
        p[f"conf_s{s:02d}"] = np.linspace(0.4, 0.8, 3) * (1 + 0.01 * s)
    w, sc = r32.seed_scores(p, [1, 2])
    assert np.array_equal(sc[1]["chang"], sc[2]["chang"])
    assert not np.array_equal(sc[1]["crisp"], sc[2]["crisp"])
    assert np.isnan(sc[1]["harm"][2]) and sc[1]["harm"][0] == pytest.approx(0.125)
    assert sc[1]["crisp"][0] == pytest.approx(0.571 * 0.25 + 0.286 * 1.0 + 0.143 * 0.4 * 1.01)


def test_pair_metrics_identical_lists():
    rng = np.random.default_rng(3)
    s = rng.random(200)
    sc = {"crisp": s, "chang": s.copy(), "buckley": s.copy(), "topsis": s.copy(), "harm": s.copy()}
    out = r32.pair_metrics(sc, np.arange(200), np.arange(200))
    for m in ("chang", "buckley", "topsis", "harm"):
        assert out[m][0] == pytest.approx(1.0) and out[m][1] == pytest.approx(1.0)


def test_sha256(tmp_path):
    f = tmp_path / "x"
    f.write_bytes(b"abc")
    assert r32.sha256(f).startswith("ba7816bf")


def test_constants():
    assert C.FUZZY_SPREAD == 1.0 and C.SAME_LIST_OVERLAP == 0.80 and C.TOP_K == 0.10
    assert "Work Done" in C.FMS_DONE_STATUS and "Assigned" not in C.FMS_DONE_STATUS


def test_float_noise_does_not_split_ties():
    a = 0.25 * 1.0 * 0.6
    b = 0.75 * 1.0 * 0.2
    assert a != b
    s = np.round(np.array([a, b, 0.001]), F.SCORE_DECIMALS)
    assert s[0] == s[1]
    w = F.topk_weights(s, 1)
    assert w[0] == w[1] == pytest.approx(0.5) and w[2] == 0

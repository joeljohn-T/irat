import ast
import importlib.util
import io
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from irat import config as C
from irat import fairness_stats as S

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gaps36", ROOT / "scripts" / "36_measured_gaps.py")
g36 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g36)


def test_corr_rows_matches_scipy_and_blanks_a_constant_row():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(3, 40)), rng.normal(size=(3, 40))
    got = S.corr_rows(x, y)
    for i in range(3):
        assert got[i] == pytest.approx(stats.pearsonr(x[i], y[i])[0])
    flat = np.vstack([np.ones(10), np.arange(10.0)])
    out = S.corr_rows(flat, np.vstack([np.arange(10.0), np.arange(10.0)]))
    assert np.isnan(out[0]) and out[1] == pytest.approx(1.0)


def test_spearman_rows_matches_scipy_with_ties():
    rng = np.random.default_rng(2)
    x = rng.integers(0, 6, size=(4, 60)).astype(float)
    y = x + rng.integers(0, 4, size=(4, 60))
    got = S.spearman_rows(x, y)
    for i in range(4):
        assert got[i] == pytest.approx(stats.spearmanr(x[i], y[i])[0])


def test_weighted_spearman_with_equal_weights_is_spearman_and_weights_matter():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(1, 50)), rng.normal(size=(1, 50))
    assert S.weighted_spearman_rows(x, y, np.ones((1, 50)))[0] == pytest.approx(S.spearman_rows(x, y)[0])
    w = np.ones((1, 50))
    w[0, :5] = 1000.0
    assert S.weighted_spearman_rows(x, y, w)[0] != pytest.approx(S.spearman_rows(x, y)[0])


def test_partial_spearman_removes_a_shared_driver():
    rng = np.random.default_rng(4)
    z = rng.normal(size=300)
    x = z + 0.3 * rng.normal(size=300)
    y = z + 0.3 * rng.normal(size=300)
    assert S.spearman_rows(x[None], y[None])[0] > 0.8
    assert abs(S.partial_spearman_rows(x[None], y[None], z[None])[0]) < 0.2
    rxy, rxz, ryz = (S.spearman_rows(a[None], b[None])[0] for a, b in ((x, y), (x, z), (y, z)))
    assert S.partial_spearman_rows(x[None], y[None], z[None])[0] == pytest.approx((rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2)))


def test_partial_spearman_of_a_control_that_equals_x_is_blank_not_infinite():
    x = np.arange(20.0)[None]
    y = (np.arange(20.0) ** 2)[None]
    out = S.partial_spearman_rows(x, y, x.copy())
    assert np.isnan(out[0]) and not np.isinf(out).any()


def test_group_size_rounds_to_the_nearest_whole_ward_and_never_below_one():
    assert S.group_size(198, 5) == 40 and S.group_size(188, 5) == 38 and S.group_size(10, 5) == 2 and S.group_size(3, 5) == 1


def test_fifths_ratio_by_hand_and_zero_guard():
    t = np.arange(1.0, 11.0)[None]
    y = np.array([[1, 1, 2, 2, 3, 3, 4, 4, 10, 30.0]])
    assert S.fifths_ratio_rows(t, y, 5)[0] == pytest.approx(((30 + 10) / 2) / ((1 + 1) / 2))
    flipped = S.fifths_ratio_rows(-t, y, 5)[0]
    assert flipped == pytest.approx(1 / 20)
    t_up = np.arange(10.0)[None]
    bottom_zero = S.fifths_ratio_rows(t_up, np.array([[0, 0, 1, 1, 1, 1, 1, 1, 5, 5.0]]), 5)
    assert np.isnan(bottom_zero[0]) and not np.isinf(bottom_zero).any()
    top_zero = S.fifths_ratio_rows(t_up, np.array([[5, 5, 1, 1, 1, 1, 1, 1, 0, 0.0]]), 5)
    assert top_zero[0] == 0.0


def test_boot_indices_shape_range_and_seed():
    a = S.boot_indices(30, 50, 7)
    assert a.shape == (50, 30) and a.min() >= 0 and a.max() < 30
    assert (a == S.boot_indices(30, 50, 7)).all() and not (a == S.boot_indices(30, 50, 8)).all()


def test_interval_percentiles_p_value_and_blanks():
    b = np.linspace(-0.5, 0.5, 1001)
    lo, hi, p, nan = S.interval(b, 0.95)
    assert lo == pytest.approx(-0.475, abs=1e-3) and hi == pytest.approx(0.475, abs=1e-3) and nan == 0 and p > 0.9
    allpos = np.full(999, 0.3)
    assert S.interval(allpos, 0.95)[2] == pytest.approx(2 / 1000)
    lo, hi, p, nan = S.interval(np.array([np.nan, 0.1, 0.2, np.nan]), 0.95)
    assert nan == 2 and 0.1 <= lo <= hi <= 0.2
    assert all(np.isnan(v) for v in S.interval(np.array([np.nan, np.nan]), 0.95)[:3])


def test_every_verdict_branch():
    assert S.verdict(-0.4, -0.1, True) == "GAP"
    assert S.verdict(0.1, 0.4, True) == "REVERSE"
    assert S.verdict(-0.2, 0.1, True) == "NO GAP FOUND"
    assert S.verdict(-0.4, 0.0, True) == "NO GAP FOUND" and S.verdict(0.0, 0.4, True) == "NO GAP FOUND"
    assert S.verdict(-0.4, -0.1, False) == "NEGATIVE" and S.verdict(0.1, 0.4, False) == "POSITIVE" and S.verdict(-0.2, 0.1, False) == "NO LINK"
    assert S.verdict(np.nan, 0.1, True) == "UNDEFINED"


def test_holm_by_hand_and_bounds():
    adj = S.holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])
    big = S.holm([0.5, 0.9, 0.8])
    assert big.max() <= 1.0 and (big >= np.array([0.5, 0.9, 0.8])).all()
    assert S.holm([0.2]) == pytest.approx([0.2])


def grid_pairs(n):
    ids = [r * n + c + 1 for r in range(n) for c in range(n)]
    rows = []
    for r in range(n):
        for c in range(n):
            for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < n and 0 <= cc < n:
                    rows.append((r * n + c + 1, rr * n + cc + 1))
    return ids, pd.DataFrame(rows, columns=["ward_no", "neighbour_no"])


def test_row_standardised_rows_sum_to_one_and_islands_are_dropped():
    ids, pairs = grid_pairs(3)
    W, kept = S.row_standardised(pd.concat([pairs, pairs]), ids)
    assert kept == ids and np.allclose(np.asarray(W.sum(axis=1)).ravel(), 1.0)
    W2, kept2 = S.row_standardised(pairs, [1, 3, 9])
    assert kept2 == [] and W2.shape == (0, 0)
    W3, kept3 = S.row_standardised(pairs, [1, 2, 9])
    assert kept3 == [1, 2] and np.allclose(np.asarray(W3.sum(axis=1)).ravel(), 1.0)


def test_moran_finds_a_gradient_and_not_noise():
    ids, pairs = grid_pairs(8)
    gradient = pd.Series([(i - 1) % 8 + 0.01 * i for i in ids], index=ids, dtype=float)
    r = S.moran_test(gradient, pairs, 199, 5)
    assert r["I"] > 0.6 and r["p"] <= 0.01 and r["n"] == 64
    noise = pd.Series(np.random.default_rng(9).normal(size=64), index=ids)
    q = S.moran_test(noise, pairs, 199, 5)
    assert abs(q["I"]) < 0.3 and q["p"] > 0.05
    assert S.moran_test(gradient, pairs, 199, 5)["p"] == r["p"]


def test_moran_blank_for_constant_values_few_wards_and_missing_values():
    ids, pairs = grid_pairs(4)
    const = pd.Series(1.0, index=ids)
    assert np.isnan(S.moran_test(const, pairs, 99, 1)["I"])
    assert np.isnan(S.moran_test(pd.Series([1.0, 2.0], index=[1, 2]), pairs, 99, 1)["I"])
    withnan = pd.Series(np.arange(16.0), index=ids)
    withnan.iloc[0] = np.nan
    r = S.moran_test(withnan, pairs, 99, 1)
    assert r["n"] == 15 and r["dropped"] == 0 and np.isfinite(r["I"])


def fake_table(n=60, seed=0):
    rng = np.random.default_rng(seed)
    lit = rng.uniform(0.6, 0.9, n)
    return pd.DataFrame({"ward_no": np.arange(1, n + 1), "literate_share": lit, "sc_st_share": rng.uniform(0, 0.4, n),
                         "density_per_km2": rng.uniform(1000, 50000, n), "population": rng.uniform(2e4, 9e4, n),
                         "up_with_literacy": lit * 10 + rng.normal(0, 0.05, n), "mostly_blank": np.where(np.arange(n) % 3 == 0, np.nan, rng.normal(size=n))})


def test_gap_row_turns_a_low_literacy_disadvantage_into_a_negative_rho():
    t = fake_table()
    r = g36.gap_row(t, "literate_share", "up_with_literacy", {})
    assert r["rho"] < -0.9 and r["hi"] < 0 and r["verdict"] == "GAP" and r["fifths_ratio"] < 1
    assert r["raw_rho"] > 0.9 and r["rho"] == pytest.approx(-r["raw_rho"])
    assert r["n_wards"] == 60 and r["directional"]


def test_gap_row_leaves_a_trait_without_direction_raw_and_uses_other_words():
    t = fake_table()
    t["same_as_density"] = t["density_per_km2"] * 2
    r = g36.gap_row(t, "density_per_km2", "same_as_density", {})
    assert r["rho"] == pytest.approx(1.0) and r["verdict"] == "POSITIVE" and not r["directional"]


def test_gap_row_drops_blank_measure_values_and_reuses_the_resamples_for_equal_sizes():
    t = fake_table()
    cache = {}
    a = g36.gap_row(t, "sc_st_share", "mostly_blank", cache)
    assert a["n_wards"] == int(t["mostly_blank"].notna().sum()) == 40
    b = g36.gap_row(t, "literate_share", "mostly_blank", cache)
    assert list(cache) == [40] and b["n_wards"] == 40


def test_gap_row_main_rows_get_partial_and_weighted_columns_only_for_the_primary_trait():
    t = fake_table()
    t["complaints_per_road_km"] = t["sc_st_share"] * -5 + np.random.default_rng(1).normal(0, 0.05, len(t))
    r = g36.gap_row(t, C.FAIR_PRIMARY_TRAIT, "complaints_per_road_km", {})
    assert np.isfinite(r["rho_partial_density"]) and np.isfinite(r["rho_weighted_population"]) and r["verdict"] == "GAP"
    other = g36.gap_row(t.assign(complaints_per_road_km=t["literate_share"]), "literate_share", "complaints_per_road_km", {})
    assert np.isnan(other["rho_partial_density"]) and np.isnan(other["holm_p"])


def test_config_traits_and_measures_are_consistent():
    assert C.FAIR_PRIMARY_TRAIT == C.FAIR_TRAITS[0]
    assert set(C.FAIR_TRAITS) == set(C.FAIR_DISADVANTAGED_HIGH)
    allm = C.FAIR_MEASURES_MAIN + C.FAIR_MEASURES_SECOND + C.FAIR_MEASURES_DESCRIPTIVE
    assert len(allm) == len(set(allm)) == 11
    assert g36.group_of(C.FAIR_MEASURES_MAIN[0]) == "main" and g36.group_of(C.FAIR_MEASURES_DESCRIPTIVE[0]) == "descriptive"
    assert g36.orientation("sc_st_share") == (1.0, True) and g36.orientation("literate_share") == (-1.0, True) and g36.orientation("population") == (1.0, False)
    assert C.FAIR_QUANTILES == 5 and C.MORAN_PERM >= 999 and C.BOOTSTRAP_N == 1000


def test_no_comments_or_docstrings_in_the_new_code():
    for p in (ROOT / "irat" / "fairness_stats.py", ROOT / "scripts" / "36_measured_gaps.py", Path(__file__)):
        src = p.read_text()
        assert tokenize.COMMENT not in [t.type for t in tokenize.generate_tokens(io.StringIO(src).readline)]
        assert not [n for n in ast.walk(ast.parse(src)) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(n)]

"""Phase 5: script 30 (Chicago to Bengaluru transfer). No downloads and no complaint data: hand-made tables."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("transfer30", ROOT / "scripts" / "30_bengaluru_transfer.py")
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)


def small(M, months):
    units = np.arange(len(M))
    rain = np.zeros((len(M), len(months), 2))
    rain[:, :, 0] = np.arange(len(months))
    A = sparse.csr_matrix(np.ones((len(M), len(M))) - np.eye(len(M)))
    return s.table(M, rain, np.ones((len(M), 6)), months, A, units)


def test_shared_features():
    assert len(s.FEATURES) == 23 and "freeze_thaw_days" not in s.FEATURES and "month_of_year" not in s.SCALED
    assert s.month_range("2020-02", "2020-04") == ["2020-02", "2020-03", "2020-04"]


def test_target_is_the_next_month_and_no_feature_reads_the_future():
    months = s.month_range("2020-02", "2020-07")
    M = np.array([[1, 2, 3, 4, 5, 6], [0, 0, 1, 0, 0, 2]], float)
    d = small(M, months)
    first = d[(d["unit"] == 0) & (d["target_month"] == "2020-03")].iloc[0]
    assert first["n_t"] == 1 and first["y_count"] == 2 and first["nb_n_t"] == 0 and first["rain_mm"] == 0
    assert len(d) == 2 * 5 and (d["y_any"] == (d["y_count"] >= 1)).all()
    later = M.copy()
    later[:, 4:] = 999
    a, c = small(M, months), small(later, months)
    upto = a["target_month"] <= months[4]                                   # features of months up to months[3]
    pd.testing.assert_frame_equal(a.loc[upto, s.FEATURES], c.loc[upto, s.FEATURES])


def test_gap_month_is_never_a_target():
    months = s.month_range("2018-11", "2019-02")
    M = np.array([[1, np.nan, np.nan, 4]], float)
    d = s.table(M, np.zeros((1, 4, 2)), np.ones((1, 6)), months, sparse.csr_matrix((1, 1)), ["a"])
    assert list(d["target_month"]) == ["2019-02"]


def test_standardise_uses_the_given_rows_only():
    d = small(np.arange(24, dtype=float).reshape(3, 8), s.month_range("2020-02", "2020-09"))
    fit = d[d["target_month"] <= "2020-06"]
    z = s.standardise(d, fit)
    assert np.isclose(z.loc[fit.index, "n_t"].mean(), 0) and np.isclose(z.loc[fit.index, "n_t"].std(ddof=0), 1)
    changed = d.copy()
    changed.loc[changed["target_month"] > "2020-06", s.SCALED] *= 100
    pd.testing.assert_frame_equal(s.standardise(changed, fit).loc[fit.index], z.loc[fit.index])
    assert (z["km_primary"] == 1).all()                                      # road km are not rescaled
    assert np.isfinite(z["heavy_rain_days"]).all()                           # no spread: centred, no 0/0
    assert z["n_t2"].isna().sum() == d["n_t2"].isna().sum()


def test_spearman():
    assert s.spearman([1, 2, 3], [10, 20, 90]) == pytest.approx(1.0)
    assert s.spearman([3, 2, 1], [1, 2, 3]) == pytest.approx(-1.0)
    assert np.isnan(s.spearman([1, 1, 1], [1, 2, 3]))


def test_compare_and_exit_rule():
    rng = np.random.default_rng(0)
    months = np.repeat(s.month_range("2023-01", "2023-12"), 40)
    y = rng.poisson(rng.gamma(1.0, 2.0, 480)).astype(float)
    rows = pd.DataFrame(dict(target_month=months, y_count=y, y_any=(y > 0).astype(float)))
    preds = {n: (rng.random(480),) * 2 for n in s.MODELS}
    preds["Chicago"] = (y + rng.random(480),) * 2
    metrics, monthly, diffs = s.compare(rows, preds, k=4, n_draws=200)
    m = metrics.set_index("model")
    assert m.loc["Chicago", "spearman"] > 0.9 and len(monthly) == 12 * len(s.MODELS)
    assert s.transfers(diffs)
    preds["Chicago"], preds["B0"] = preds["B0"], preds["Chicago"]
    assert not s.transfers(s.compare(rows, preds, k=4, n_draws=200)[2])
    with pytest.raises(ValueError):
        s.transfers(diffs[diffs["versus"] != "B0"])


def test_ward_neighbours_touch():
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box
    g = gpd.GeoDataFrame(dict(ward_no=[1, 2, 3]),
                         geometry=[box(77.50, 12.9, 77.51, 12.91), box(77.51, 12.9, 77.52, 12.91),
                                   box(77.60, 12.9, 77.61, 12.91)], crs=4326)
    A = s.ward_neighbours(g).toarray()
    assert A[0, 1] == 1 and A[1, 0] == 1 and A[0, 0] == 0 and A[2].sum() == 0


def test_trees_fit_and_repeat():
    rng = np.random.default_rng(1)
    d = pd.DataFrame({c: rng.random(900) for c in s.FEATURES})
    d["y_count"] = rng.poisson(np.exp(2 * d["mean12"]))
    d["y_any"] = (d["y_count"] > 0).astype(int)
    chosen = s.fit_trees(d.iloc[:600], d.iloc[600:])
    p, mu = s.predict_trees(chosen, d.iloc[600:])
    assert p.min() >= 0 and p.max() <= 1 and (mu > 0).all()
    again = s.predict_trees(s.refit(chosen, d.iloc[:600]), d.iloc[600:])
    assert np.allclose(again[0], p) and np.allclose(again[1], mu)

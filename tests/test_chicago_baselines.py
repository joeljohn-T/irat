"""Phase 5: script 27 (baselines). No downloads: small hand-made scores and tables stand in for the panel."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("base27", ROOT / "scripts" / "27_chicago_baselines.py")
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
from irat import config as C  # noqa: E402


def _rows(n, split="train", month="2015-01", target="2015-02", seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({c: rng.poisson(2.0, n).astype(float) for c in s.FEATURES})
    d["month_of_year"] = 1 + np.arange(n) % 12
    d["cell"], d["month"], d["target_month"], d["split"] = [f"c{i}" for i in range(n)], month, target, split
    d["in_report_universe"] = 1
    d["y_count"] = rng.poisson(1 + d["mean12"] / 2)
    d["y_any"] = (d["y_count"] >= 1).astype(int)
    return d


# ---------------- average precision ----------------
def test_ap_by_hand():
    r = s.Ranked([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1])
    assert r.ap() == pytest.approx((1 / 1 + 2 / 3) / 2)


def test_ap_with_ties_and_weights_matches_scikit_learn():
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(3)
    y, score = rng.integers(0, 2, 500), rng.integers(0, 6, 500).astype(float)
    w = rng.integers(0, 4, 500).astype(float)
    r = s.Ranked(y, score)
    assert r.ap() == pytest.approx(average_precision_score(y, score))
    assert r.ap(w) == pytest.approx(average_precision_score(y, score, sample_weight=w))


def test_ap_without_positives_is_nan():
    assert np.isnan(s.Ranked([0, 0], [0.5, 0.4]).ap())


# ---------------- top share ----------------
def test_top_share_by_hand_and_with_ties():
    assert s.top_share([3, 0, 1, 0], [9, 8, 7, 6], 1) == 0.75
    # one place left for three tied cells holding 4 reports: it is worth 4 / 3 reports on average
    assert s.top_share([2, 4, 0, 0], [5, 1, 1, 1], 2) == pytest.approx((2 + 4 / 3) / 6)
    assert s.top_share([1, 1], [0, 0], 1) == 0.5


def test_top_share_no_reports_and_bad_k():
    assert np.isnan(s.top_share([0, 0], [1, 2], 1))
    with pytest.raises(ValueError):
        s.top_share([1, 2], [1, 2], 0)


def test_monthly_scores_use_ten_percent_of_cells():
    months = np.repeat(["2021-01", "2021-02"], 20)
    y = np.zeros(40)
    y[[0, 1, 20]] = [3, 1, 5]
    score = np.zeros(40)
    score[[0, 1, 20]] = [9, 8, 7]
    m = s.monthly_scores(months, y, (y > 0).astype(float), score, score)
    assert list(m["k"]) == [2, 2] and list(m["top_share"]) == [1.0, 1.0] and list(m["base_rate"]) == [0.1, 0.05]
    assert C.TOP_K == 0.10


# ---------------- errors ----------------
def test_poisson_deviance():
    assert s.poisson_deviance([2, 0], [2, 0]) == 0.0
    assert s.poisson_deviance([0, 2], [1, 1]) == pytest.approx((2 * 1 + 2 * (2 * np.log(2) - 1)) / 2)
    assert s.poisson_deviance([1], [0]) is None                            # infinite, not a number to print


def test_best_f1_threshold():
    t, p, r, f = s.best_f1_threshold([1, 1, 0, 0], [0.9, 0.6, 0.5, 0.1])
    assert (t, p, r, f) == (0.6, 1.0, 1.0, 1.0)


# ---------------- resampling ----------------
def test_resampling_months_is_paired_and_repeatable():
    rng = np.random.default_rng(0)
    y, score, month = rng.integers(0, 2, 120), rng.random(120), np.repeat(np.arange(12), 10)
    d = s.month_draws(12, 50)
    assert d.shape == (50, 12) and np.array_equal(d, s.month_draws(12, 50))
    a = s.bootstrap_ap(s.Ranked(y, score), month, d)
    assert np.array_equal(a - s.bootstrap_ap(s.Ranked(y, score), month, d), np.zeros(50))
    rows = np.concatenate([np.flatnonzero(month == m) for m in d[0]])      # a resample is the same as repeating rows
    assert a[0] == pytest.approx(s.Ranked(y[rows], score[rows]).ap())
    assert s.interval(np.arange(101.0)) == (2.5, 97.5)


# ---------------- linear model table ----------------
def test_linear_table_uses_training_numbers_only():
    train, val = _rows(60), _rows(20, "val", "2021-01", "2021-02", seed=1)
    train.loc[:4, "months_since"] = np.nan
    pre = s.Linear().fit(train)
    before = pre.transform(train)
    val[s.FEATURES] = val[s.FEATURES] * 1000
    assert np.array_equal(pre.transform(train), before)                    # validation rows change nothing
    assert pre.flags == ["months_since"] and np.isfinite(pre.transform(val)).all()
    assert before.shape[1] == len(s.FEATURES) - 1 + 1 + 12                  # one missing flag and 12 month columns
    assert np.allclose(before[:, :len(s.FEATURES) - 1].mean(axis=0), 0, atol=1e-9)


def test_linear_table_constant_column_and_empty_value():
    train = _rows(30)
    train["km_other"] = 0.5
    pre = s.Linear().fit(train)
    assert pre.std["km_other"] == 1.0 and np.isfinite(pre.transform(train)).all()     # no division by zero
    row = train.iloc[[0]].copy()
    row["mean12"] = np.nan                                                  # empty only outside training
    assert np.isfinite(pre.transform(row)).all()


# ---------------- loading ----------------
def test_test_rows_are_never_kept(tmp_path):
    parts = [_rows(3), _rows(2, "val", "2021-01", "2021-02"), _rows(4, "test", "2022-01", "2022-02"),
             _rows(5, "held_back", "2025-01", "2025-02")]
    p = tmp_path / "panel.csv.gz"
    pd.concat(parts).to_csv(p, index=False)
    train, val = s.load_train_val(p, chunk=4)
    assert len(train) == 3 and len(val) == 2
    assert set(train["split"]) == {"train"} and set(val["split"]) == {"val"}


def test_features_hold_no_target_or_id():
    assert not set(s.FEATURES) & {"y_count", "y_any", "cell", "month", "target_month", "split", "in_report_universe"}
    assert set(s.RULE_COLUMN.values()) <= set(s.FEATURES) and tuple(s.RULE_COLUMN) == s.RULES


# ---------------- trees ----------------
def test_tree_fit_is_repeatable():
    train, val = _rows(600), _rows(200, "val", "2021-01", "2021-02", seed=1)
    extra = dict(num_leaves=7, min_data_in_leaf=20)
    _, a = s.fit_tree(train, val, "poisson", extra, rounds=50)
    _, b = s.fit_tree(train, val, "poisson", extra, rounds=50)
    assert np.array_equal(a, b) and (a > 0).all()

"""Phase 5: script 26 (Chicago prediction panel). No downloads: small hand-made report tables, count tables and
graphs stand in for the saved files."""
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("panel26", ROOT / "scripts" / "26_chicago_panel.py")
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
from irat import config as C  # noqa: E402

NAN = np.nan
CELLS = ["a", "b", "c"]
MONTHS = [str(p) for p in pd.period_range("2011-01", "2026-03", freq="M")]


def _links():
    return pd.DataFrame({"cell_a": ["a"], "cell_b": ["b"]})            # c has no link


def _inputs(seed=0):
    rng = np.random.default_rng(seed)
    M = rng.poisson(1.0, (len(CELLS), len(MONTHS))).astype(float)
    for g in C.CHICAGO_GAP_MONTHS:
        M[:, MONTHS.index(g)] = NAN
    W = rng.random((len(MONTHS), len(s.WEATHER))) * 10
    km = rng.random((len(CELLS), len(s.ROAD_CLASSES)))
    return M, W, km, s.adjacency(CELLS, _links())


def _panel(M, W, km, A):
    return s.build_panel(s.all_features(M, W, km, MONTHS, A), M, CELLS, MONTHS, np.array([1, 1, 0]))


# ---------------- splits ----------------
def test_split_of_boundaries():
    assert s.split_of("2011-12") == "history" and s.split_of("2012-01") == "train"
    assert s.split_of("2020-12") == "train" and s.split_of("2021-01") == "val" and s.split_of("2021-12") == "val"
    assert s.split_of("2022-01") == "test" and s.split_of("2024-12") == "test" and s.split_of("2025-01") == "held_back"
    assert s.split_of("2018-12") == "gap" and s.split_of("2019-01") == "gap" and s.split_of("2019-02") == "train"


# ---------------- report rules ----------------
def test_old_file_rules_and_order():
    raw = pd.DataFrame({"service_request_number": ["1", "1", "2", "2", "3", None, None, "4"],
                        "status": ["Completed - Dup", "Completed", "Open", "Open", "Completed", "Completed", "Open", "Completed"],
                        "creation_date": ["d1", "d2", "d3", "d3", "d5", "d6", "d7", "d8"]})
    parsed = pd.DataFrame({"id": raw["service_request_number"], "dup": s.m23.is_dup_old(raw["status"])})
    kept, dropped = s.clean_old(raw, parsed)
    assert list(dropped["status_dup"].index) == [0]
    assert list(dropped["exact_duplicate"].index) == [3]                  # row 3 repeats row 2 exactly
    assert list(dropped["repeated_id"].index) == []                       # the real report of number 1 is kept
    assert list(kept.index) == [1, 2, 4, 5, 6, 7]                         # rows without a number are all kept


def test_repeated_request_number_keeps_the_first():
    raw = pd.DataFrame({"service_request_number": ["9", "9"], "status": ["Open", "Completed"]})
    kept, dropped = s.clean_old(raw, pd.DataFrame({"id": raw["service_request_number"], "dup": [False, False]}))
    assert list(kept.index) == [0] and list(dropped["repeated_id"].index) == [1]


# ---------------- counts ----------------
def test_count_matrix_gap_empty_and_unknown_cells_ignored():
    months = ["2018-11", "2018-12", "2019-01", "2019-02"]
    M = s.count_matrix(["a", "a", "b", "z", "a"], ["2018-11", "2018-11", "2018-12", "2018-11", "2030-01"], ["a", "b"], months)
    assert np.array_equal(M, [[2, NAN, NAN, 0], [0, NAN, NAN, 0]], equal_nan=True)


# ---------------- history features ----------------
def test_history_by_hand_with_a_gap():
    M = np.array([[2.0, 0.0, NAN, 4.0, 0.0]])
    F = s.history_features(M)
    assert np.array_equal(F["n_t1"], [[NAN, 2, 0, NAN, 4]], equal_nan=True)
    assert np.array_equal(F["n_t2"], [[NAN, NAN, 2, 0, NAN]], equal_nan=True)
    assert np.allclose(F["mean3"], [[2, 1, 1, 2, 2]])                     # the gap month is left out, not zero
    assert np.allclose(F["mean12"], [[2, 1, 1, 2, 1.5]])
    assert np.array_equal(F["months_since"], [[0, 1, 2, 0, 1]])


def test_same_month_last_year_is_the_target_month():
    M = np.arange(30, dtype=float)[None, :]
    F = s.history_features(M)
    j = 20                                                                 # target is month 21, one year before it is 9
    assert F["same_month_ly"][0, j] == 9 and np.isnan(F["same_month_ly"][0, 10])


def test_nothing_to_average_gives_nan_without_a_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        F = s.history_features(np.array([[NAN, NAN, 0.0]]))
        out = s.neighbour_mean(s.adjacency(["a"], pd.DataFrame({"cell_a": [], "cell_b": []})), np.array([[1.0]]))
    assert np.isnan(F["mean3"][0, 0]) and np.isnan(F["months_since"]).all() and np.isnan(out).all()


def test_negative_lag_refused():
    with pytest.raises(ValueError):
        s.lag(np.zeros((1, 3)), -1)


# ---------------- neighbours ----------------
def test_neighbour_means_by_hand():
    links = pd.DataFrame({"cell_a": ["a", "a"], "cell_b": ["b", "c"]})
    A = s.adjacency(["a", "b", "c", "d"], links)
    X = np.array([[1.0, 1.0], [2.0, NAN], [6.0, 8.0], [5.0, 5.0]])
    got = s.neighbour_mean(A, X)
    assert np.array_equal(got, [[4, 8], [1, 1], [1, 1], [NAN, NAN]], equal_nan=True)


def test_adjacency_rejects_bad_links():
    with pytest.raises(ValueError):
        s.adjacency(["a"], pd.DataFrame({"cell_a": ["a"], "cell_b": ["x"]}))
    with pytest.raises(ValueError):
        s.adjacency(["a"], pd.DataFrame({"cell_a": ["a"], "cell_b": ["a"]}))


# ---------------- leakage ----------------
def test_planted_value_in_the_next_month_is_only_in_the_target():
    M, W, km, A = _inputs()
    t = MONTHS.index("2015-06")
    M2 = M.copy()
    M2[:, t + 1] = 1000.0
    a, b = _panel(M, W, km, A), _panel(M2, W, km, A)
    row = (a["month"] == "2015-06").to_numpy()
    pd.testing.assert_frame_equal(a.loc[row, list(s.FEATURES)], b.loc[row, list(s.FEATURES)])
    assert (b.loc[row, "y_count"] == 1000).all()
    nxt = (b["month"] == "2015-07").to_numpy()
    assert (b.loc[nxt, "n_t"] == 1000).all()                               # the planted value arrives one month later


def test_no_feature_reads_the_future():
    M, W, km, A = _inputs()
    for cut in ("2018-11", "2020-12", "2021-12"):
        assert s.leaking_features(M, W, km, MONTHS, A, MONTHS.index(cut)) == []


def test_leak_check_catches_a_leak(monkeypatch):
    M, W, km, A = _inputs()
    good = s.history_features

    def bad(X):
        F = good(X)
        F["mean3"] = np.roll(F["mean3"], -1, axis=1)                       # reads month t+1
        return F

    monkeypatch.setattr(s, "history_features", bad)
    assert "mean3" in s.leaking_features(M, W, km, MONTHS, A, MONTHS.index("2015-06"))


# ---------------- panel ----------------
def test_panel_splits_targets_and_joins():
    M, W, km, A = _inputs()
    p = _panel(M, W, km, A)
    assert not p["target_month"].isin(C.CHICAGO_GAP_MONTHS).any()
    assert p.loc[p["split"] == "train", "target_month"].max() == "2020-12"
    assert p.loc[p["split"] == "train", "target_month"].min() == "2012-01"
    assert not p.loc[p["split"] == "train", "target_month"].str[:4].astype(int).ge(2021).any()
    counts = p.groupby("split")["target_month"].nunique()
    assert counts["train"] == 106 and counts["val"] == 12 and counts["test"] == 36 and counts["held_back"] == 15
    r = p[(p["cell"] == "b") & (p["month"] == "2016-03")].iloc[0]
    j = MONTHS.index("2016-03")
    assert r["target_month"] == "2016-04" and r["y_count"] == M[1, j + 1] and r["y_any"] == int(M[1, j + 1] >= 1)
    assert r["n_t"] == M[1, j] and r["rain_mm"] == W[j, 0] and r["km_primary"] == km[1, 1] and r["month_of_year"] == 3
    assert r["nb_n_t"] == M[0, j]                                          # b's only neighbour is a
    assert "in_report_universe" not in s.FEATURES and not set(s.TARGETS) & set(s.FEATURES)


def test_after_the_gap_history_is_empty_not_zero():
    M, W, km, A = _inputs()
    p = _panel(M, W, km, A)
    r = p[p["month"] == "2019-01"]
    assert len(r) == len(CELLS) and r["n_t"].isna().all() and r["n_t1"].isna().all() and r["n_t2"].notna().all()


def test_split_stats_and_share():
    p = pd.DataFrame({"split": ["train"] * 4, "target_month": ["2012-01"] * 4, "y_count": [0, 2, 0, 1],
                      "y_any": [0, 1, 0, 1], "in_report_universe": [1, 1, 0, 0]})
    st = s.split_stats(p).set_index("split")
    assert st.loc["train", "positive_all"] == 0.5 and st.loc["train", "positive_report_cells"] == 0.5
    assert st.loc["train", "reports"] == 3 and st.loc["train", "mean_count_all"] == 0.75
    assert st.loc["val", "rows"] == 0 and pd.isna(st.loc["val", "positive_all"])      # no division by zero
    assert s.share(1, 0) is None and s.fmt(None) == "n/a"


def test_by_year_counts_with_empty_years():
    assert list(s.by_year(["2012-01", "2012-05", "2014-02"], [2012, 2013, 2014])) == [2, 0, 1]
    assert list(s.by_year([], [2012])) == [0]

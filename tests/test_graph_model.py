"""Phase 5: script 28 (graph model, run on Kaggle). No downloads. The network tests are skipped where PyTorch is
not installed (it is not needed on the laptop); everything else runs there."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


g = load("graph28", "scripts/kaggle/28_graph_model.py")
b = load("base27b", "scripts/27_chicago_baselines.py")
from irat import config as C  # noqa: E402


def panel(split, month, target, cells=("a", "b", "c"), seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({c: rng.poisson(2.0, len(cells)).astype(float) for c in g.FEATURES})
    d["month_of_year"] = int(month[5:])
    d["cell"], d["month"], d["target_month"], d["split"] = list(cells), month, target, split
    d["in_report_universe"], d["y_count"], d["y_any"] = 1, 2, 1
    return d


# ---------------- copies of the project constants ----------------
def test_constants_equal_config_and_script_26():
    assert (g.TRAIN_END, g.VAL_YEAR, g.TEST_YEARS) == (C.TRAIN_END, C.VAL_YEAR, C.TEST_YEARS)
    assert (g.TOP_K, g.BOOTSTRAP_N) == (C.TOP_K, C.BOOTSTRAP_N)
    assert g.FEATURES == b.FEATURES and g.LOG_FEATURES == b.LOG_FEATURES and g.BASELINES == b.RULES + ("B2", "B3")


# ---------------- reading ----------------
def test_test_targets_are_blanked_and_held_back_dropped(tmp_path):
    p = tmp_path / "panel.csv.gz"
    pd.concat([panel("test", "2021-12", "2022-01"), panel("train", "2015-01", "2015-02"),
               panel("val", "2021-01", "2021-02"), panel("held_back", "2025-01", "2025-02")]).to_csv(p, index=False)
    rows = g.load_panel(p, chunk=4)
    assert list(rows["split"].unique()) == ["train", "val", "test"]          # sorted by target month
    assert rows.loc[rows["split"] == "test", ["y_count", "y_any"]].isna().all().all()
    assert (rows.loc[rows["split"] != "test", "y_count"] == 2).all()


def test_find_input_gzipped_or_unpacked(tmp_path):
    (tmp_path / "d" / "e").mkdir(parents=True)
    (tmp_path / "d" / "e" / "x.csv").write_text("a\n1\n")
    assert g.find_input(tmp_path, "x.csv").name == "x.csv"
    (tmp_path / "d" / "x.csv.gz").write_bytes(b"")
    assert g.find_input(tmp_path, "x.csv").name == "x.csv.gz"
    with pytest.raises(FileNotFoundError):
        g.find_input(tmp_path, "y.csv")


def test_month_cube_needs_every_cell_in_order():
    d = pd.concat([panel("train", "2015-01", "2015-02"), panel("train", "2015-02", "2015-03")]).reset_index(drop=True)
    x, months, cells = g.month_cube(d, ["n_t", "mean3"])
    assert x.shape == (2, 3, 2) and list(months) == ["2015-02", "2015-03"] and list(cells) == ["a", "b", "c"]
    assert x[1, 2, 0] == d.loc[5, "n_t"]
    with pytest.raises(ValueError):
        g.month_cube(d.drop(index=4), ["n_t"])
    with pytest.raises(ValueError):
        g.month_cube(d.iloc[[1, 0, 2, 3, 4, 5]], ["n_t"])


# ---------------- graph ----------------
def test_neighbour_links_are_a_mean_in_both_directions():
    edges = pd.DataFrame(dict(cell_a=["a", "a"], cell_b=["b", "c"]))
    row, col, w = g.neighbour_links(edges, np.array(["a", "b", "c", "d"]))
    A = np.zeros((4, 4))
    A[row, col] = w
    assert np.allclose(A @ [1.0, 2.0, 4.0, 8.0], [3.0, 1.0, 1.0, 0.0])       # cell d has no link: no message
    with pytest.raises(ValueError):
        g.neighbour_links(pd.DataFrame(dict(cell_a=["a"], cell_b=["z"])), np.array(["a"]))


# ---------------- table and scores: the same as script 27 ----------------
def test_table_equals_the_linear_table_of_script_27():
    train = pd.concat([panel("train", f"2015-{m:02d}", "2015-02", seed=m) for m in range(1, 9)]).reset_index(drop=True)
    train.loc[:3, "months_since"] = np.nan
    other = panel("val", "2021-03", "2021-04", seed=99)
    a, c = g.Table().fit(train), b.Linear().fit(train)
    assert np.allclose(a.transform(other), c.transform(other), atol=1e-6)
    assert a.transform(train).dtype == np.float32 and np.isfinite(a.transform(train)).all()


def test_scores_equal_script_27():
    rng = np.random.default_rng(5)
    months = np.repeat([f"2021-{m:02d}" for m in range(1, 13)], 30)
    y_count = rng.poisson(0.5, 360).astype(float)
    y_any, score = (y_count > 0).astype(float), rng.integers(0, 8, 360).astype(float)
    pd.testing.assert_frame_equal(g.monthly_scores(months, y_count, y_any, score, score),
                                  b.monthly_scores(months, y_count, y_any, score, score))
    assert g.poisson_deviance(y_count, score + 0.1) == b.poisson_deviance(y_count, score + 0.1)
    assert g.best_f1_threshold(y_any, score) == b.best_f1_threshold(y_any, score)
    index, draws = pd.factorize(months, sort=True)[0], g.month_draws(12, 20)
    assert np.array_equal(draws, b.month_draws(12, 20))
    assert np.array_equal(g.bootstrap_ap(g.Ranked(y_any, score), index, draws),
                          b.bootstrap_ap(b.Ranked(y_any, score), index, draws))
    assert g.poisson_deviance([1], [0]) is None
    with pytest.raises(ValueError):
        g.top_share([1], [1], 2)


# ---------------- networks (need PyTorch) ----------------
def test_messages_come_only_from_neighbours():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    row, col, w = g.neighbour_links(pd.DataFrame(dict(cell_a=["a"], cell_b=["b"])), np.array(["a", "b", "c"]))
    links = torch.sparse_coo_tensor(np.vstack([row, col]), w, (3, 3), check_invariants=True).coalesce()
    x = torch.randn(2, 3, 5)
    moved = x.clone()
    moved[0, 1] += 5.0                                                      # change cell b in the first month
    for use_graph in (True, False):
        net = g.make_network(5, 8, 1, use_graph)
        with torch.no_grad():
            diff = (net(moved, links) - net(x, links)).abs()
        assert (diff[0, 0] > 1e-6) == use_graph                             # its neighbour a
        assert diff[0, 2] < 1e-6 and diff[1].max() < 1e-6                    # not c, not the other month


def test_training_learns_and_repeats():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    n = 40
    edges = pd.DataFrame(dict(cell_a=[f"{i:02d}" for i in range(n - 1)], cell_b=[f"{i:02d}" for i in range(1, n)]))
    row, col, w = g.neighbour_links(edges, np.array([f"{i:02d}" for i in range(n)]))
    links = torch.sparse_coo_tensor(np.vstack([row, col]), w, (n, n), check_invariants=True).coalesce()
    x = rng.normal(size=(12, n, 3)).astype(np.float32)
    y = rng.poisson(np.exp(x[..., 0])).astype(np.float32)
    any_ = (y > 0).astype(np.float32)
    data = dict(X_train=torch.from_numpy(x[:8]), X_val=torch.from_numpy(x[8:]),
                y_train=dict(y_count=torch.from_numpy(y[:8]), y_any=torch.from_numpy(any_[:8])),
                y_val=dict(y_count=y[8:].reshape(-1), y_any=any_[8:].reshape(-1)))
    setting = dict(layers=1, hidden=8)
    net, score, epoch, ran = g.train_network(data, links, "poisson", setting, True, 1, max_epochs=60, patience=10)
    mean = np.full(data["y_val"]["y_count"].shape, y[:8].mean())
    assert score < g.poisson_deviance(data["y_val"]["y_count"], mean) and 1 <= epoch <= ran <= 60
    again = g.train_network(data, links, "poisson", setting, True, 1, max_epochs=60, patience=10)
    assert again[1] == score and np.array_equal(g.predict(again[0], data["X_val"], links, True),
                                                g.predict(net, data["X_val"], links, True))
    _, ap, _, _ = g.train_network(data, links, "binary", setting, False, 1, max_epochs=60, patience=10)
    assert ap > data["y_val"]["y_any"].mean()

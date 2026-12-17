# ---------------------------------------------------------------------------
# IRAT major project | Phase 5 (prediction) | Tier 3 | script 28 (Kaggle)
#
# WHAT IT DOES
#   Trains the graph model of the Phase 5 design (section 6, model G) on the training months and compares it on
#   the validation year with the script 27 baselines.
#     G     GraphSAGE with a mean aggregator over the cell graph of script 24 (cells linked when they are
#           adjacent and joined by a road). One month is one graph; the node features are the 24 of the panel.
#     MLP   the same network with the neighbour messages switched off (tells whether a gain comes from the
#           graph or only from using a neural network). Reported only; the exit rule is about G and B3.
#   Two networks per model, as for B3: yes/no (settings and stopping by validation average precision) and count
#   (by validation Poisson deviance). Layers and width are chosen with one seed; the chosen setting is then
#   trained with SEEDS and the prediction is the mean over the seeds.
#   Test months: the targets are blanked as the file is read, so nothing is trained, chosen or scored on them.
#   Their features are run through the finished models and the predictions saved for script 29, which scores
#   the test years once. Held-back months are dropped.
#   The constants below are copies of irat/config.py and script 26 (Kaggle has no copy of the project);
#   tests/test_graph_model.py fails if they differ.
#
# INPUT (one private Kaggle dataset, three files from D:\irat-major\data\processed\chicago)
#   panel_res9_monthly.csv.gz, cell_graph_res9.csv.gz, val_predictions_27.csv.gz
#
# HOW TO RUN (Kaggle)
#   New notebook. Session options: Accelerator GPU T4 x2, Internet off. Add Input > Datasets > your dataset.
#   Paste this whole file into one cell. Save Version > Save & Run All. About 10 to 30 minutes [Assumed].
#
# OUTPUT  /kaggle/working/phase5_28_graph/
#   metrics_28.csv, monthly_28.csv, differences_28.csv, runs_28.csv, seeds_28.csv, chosen_28.json,
#   summary_28.json, val_predictions_28.csv.gz, test_predictions_28.csv.gz (predictions only, no targets)
#
# EXPECTED
#   564,874 training, 63,948 validation and 191,844 test rows; 5,329 cells; every run stops before the epoch
#   limit; then ALL CHECKS PASSED. Numbers can differ in the third decimal between computers.
#
# PASTE BACK
#   Everything from "SUMMARY (28)" to the end.
# ---------------------------------------------------------------------------
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_END, VAL_YEAR, TEST_YEARS = "2020-12", 2021, (2022, 2024)          # irat/config.py
TOP_K, BOOTSTRAP_N = 0.10, 1000                                          # irat/config.py
HISTORY = ("n_t", "n_t1", "n_t2", "mean3", "mean12", "same_month_ly", "months_since")   # script 26
ROAD = ("km_motorway_trunk", "km_primary", "km_secondary", "km_tertiary", "km_residential", "km_other")
FEATURES = (list(HISTORY) + ["nb_" + h for h in HISTORY] + ["rain_mm", "heavy_rain_days", "freeze_thaw_days"]
            + list(ROAD) + ["month_of_year"])
LOG_FEATURES = list(HISTORY) + ["nb_" + h for h in HISTORY]

SELECT_SEED, SEEDS = 1, (1, 2, 3, 4, 5)                                  # [Assumed] all the settings below
GRID = tuple(dict(layers=n, hidden=h) for n in (1, 2) for h in (32, 64))
LEARNING_RATE, WEIGHT_DECAY = 0.01, 1e-4
MONTHS_PER_STEP = 4
MAX_EPOCHS, PATIENCE = 400, 30
BASELINES = ("B0", "B1_same_month", "B1_mean12", "B2", "B3")
FILES = ("panel_res9_monthly.csv", "cell_graph_res9.csv", "val_predictions_27.csv")
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text, flush=True)
    if not ok:
        problems.append(text)
    return ok


# ---------------- data (no PyTorch needed; tested on the laptop) ----------------
def find_input(folder, stem):
    """The file in the folder or below, gzipped or unpacked (Kaggle sometimes unpacks .gz files)."""
    for name in (stem + ".gz", stem):
        hits = sorted(p for p in Path(folder).rglob(name) if p.is_file())
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{stem}(.gz) not found under {folder}")


def load_panel(path, chunk=200_000):
    """Train, validation and test rows, sorted by target month then cell. Test targets are blanked on reading,
    held-back rows are dropped."""
    keep = ["cell", "target_month", "split", "in_report_universe"] + FEATURES + ["y_count", "y_any"]
    parts = []
    for c in pd.read_csv(path, usecols=keep, chunksize=chunk, dtype={"cell": str, "target_month": str, "split": str}):
        c = c[c["split"].isin(["train", "val", "test"])].copy()
        c["y_count"] = c["y_count"].astype(float)
        c["y_any"] = c["y_any"].astype(float)
        c.loc[c["split"] == "test", ["y_count", "y_any"]] = np.nan
        parts.append(c)
    return pd.concat(parts, ignore_index=True).sort_values(["target_month", "cell"]).reset_index(drop=True)


def month_cube(rows, columns):
    """(months, cells, values): rows sorted by month then cell, every month holding every cell once."""
    months, cells = rows["target_month"].unique(), rows["cell"].unique()
    cells = np.sort(cells)
    if len(rows) != len(months) * len(cells) or not np.array_equal(rows["cell"].to_numpy(), np.tile(cells, len(months))):
        raise ValueError("a month does not hold every cell exactly once, in order")
    return np.array(rows[columns], dtype=np.float32).reshape(len(months), len(cells), len(columns)), months, cells


def neighbour_links(edges, cells):
    """Mean-of-neighbours matrix as (row, column, weight). A cell with no link gets no entry (zero message)."""
    at = {c: i for i, c in enumerate(cells)}
    a, b = edges["cell_a"].map(at), edges["cell_b"].map(at)
    if a.isna().any() or b.isna().any():
        raise ValueError("a link names a cell that is not in the panel")
    pairs = {(int(x), int(y)) for x, y in zip(a, b) if x != y}
    pairs |= {(y, x) for x, y in pairs}
    row, col = np.array(sorted(pairs), dtype=np.int64).T
    degree = np.bincount(row, minlength=len(cells))
    return row, col, (1.0 / degree[row]).astype(np.float32)


class Table:
    """Node features for the networks. Every number used to fill, scale or flag comes from the training rows
    given to fit() (as for the linear models in script 27)."""

    def fit(self, train):
        X = self._log(train)
        self.fill = X.median().fillna(0.0)
        self.flags = [c for c in X.columns if X[c].isna().any()]
        filled = X.fillna(self.fill)
        self.mean = filled.mean()
        self.std = filled.std(ddof=0).replace(0.0, 1.0)
        return self

    def _log(self, df):
        X = df[[c for c in FEATURES if c != "month_of_year"]].astype(float)
        logged = [c for c in LOG_FEATURES if c in X.columns]
        X[logged] = np.log1p(X[logged])
        return X

    def transform(self, df):
        X = self._log(df)
        missing = X[self.flags].isna().to_numpy(np.float32)
        Z = ((X.fillna(self.fill) - self.mean) / self.std).to_numpy(np.float32)
        month = df["month_of_year"].to_numpy(int)
        one_hot = (month[:, None] == np.arange(1, 13)[None, :]).astype(np.float32)
        return np.hstack([Z, missing, one_hot])


# ---------------- scores (the same definitions as script 27) ----------------
class Ranked:
    def __init__(self, y, score):
        score = np.asarray(score, float)
        self.order = np.argsort(-score, kind="stable")
        s = score[self.order]
        self.ends = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
        self.y = np.asarray(y, float)[self.order]

    def ap(self, weights=None):
        w = np.ones(len(self.y)) if weights is None else np.asarray(weights, float)[self.order]
        tp = np.cumsum(w * self.y)[self.ends]
        n = np.cumsum(w)[self.ends]
        if tp[-1] == 0:
            return float("nan")
        precision = np.divide(tp, n, out=np.zeros_like(tp), where=n > 0)
        return float(np.sum(np.diff(np.r_[0.0, tp]) * precision) / tp[-1])


def top_share(y, score, k):
    y, score = np.asarray(y, float), np.asarray(score, float)
    if not 0 < k <= len(y):
        raise ValueError("k must be between 1 and the number of cells")
    total = y.sum()
    if total == 0:
        return float("nan")
    cut = np.partition(score, len(score) - k)[len(score) - k]
    above, tied = score > cut, score == cut
    return float((y[above].sum() + (k - above.sum()) * y[tied].mean()) / total)


def monthly_scores(months, y_count, y_any, ap_score, rank_score):
    rows = []
    months = np.asarray(months)
    for m in sorted(set(months)):
        i = months == m
        k = max(1, int(round(TOP_K * i.sum())))
        rows.append(dict(month=str(m), cells=int(i.sum()), k=k, base_rate=float(y_any[i].mean()),
                         ap=Ranked(y_any[i], ap_score[i]).ap(), top_share=top_share(y_count[i], rank_score[i], k)))
    return pd.DataFrame(rows)


def poisson_deviance(y, mu):
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    if np.any(mu < 0) or np.any((mu == 0) & (y > 0)):
        return None
    ratio = np.divide(y, mu, out=np.ones_like(y), where=(y > 0) & (mu > 0))
    return float(2.0 * np.mean(y * np.log(ratio) - (y - mu)))


def best_f1_threshold(y, score):
    y, score = np.asarray(y, float), np.asarray(score, float)
    order = np.argsort(-score, kind="stable")
    s, t = score[order], y[order]
    ends = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(t)[ends]
    n = ends + 1.0
    positives = t.sum()
    f1 = np.divide(2 * tp, n + positives, out=np.zeros_like(tp), where=(n + positives) > 0)
    b = int(np.argmax(f1))
    recall = tp[b] / positives if positives else float("nan")
    return float(s[ends[b]]), float(tp[b] / n[b]), float(recall), float(f1[b])


def month_draws(n_months, n_draws, seed=1):
    return np.random.default_rng(seed).integers(0, n_months, size=(n_draws, n_months))


def bootstrap_ap(ranked, month_index, draws):
    n = draws.shape[1]
    return np.array([ranked.ap(np.bincount(d, minlength=n)[month_index]) for d in draws])


# ---------------- networks (PyTorch, imported here so the rest runs without it) ----------------
def make_network(n_inputs, hidden, layers, use_graph):
    import torch
    from torch import nn

    class Sage(nn.Module):
        def __init__(self):
            super().__init__()
            self.enter = nn.Linear(n_inputs, hidden)
            self.own = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
            self.other = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(layers))
            self.leave = nn.Linear(hidden, hidden)
            self.out = nn.Linear(hidden, 1)
            self.use_graph = use_graph

        def forward(self, x, links):                       # x: (months, cells, inputs)
            h = torch.relu(self.enter(x))
            for own, other in zip(self.own, self.other):
                z = own(h)
                if self.use_graph:
                    months, cells, width = h.shape
                    flat = h.permute(1, 0, 2).reshape(cells, months * width)
                    mean = torch.sparse.mm(links, flat).reshape(cells, months, width).permute(1, 0, 2)
                    z = z + other(mean)
                h = torch.relu(z)
            return self.out(torch.relu(self.leave(h)))[..., 0]

    return Sage()


def predict(net, X, links, count):
    import torch
    net.eval()
    with torch.no_grad():
        z = torch.cat([net(X[i:i + MONTHS_PER_STEP], links) for i in range(0, len(X), MONTHS_PER_STEP)])
    out = torch.exp(z.clamp(max=12.0)) if count else torch.sigmoid(z)
    return out.cpu().numpy().astype(float).reshape(-1)


def train_network(data, links, objective, setting, use_graph, seed, max_epochs=MAX_EPOCHS, patience=PATIENCE):
    """data: dict with tensors X_train, X_val, y_train (dict) and arrays y_val (dict). Returns (network, best
    validation score, best epoch, epochs run). Score: average precision (yes/no, higher is better) or Poisson
    deviance (count, lower is better)."""
    import torch
    count = objective == "poisson"
    torch.manual_seed(seed)
    X, y = data["X_train"], data["y_train"]["y_count" if count else "y_any"]
    net = make_network(X.shape[2], setting["hidden"], setting["layers"], use_graph).to(X.device)
    mean = float(y.mean())
    with torch.no_grad():                                  # start at the training mean
        net.out.bias.fill_(float(np.log(mean) if count else np.log(mean / (1 - mean))))
    opt = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = torch.nn.PoissonNLLLoss(log_input=True) if count else torch.nn.BCEWithLogitsLoss()
    order = np.random.default_rng(seed)
    best, best_epoch, state = None, 0, None
    for epoch in range(1, max_epochs + 1):
        net.train()
        months = order.permutation(len(X))
        for i in range(0, len(X), MONTHS_PER_STEP):
            j = torch.as_tensor(months[i:i + MONTHS_PER_STEP], device=X.device)
            opt.zero_grad()
            z = net(X[j], links)
            loss_fn(z.clamp(max=12.0) if count else z, y[j]).backward()
            opt.step()
        p = predict(net, data["X_val"], links, count)
        score = poisson_deviance(data["y_val"]["y_count"], p) if count else Ranked(data["y_val"]["y_any"], p).ap()
        if best is None or (score < best - 1e-5 if count else score > best + 1e-5):
            best, best_epoch = score, epoch
            state = {k: v.clone() for k, v in net.state_dict().items()}
        if epoch - best_epoch >= patience:
            break
    net.load_state_dict(state)
    return net, best, best_epoch, epoch


# ---------------- main ----------------
def main(argv=None):
    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score

    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--data", default="/kaggle/input")
    ap_.add_argument("--out", default="/kaggle/working/phase5_28_graph")
    args = ap_.parse_known_args(argv)[0]                   # a notebook passes arguments of its own
    t0 = time.time()
    problems.clear()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"PyTorch {torch.__version__}, device {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    paths = {name: find_input(args.data, name) for name in FILES}
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()}
    rows = load_panel(paths[FILES[0]])
    parts = {s: rows[rows["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    train, val, test = parts["train"], parts["val"], parts["test"]
    check(train["target_month"].max() <= TRAIN_END and set(val["target_month"].str[:4]) == {str(VAL_YEAR)}
          and all(TEST_YEARS[0] <= int(m[:4]) <= TEST_YEARS[1] for m in test["target_month"].unique()),
          f"training targets end {train['target_month'].max()}; validation {VAL_YEAR}; test {TEST_YEARS[0]} to {TEST_YEARS[1]}")
    check(test[["y_count", "y_any"]].isna().all().all(), "test targets are blank")

    table = Table().fit(train)
    cubes, months, cells = {}, {}, None
    for s, d in parts.items():
        wide = pd.DataFrame(table.transform(d))
        wide["cell"], wide["target_month"] = d["cell"], d["target_month"]
        cubes[s], months[s], c = month_cube(wide, list(range(wide.shape[1] - 2)))
        check(cells is None or np.array_equal(c, cells), f"{s}: {len(d):,} rows, {len(months[s])} months x {len(c):,} cells")
        cells = c
    check(all(np.isfinite(x).all() for x in cubes.values()), f"{cubes['train'].shape[2]} inputs per cell, none missing")

    edges = pd.read_csv(paths[FILES[1]], dtype={"cell_a": str, "cell_b": str})
    row, col, w = neighbour_links(edges, cells)
    degree = np.bincount(row, minlength=len(cells))
    check(len(row) == 2 * len(edges), f"graph: {len(edges):,} links, {len(row) / len(cells):.2f} per cell, "
          f"{int((degree == 0).sum())} cell(s) with no link")
    links = torch.sparse_coo_tensor(torch.as_tensor(np.vstack([row, col])), torch.as_tensor(w),
                                    (len(cells), len(cells)), check_invariants=True).coalesce().to(device)

    y_any, y_count = val["y_any"].to_numpy(float), val["y_count"].to_numpy(float)
    X = {s: torch.as_tensor(x, device=device) for s, x in cubes.items()}
    shape = cubes["train"].shape[:2]
    data = dict(X_train=X["train"], X_val=X["val"],
                y_train={k: torch.as_tensor(np.array(train[k], dtype=np.float32).reshape(shape), device=device) for k in ("y_count", "y_any")},
                y_val=dict(y_any=y_any, y_count=y_count))

    # choose layers and width with one seed, then train the chosen setting with every seed
    runs, chosen, preds, seeds = [], {}, {}, []
    for model, use_graph in (("G", True), ("MLP", False)):
        chosen[model], preds[model] = {}, {}
        for objective in ("binary", "poisson"):
            count = objective == "poisson"
            best = None
            for setting in GRID:
                t = time.time()
                net, score, epoch, ran = train_network(data, links, objective, setting, use_graph, SELECT_SEED)
                runs.append(dict(model=model, objective=objective, **setting, seed=SELECT_SEED, val_score=score,
                                 best_epoch=epoch, epochs_run=ran, seconds=round(time.time() - t, 1)))
                print(f"  {model:<3} {objective:<7} layers={setting['layers']} hidden={setting['hidden']:<3} "
                      f"epoch {epoch:<3} validation {'deviance' if count else 'AP'} {score:.5f}  ({time.time() - t:.0f} s)", flush=True)
                if best is None or (score < best[0] if count else score > best[0]):
                    best = (score, setting, net, epoch, ran)
            _, setting, net, epoch, ran = best
            total = {"val": 0.0, "test": 0.0}
            epochs = []
            for seed in SEEDS:
                if seed != SELECT_SEED:
                    net, score, epoch, ran = train_network(data, links, objective, setting, use_graph, seed)
                else:
                    net, score, epoch, ran = best[2], best[0], best[3], best[4]
                for s in total:
                    p = predict(net, X[s], links, count)
                    total[s] = total[s] + p / len(SEEDS)
                    if s == "val":
                        seeds.append(dict(model=model, objective=objective, seed=seed, val_score=score, best_epoch=epoch,
                                          epochs_run=ran, top_share=float(monthly_scores(
                                              val["target_month"], y_count, y_any, p, p)["top_share"].mean())))
                epochs.append(epoch)
                print(f"  {model:<3} {objective:<7} seed {seed}: validation {score:.5f} (epoch {epoch})", flush=True)
            preds[model][objective] = total
            chosen[model][objective] = dict(**setting, best_epochs=epochs)
    runs, seeds = pd.DataFrame(runs), pd.DataFrame(seeds)
    check(bool((runs["epochs_run"] < MAX_EPOCHS).all() and (seeds["epochs_run"] < MAX_EPOCHS).all()),
          f"every run stopped before the limit of {MAX_EPOCHS} epochs")
    check(all(np.isfinite(p).all() for m in preds.values() for o in m.values() for p in o.values()),
          "every prediction is a number")

    # compare with the baselines on validation
    old = pd.read_csv(paths[FILES[2]], dtype={"cell": str, "target_month": str})
    old = val[["cell", "target_month"]].merge(old, on=["cell", "target_month"], how="left", validate="one_to_one")
    check(len(old) == len(val) and np.array_equal(old["y_count"].to_numpy(float), y_count),
          "script 27 predictions match the validation rows and targets")
    score = {n: (old[f"{n}_score"].to_numpy(float), old[f"{n}_count"].to_numpy(float)) for n in BASELINES}
    for m in ("MLP", "G"):
        score[m] = (preds[m]["binary"]["val"], preds[m]["poisson"]["val"])
    month_values = val["target_month"].to_numpy()
    universe = val["in_report_universe"].to_numpy() == 1
    base = float(y_any.mean())
    ranked = {n: Ranked(y_any, s) for n, (s, _) in score.items()}
    check(abs(ranked["G"].ap() - average_precision_score(y_any, score["G"][0])) < 1e-9,
          "average precision equals scikit-learn's")
    metrics, monthly = [], []
    for n, (s, c) in score.items():
        m = monthly_scores(month_values, y_count, y_any, s, c)
        monthly.append(m.assign(model=n))
        r = dict(model=n, ap=ranked[n].ap(), ap_gain_over_base=ranked[n].ap() - base,
                 ap_report_cells=Ranked(y_any[universe], s[universe]).ap(), roc_auc=float(roc_auc_score(y_any, s)),
                 top_share=float(m["top_share"].mean()), poisson_deviance=poisson_deviance(y_count, c),
                 mae=float(np.mean(np.abs(y_count - c))))
        if n in ("MLP", "G"):
            r["f1_threshold"], r["precision"], r["recall"], r["f1"] = best_f1_threshold(y_any, s)
        metrics.append(r)
    metrics, monthly = pd.DataFrame(metrics), pd.concat(monthly, ignore_index=True)

    month_index = pd.factorize(month_values, sort=True)[0]
    draws = month_draws(month_index.max() + 1, BOOTSTRAP_N)
    boot_ap = {n: bootstrap_ap(r, month_index, draws) for n, r in ranked.items()}
    per_month = {n: monthly[monthly["model"] == n].sort_values("month")["top_share"].to_numpy() for n in score}
    diffs = []
    for versus in ("B3", "MLP", "B2", "B1_mean12", "B1_same_month", "B0"):
        for metric, boot, point in (("ap", boot_ap, {n: r.ap() for n, r in ranked.items()}),
                                    ("top_share", {n: v[draws].mean(axis=1) for n, v in per_month.items()},
                                     {n: float(v.mean()) for n, v in per_month.items()})):
            lo, hi = np.percentile(boot["G"] - boot[versus], [2.5, 97.5])
            diffs.append(dict(model="G", versus=versus, metric=metric, difference=point["G"] - point[versus],
                              low=float(lo), high=float(hi)))
    diffs = pd.DataFrame(diffs)

    # write
    for s, d, name in (("val", val, "val_predictions_28.csv.gz"), ("test", test, "test_predictions_28.csv.gz")):
        keep = ["cell", "target_month", "in_report_universe"] + (["y_count", "y_any"] if s == "val" else [])
        out = d[keep].copy()
        for m in ("MLP", "G"):
            out[f"{m}_score"], out[f"{m}_count"] = preds[m]["binary"][s], preds[m]["poisson"][s]
        out.to_csv(out_dir / name, index=False, float_format="%.6g")
    metrics.to_csv(out_dir / "metrics_28.csv", index=False)
    monthly.to_csv(out_dir / "monthly_28.csv", index=False)
    diffs.to_csv(out_dir / "differences_28.csv", index=False)
    runs.to_csv(out_dir / "runs_28.csv", index=False)
    seeds.to_csv(out_dir / "seeds_28.csv", index=False)
    f1 = {m: float(metrics.loc[metrics["model"] == m, "f1_threshold"].iloc[0]) for m in ("MLP", "G")}
    (out_dir / "chosen_28.json").write_text(json.dumps(dict(
        chosen_on=f"validation {VAL_YEAR}", prediction=f"mean over seeds {list(SEEDS)}", settings=chosen,
        f1_thresholds=f1, features=FEATURES, learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
        months_per_step=MONTHS_PER_STEP, patience=PATIENCE, inputs_sha256=hashes), indent=2))
    summary = dict(script="28", device=device, torch=torch.__version__, train_rows=len(train), val_rows=len(val),
                   test_rows=len(test), cells=len(cells), links=len(edges), base_rate=base,
                   metrics=json.loads(metrics.to_json(orient="records")), differences=diffs.to_dict(orient="records"),
                   problems=problems, labels="scores Measured (Chicago 311, validation year only); settings [Assumed]")
    (out_dir / "summary_28.json").write_text(json.dumps(summary, indent=2))

    print(f"\nSUMMARY (28)  graph model on validation {VAL_YEAR}  [Chicago 311; Measured]")
    print(f"train {len(train):,} rows; validation {len(val):,}; test {len(test):,} predicted, not scored; "
          f"{len(cells):,} cells, {len(edges):,} links; {device}")
    print("model              AP  gain_over_base  AP_report_cells  ROC_AUC  top10%_share  deviance     MAE")
    for r in metrics.itertuples():
        dev = "n/a" if r.poisson_deviance is None or pd.isna(r.poisson_deviance) else f"{r.poisson_deviance:.4f}"
        print(f"{r.model:<14} {r.ap:.4f}  {r.ap_gain_over_base:>14.4f}  {r.ap_report_cells:>15.4f}  {r.roc_auc:>7.4f}  "
              f"{r.top_share:>12.4f}  {dev:>8}  {r.mae:>6.4f}")
    print("G minus another, 95% interval over months:")
    for r in diffs.itertuples():
        print(f"  vs {r.versus:<14} {r.metric:<9} {r.difference:+.4f}  [{r.low:+.4f}, {r.high:+.4f}]")
    for m in ("G", "MLP"):
        for o in ("binary", "poisson"):
            s = seeds[(seeds["model"] == m) & (seeds["objective"] == o)]
            c = chosen[m][o]
            print(f"  {m:<3} {o:<7} layers={c['layers']} hidden={c['hidden']:<3} seeds: "
                  f"{'deviance' if o == 'poisson' else 'AP'} {s['val_score'].min():.4f} to {s['val_score'].max():.4f}, "
                  f"top10% {s['top_share'].min():.4f} to {s['top_share'].max():.4f}")
    print(f"minutes {(time.time() - t0) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

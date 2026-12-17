# ---------------------------------------------------------------------------
# IRAT major project | Phase 5 (prediction) | Tier 3 | script 27
#
# WHAT IT DOES
#   Fits the baselines of the Phase 5 design (sections 5, 6 and 7) on the training months of the script 26
#   panel and scores them on the validation year (config.VAL_YEAR). Test and held-back rows are thrown away
#   while the file is read: nothing here sees them.
#     B0   last month's count (its yes/no rule is count > 0; the count is also the ranking score)
#     B1   two seasonal rules, both kept: the same calendar month one year before, and the 12-month mean
#     B2   logistic regression (at least one report) and Poisson regression (count)
#     B3   gradient-boosted trees (LightGBM), binary and Poisson, with the neighbour features
#     mean the training mean for every cell (reference for the count errors, not a baseline to beat)
#   Binary scores (average precision, ROC-AUC) come from the yes/no model; the top-10% hit share, Poisson
#   deviance and MAE come from the count model. For B0 and B1 one number does both.
#   Settings are chosen on the validation year only: yes/no models by average precision, count models by
#   Poisson deviance. 95% intervals of the differences: resampling whole validation months
#   (config.BOOTSTRAP_N times). Twelve months is few and the settings were chosen on them, so these
#   intervals are a guide; the exit rule (design section 9) is judged on the test years by script 29.
#   Writes results/phase5_27_baselines/: metrics_27.csv, monthly_27.csv, differences_27.csv,
#     importance_27.csv, chosen_27.json (settings script 29 uses), summary_27.json
#   and data/processed/chicago/val_predictions_27.csv.gz (not in Git; script 28 compares with it).
#
# HOW TO RUN (laptop, D:\irat-major, inside .venv)
#   python -m pip install lightgbm                    (once; also in requirements.txt)
#   python scripts\27_chicago_baselines.py            about 5 to 20 minutes [Assumed]
#   python -m pytest tests\test_chicago_baselines.py -q
#
# EXPECTED
#   564,874 training rows and 63,948 validation rows (validation base rate 0.2872); every model has average
#   precision above the base rate; no model stops at the round limit; then ALL CHECKS PASSED. LightGBM
#   numbers can differ in the third decimal between computers.
#
# PASTE BACK
#   Everything from "SUMMARY (27)" to the end.
# ---------------------------------------------------------------------------
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C  # noqa: E402


def load_script(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


m26 = load_script("panel26", "26_chicago_panel.py")

FEATURES = list(m26.FEATURES)
LOG_FEATURES = list(m26.HISTORY + m26.NEIGHBOUR)      # counts and months: log(1 + x) for the linear models
RES_DIR = C.RESULTS / "phase5_27_baselines"
PRED_PATH = C.PROCESSED / "chicago" / "val_predictions_27.csv.gz"
SEED = 1
LOGIT_C = (0.01, 0.1, 1.0, 10.0)                      # [Assumed] settings tried
POISSON_ALPHA = (1e-6, 1e-4, 1e-2)                    # [Assumed]
TREE_GRID = tuple(dict(num_leaves=n, min_data_in_leaf=m) for n in (15, 31, 63) for m in (100, 500))   # [Assumed]
TREE_RATE = 0.05                                      # [Assumed]
TREE_MAX_ROUNDS = 3000                                # [Assumed] upper limit; early stopping decides
TREE_STOP = 100                                       # [Assumed] rounds without gain before stopping
RULES = ("B0", "B1_same_month", "B1_mean12")
RULE_COLUMN = {"B0": "n_t", "B1_same_month": "same_month_ly", "B1_mean12": "mean12"}
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


# ---------------- pure functions (tested in tests/test_chicago_baselines.py) ----------------
class Ranked:
    """Average precision of one set of scores, fast enough to repeat with different row weights. Rows with the
    same score are treated as one step (as scikit-learn does)."""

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
    """Share of all reports that fall in the k cells with the highest score. Cells tied at the cut-off count in
    proportion to the places left (the average over random tie-breaking). NaN when there are no reports."""
    y, score = np.asarray(y, float), np.asarray(score, float)
    if not 0 < k <= len(y):
        raise ValueError("k must be between 1 and the number of cells")
    total = y.sum()
    if total == 0:
        return float("nan")
    cut = np.partition(score, len(score) - k)[len(score) - k]
    above, tied = score > cut, score == cut
    return float((y[above].sum() + (k - above.sum()) * y[tied].mean()) / total)


def monthly_scores(months, y_count, y_any, ap_score, rank_score, top_k=C.TOP_K):
    """Per target month: base rate, average precision, top-k hit share."""
    rows = []
    months = np.asarray(months)
    for m in sorted(set(months)):
        i = months == m
        k = max(1, int(round(top_k * i.sum())))
        rows.append(dict(month=str(m), cells=int(i.sum()), k=k, base_rate=float(y_any[i].mean()),
                         ap=Ranked(y_any[i], ap_score[i]).ap(), top_share=top_share(y_count[i], rank_score[i], k)))
    return pd.DataFrame(rows)


def poisson_deviance(y, mu):
    """Mean Poisson deviance. None when a zero prediction meets a count above zero (the deviance is infinite)."""
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    if np.any(mu < 0) or np.any((mu == 0) & (y > 0)):
        return None
    ratio = np.divide(y, mu, out=np.ones_like(y), where=(y > 0) & (mu > 0))
    return float(2.0 * np.mean(y * np.log(ratio) - (y - mu)))


def best_f1_threshold(y, score):
    """(threshold, precision, recall, F1) of the rule score >= threshold with the highest F1."""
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


def month_draws(n_months, n_draws, seed=SEED):
    """n_draws resamples of the month positions, with replacement."""
    return np.random.default_rng(seed).integers(0, n_months, size=(n_draws, n_months))


def bootstrap_ap(ranked, month_index, draws):
    """Average precision on every resample of whole months. month_index: month position of every row."""
    n = draws.shape[1]
    return np.array([ranked.ap(np.bincount(d, minlength=n)[month_index]) for d in draws])


def interval(values):
    """2.5th and 97.5th percentile."""
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


class Linear:
    """Feature table for the linear models. Every number used to fill, scale or flag comes from the training
    rows given to fit()."""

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
        missing = X[self.flags].isna().to_numpy(float)
        Z = ((X.fillna(self.fill) - self.mean) / self.std).to_numpy(float)
        month = df["month_of_year"].to_numpy(int)
        one_hot = (month[:, None] == np.arange(1, 13)[None, :]).astype(float)
        return np.hstack([Z, missing, one_hot])


# ---------------- loading ----------------
def load_train_val(path, chunk=200_000):
    """Training and validation rows of the panel. Other splits are dropped chunk by chunk, never kept."""
    keep = list(m26.ID_COLUMNS) + FEATURES + list(m26.TARGETS)
    parts = []
    for c in pd.read_csv(path, usecols=keep, chunksize=chunk, dtype={"cell": str, "month": str, "target_month": str, "split": str}):
        parts.append(c[c["split"].isin(["train", "val"])])
    d = pd.concat(parts, ignore_index=True)
    return d[d["split"] == "train"].reset_index(drop=True), d[d["split"] == "val"].reset_index(drop=True)


# ---------------- models ----------------
def fit_linear(train, val):
    """B2. Returns (yes/no scores, count predictions, chosen settings)."""
    from sklearn.linear_model import LogisticRegression, PoissonRegressor
    pre = Linear().fit(train)
    X, V = pre.transform(train), pre.transform(val)
    best_p, best_mu = None, None
    for c in LOGIT_C:
        m = LogisticRegression(C=c, solver="newton-cholesky", max_iter=200).fit(X, train["y_any"])
        p = m.predict_proba(V)[:, 1]
        ap = Ranked(val["y_any"], p).ap()
        print(f"  logistic C={c:g}: validation AP {ap:.5f}")
        if best_p is None or ap > best_p[0]:
            best_p = (ap, c, p)
    for a in POISSON_ALPHA:
        m = PoissonRegressor(alpha=a, solver="newton-cholesky", max_iter=200).fit(X, train["y_count"])
        mu = m.predict(V)
        dev = poisson_deviance(val["y_count"], mu)
        print(f"  Poisson alpha={a:g}: validation deviance {dev:.5f}")
        if best_mu is None or dev < best_mu[0]:
            best_mu = (dev, a, mu)
    return best_p[2], best_mu[2], dict(logistic_C=best_p[1], poisson_alpha=best_mu[1])


def fit_tree(train, val, objective, extra, rounds=TREE_MAX_ROUNDS):
    """One LightGBM model with early stopping on the validation year. Returns (booster, predictions)."""
    import lightgbm as lgb
    label = "y_any" if objective == "binary" else "y_count"
    params = dict(objective=objective, metric="average_precision" if objective == "binary" else "poisson",
                  learning_rate=TREE_RATE, seed=SEED, deterministic=True, force_row_wise=True, verbosity=-1, **extra)
    dtrain = lgb.Dataset(train[FEATURES], label=train[label])
    dval = lgb.Dataset(val[FEATURES], label=val[label], reference=dtrain)
    model = lgb.train(params, dtrain, num_boost_round=rounds, valid_sets=[dval],
                      callbacks=[lgb.early_stopping(TREE_STOP, verbose=False)])
    return model, model.predict(val[FEATURES], num_iteration=model.best_iteration)


def fit_trees(train, val):
    """B3. Returns (yes/no scores, count predictions, chosen settings, importance table)."""
    best = {}
    for objective in ("binary", "poisson"):
        for extra in TREE_GRID:
            model, pred = fit_tree(train, val, objective, extra)
            score = -Ranked(val["y_any"], pred).ap() if objective == "binary" else poisson_deviance(val["y_count"], pred)
            name = "AP" if objective == "binary" else "deviance"
            print(f"  trees {objective:<7} leaves={extra['num_leaves']:<2} min_leaf={extra['min_data_in_leaf']:<3} "
                  f"rounds={model.best_iteration:<4} validation {name} {abs(score):.5f}")
            if objective not in best or score < best[objective][0]:
                best[objective] = (score, extra, model, pred)
    imp = pd.DataFrame({"feature": FEATURES})
    chosen = {}
    for objective, (_, extra, model, _) in best.items():
        gain = model.feature_importance("gain", iteration=model.best_iteration)
        imp[f"gain_share_{objective}"] = gain / gain.sum() if gain.sum() else 0.0
        chosen[objective] = dict(**extra, learning_rate=TREE_RATE, rounds=int(model.best_iteration))
    return best["binary"][3], best["poisson"][3], chosen, imp


# ---------------- main ----------------
def main():
    t0 = time.time()
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.metrics import average_precision_score, roc_auc_score

    path = m26.PANEL_PATH
    if not path.exists():
        print(f"STOP: {path} not found. Run script 26 first.")
        sys.exit(1)
    train, val = load_train_val(path)
    s26 = json.loads((m26.RES_DIR / "summary_26.json").read_text())
    want = {r["split"]: r for r in s26["splits"]}
    check(len(train) == want["train"]["rows"] and len(val) == want["val"]["rows"],
          f"{len(train):,} training and {len(val):,} validation rows (script 26: {want['train']['rows']:,} and {want['val']['rows']:,})")
    check(train["target_month"].max() <= C.TRAIN_END and set(val["target_month"].str[:4]) == {str(C.VAL_YEAR)},
          f"training targets end {train['target_month'].max()}; validation targets are all {C.VAL_YEAR}; no test row loaded")
    check(not set(FEATURES) & (set(m26.TARGETS) | set(m26.ID_COLUMNS)), f"{len(FEATURES)} features; no target or id column among them")

    y_any, y_count = val["y_any"].to_numpy(float), val["y_count"].to_numpy(float)
    months = val["target_month"].to_numpy()
    month_index = pd.factorize(months, sort=True)[0]
    universe = val["in_report_universe"].to_numpy() == 1

    # predictions: name -> (yes/no score, count prediction)
    preds, chosen = {}, {}
    mean = float(train["y_count"].mean())
    preds["mean"] = (np.full(len(val), float(train["y_any"].mean())), np.full(len(val), mean))
    for name in RULES:
        v = val[RULE_COLUMN[name]].to_numpy(float)
        preds[name] = (v, v)
    print("fitting B2 (linear models)")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        p, mu, chosen["B2"] = fit_linear(train, val)
    check(not any(issubclass(w.category, ConvergenceWarning) for w in caught), "linear models converged")
    preds["B2"] = (p, mu)
    print(f"fitting B3 (trees, {2 * len(TREE_GRID)} fits)")
    p, mu, chosen["B3"], importance = fit_trees(train, val)
    preds["B3"] = (p, mu)
    check(all(chosen["B3"][k]["rounds"] < TREE_MAX_ROUNDS for k in chosen["B3"]), "trees stopped before the round limit")
    check(all(np.isfinite(a).all() and np.isfinite(b).all() for a, b in preds.values()), "every validation prediction is a number")

    # scores
    base, base_u = float(y_any.mean()), float(y_any[universe].mean())
    check(abs(base - want["val"]["positive_all"]) < 1e-9, f"validation base rate {base:.4f} equals script 26")
    ranked = {n: Ranked(y_any, s) for n, (s, _) in preds.items()}
    check(all(abs(ranked[n].ap() - average_precision_score(y_any, preds[n][0])) < 1e-9 for n in preds),
          "average precision equals scikit-learn's for every model")
    rows, monthly = [], []
    for n, (score, count) in preds.items():
        m = monthly_scores(months, y_count, y_any, score, count)
        monthly.append(m.assign(model=n))
        ap = ranked[n].ap()
        row = dict(model=n, ap=ap, ap_gain_over_base=ap - base, ap_report_cells=Ranked(y_any[universe], score[universe]).ap(),
                   roc_auc=float(roc_auc_score(y_any, score)), top_share=float(m["top_share"].mean()),
                   poisson_deviance=poisson_deviance(y_count, count), mae=float(np.mean(np.abs(y_count - count))))
        if n in ("B2", "B3"):
            row["f1_threshold"], row["precision"], row["recall"], row["f1"] = best_f1_threshold(y_any, score)
        rows.append(row)
    metrics = pd.DataFrame(rows)
    monthly = pd.concat(monthly, ignore_index=True)
    check(all(metrics.loc[metrics["model"] != "mean", "ap"] > base), "every model beats the base rate in average precision")

    # differences with intervals, by resampling months
    best = max(("B2", "B3"), key=lambda n: ranked[n].ap())
    print(f"resampling months {C.BOOTSTRAP_N:,} times ...")
    draws = month_draws(month_index.max() + 1, C.BOOTSTRAP_N)
    used = list(RULES) + ["B2", "B3"]
    boot_ap = {n: bootstrap_ap(ranked[n], month_index, draws) for n in used}
    per_month = {n: monthly[monthly["model"] == n].sort_values("month")["top_share"].to_numpy() for n in used}
    boot_top = {n: per_month[n][draws].mean(axis=1) for n in used}
    other = "B2" if best == "B3" else "B3"
    diffs = []
    for versus in list(RULES) + [other]:
        for metric, boot, point in (("ap", boot_ap, {n: ranked[n].ap() for n in used}),
                                    ("top_share", boot_top, {n: float(per_month[n].mean()) for n in used})):
            lo, hi = interval(boot[best] - boot[versus])
            diffs.append(dict(model=best, versus=versus, metric=metric, difference=point[best] - point[versus], low=lo, high=hi))
    diffs = pd.DataFrame(diffs)

    # write
    RES_DIR.mkdir(parents=True, exist_ok=True)
    PRED_PATH.parent.mkdir(parents=True, exist_ok=True)
    out = val[["cell", "target_month", "in_report_universe", "y_count", "y_any"]].copy()
    for n in used:
        out[f"{n}_score"], out[f"{n}_count"] = preds[n][0], preds[n][1]
    out.to_csv(PRED_PATH, index=False, float_format="%.6g", compression={"method": "gzip", "compresslevel": 4, "mtime": 0})
    metrics.to_csv(RES_DIR / "metrics_27.csv", index=False)
    monthly.to_csv(RES_DIR / "monthly_27.csv", index=False)
    diffs.to_csv(RES_DIR / "differences_27.csv", index=False)
    importance.to_csv(RES_DIR / "importance_27.csv", index=False)
    thresholds = {n: float(metrics.loc[metrics["model"] == n, "f1_threshold"].iloc[0]) for n in ("B2", "B3")}
    (RES_DIR / "chosen_27.json").write_text(json.dumps(dict(
        chosen_on=f"validation {C.VAL_YEAR}", best_model=best, to_beat_on_test=list(RULES), settings=chosen,
        f1_thresholds=thresholds, features=FEATURES, seed=SEED), indent=2))
    summary = dict(script="27", train_rows=len(train), val_rows=len(val), base_rate=base, base_rate_report_cells=base_u,
                   best_model=best, metrics=json.loads(metrics.to_json(orient="records")),
                   differences=diffs.to_dict(orient="records"), bootstrap=C.BOOTSTRAP_N, top_k=C.TOP_K, problems=problems,
                   labels="all scores Measured (Chicago 311, validation year only); model settings tried [Assumed]")
    (RES_DIR / "summary_27.json").write_text(json.dumps(summary, indent=2, default=str))

    print(f"\nSUMMARY (27)  baselines on validation {C.VAL_YEAR}  [Chicago 311; Measured]")
    print(f"train {len(train):,} rows (targets to {C.TRAIN_END}); validation {len(val):,} rows; base rate {base:.4f} "
          f"(report cells {base_u:.4f}); test years not read")
    print("model              AP  gain_over_base  AP_report_cells  ROC_AUC  top10%_share  deviance     MAE")
    for r in metrics.itertuples():
        dev = "n/a" if r.poisson_deviance is None or pd.isna(r.poisson_deviance) else f"{r.poisson_deviance:.4f}"
        print(f"{r.model:<14} {r.ap:.4f}  {r.ap_gain_over_base:>14.4f}  {r.ap_report_cells:>15.4f}  {r.roc_auc:>7.4f}  "
              f"{r.top_share:>12.4f}  {dev:>8}  {r.mae:>6.4f}")
    print(f"best model (validation AP): {best}. {best} minus another, 95% interval over months:")
    for r in diffs.itertuples():
        print(f"  vs {r.versus:<14} {r.metric:<9} {r.difference:+.4f}  [{r.low:+.4f}, {r.high:+.4f}]")
    b = chosen["B3"]
    print(f"settings: B2 logistic C={chosen['B2']['logistic_C']:g}, Poisson alpha={chosen['B2']['poisson_alpha']:g}; "
          + "; ".join(f"B3 {k} leaves={v['num_leaves']} min_leaf={v['min_data_in_leaf']} rounds={v['rounds']}" for k, v in b.items()))
    top5 = importance.sort_values("gain_share_poisson", ascending=False).head(5)
    print("B3 count model, five largest gain shares: " + ", ".join(f"{r.feature} {r.gain_share_poisson:.3f}" for r in top5.itertuples()))
    print(f"minutes {(time.time() - t0) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# IRAT major project | Phase 5 (prediction) | Tier 3 | script 29
#
# WHAT IT DOES
#   Scores the test years (config.TEST_YEARS) ONCE and applies the exit rule of the Phase 5 design (section 9).
#   Nothing is chosen here: every setting and threshold comes from scripts 27 and 28.
#     1. Refits B2 and B3 on the training months with the settings in chosen_27.json and takes G and MLP from
#        the script 28 prediction files.
#     2. Checks that the validation scores come out the same as in scripts 27 and 28. If any check fails it
#        STOPS before a single test target has been read.
#     3. Writes results/phase5_29_test/lock_29.json (fingerprints of the inputs). A later run with other inputs
#        is refused.
#     4. Scores B0, both B1 rules, B2, B3, MLP and G on the test years, with 95% intervals from resampling
#        whole test months (config.BOOTSTRAP_N times).
#   Exit rule, fixed here before testing:
#     prediction works  the best model (highest validation average precision among B2, B3 and G; MLP is a check,
#                       not a design model) beats B0 and both B1 rules on average precision AND top-10% share,
#                       each difference with its interval above zero.
#     graph helps       G beats B3 the same way; otherwise "no gain from the graph".
#   Writes results/phase5_29_test/: metrics_29.csv, monthly_29.csv, by_year_29.csv, differences_29.csv,
#   summary_29.json, lock_29.json, and data/processed/chicago/test_predictions_29.csv.gz (not in Git).
#
# NEEDS  data/processed/chicago/ panel, cell graph, val_predictions_27.csv.gz and (in any folder below it)
#        val_predictions_28.csv.gz and test_predictions_28.csv.gz; results/phase5_27_baselines/ and
#        results/phase5_28_graph/.
#
# HOW TO RUN (laptop, D:\irat-major, inside .venv)
#   python -m pytest tests\test_chicago_test.py -q
#   python scripts\29_chicago_test.py --rehearsal     first: the validation year stands in for the test years,
#                                                     no test row is read, output in data/processed (not in Git)
#   python scripts\29_chicago_test.py                 the real run, once. About 5 minutes [Assumed]
#
# EXPECTED
#   Rehearsal and real run end with ALL CHECKS PASSED. Real run: 191,844 test rows, 121,475 reports, base rate
#   0.3315. No score is expected in advance.
#
# PASTE BACK
#   Everything from "SUMMARY (29)" to the end (rehearsal first).
# ---------------------------------------------------------------------------
import argparse
import gzip
import hashlib
import importlib.util
import json
import sys
import time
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


b = load_script("base27_for29", "27_chicago_baselines.py")

CHICAGO = C.PROCESSED / "chicago"
RES27 = C.RESULTS / "phase5_27_baselines"
RES28 = C.RESULTS / "phase5_28_graph"
RES_DIR = C.RESULTS / "phase5_29_test"
REHEARSAL_DIR = CHICAGO / "rehearsal_29"
BASELINES = ("B0", "B1_same_month", "B1_mean12")
MODELS = BASELINES + ("B2", "B3", "MLP", "G")
CANDIDATES = ("B2", "B3", "G")                  # the best of these (validation AP) carries the exit rule
COMPARE = tuple((m, v) for m in ("B2", "B3", "MLP", "G") for v in BASELINES) + (("B3", "B2"), ("G", "B3"), ("G", "MLP"))
SAME = 5e-4                                     # largest gap allowed when a validation score is recomputed
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text, flush=True)
    if not ok:
        problems.append(text)
    return ok


def stop_if_problems(stage):
    if problems:
        print(f"STOP: a check failed {stage}. " + "; ".join(problems))
        sys.exit(1)


# ---------------- pure functions (tested in tests/test_chicago_test.py) ----------------
def find_file(folder, stem):
    """stem.gz (or stem, if it was unpacked) in the folder or below. Two copies that differ are refused."""
    for name in (stem + ".gz", stem):
        hits = sorted(p for p in Path(folder).rglob(name) if p.is_file())
        if hits:
            if len({hashlib.sha256(p.read_bytes()).hexdigest() for p in hits}) > 1:
                raise ValueError(f"different copies of {name}: " + ", ".join(str(p) for p in hits))
            return hits[0]
    raise FileNotFoundError(f"{stem}(.gz) not found under {folder}")


def sha256_like(path, name):
    """SHA-256 of the file as it was called `name`: with .gz the file itself, without it the unpacked content."""
    data = Path(path).read_bytes()
    if not name.endswith(".gz") and Path(path).suffix == ".gz":
        data = gzip.decompress(data)
    return hashlib.sha256(data).hexdigest()


def join_predictions(keys, preds, columns):
    """columns of preds in the row order of keys (cell, target_month). Every row must be there exactly once and
    preds must hold no other row."""
    out = keys[["cell", "target_month"]].merge(preds, on=["cell", "target_month"], how="left", validate="one_to_one")
    if len(preds) != len(keys) or out[list(columns)].isna().any().any():
        raise ValueError(f"predictions do not cover the rows one to one ({len(preds):,} for {len(keys):,} rows)")
    return out[list(columns)]


def best_model(validation_ap):
    return max(CANDIDATES, key=lambda m: validation_ap[m])


def beats(diffs, model, versus):
    """True when the model is above every rival on average precision and top share, intervals above zero."""
    d = diffs[(diffs["model"] == model) & (diffs["versus"].isin(versus))]
    if len(d) != 2 * len(versus):
        raise ValueError(f"missing differences for {model} against {versus}")
    return bool((d["low"] > 0).all())


def write_or_check_lock(path, lock):
    """First run writes the lock. Later runs must have the same inputs and rule."""
    path = Path(path)
    if path.exists():
        old = json.loads(path.read_text())
        changed = sorted(k for k in set(old) | set(lock) if old.get(k) != lock.get(k))
        if changed:
            raise ValueError("the test years were already opened with other inputs: " + ", ".join(changed))
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lock, indent=2))
    return True


def f1_at(y, score, threshold):
    """(precision, recall, F1) of the rule score >= threshold."""
    y, hit = np.asarray(y, float), np.asarray(score, float) >= threshold
    tp, n, pos = float(y[hit].sum()), float(hit.sum()), float(y.sum())
    return (tp / n if n else 0.0, tp / pos if pos else 0.0, 2 * tp / (n + pos) if n + pos else 0.0)


def load_split(path, split, targets=True, chunk=200_000):
    """Rows of one split, without keeping any other. targets=False reads keys only."""
    cols = ["cell", "target_month", "split", "in_report_universe"]
    if targets:
        cols += b.FEATURES + list(b.m26.TARGETS)
    parts = [c[c["split"] == split] for c in
             pd.read_csv(path, usecols=cols, chunksize=chunk, dtype={"cell": str, "target_month": str, "split": str})]
    return pd.concat(parts, ignore_index=True)


# ---------------- scoring ----------------
def score(rows, preds, thresholds):
    """Metrics, per month, per year, differences. rows: the scored rows; preds: model -> (score, count)."""
    from sklearn.metrics import roc_auc_score
    y_any, y_count = rows["y_any"].to_numpy(float), rows["y_count"].to_numpy(float)
    months = rows["target_month"].to_numpy()
    month_index = pd.factorize(months, sort=True)[0]
    universe = rows["in_report_universe"].to_numpy() == 1
    base = float(y_any.mean())
    draws = b.month_draws(month_index.max() + 1, C.BOOTSTRAP_N)
    ranked = {n: b.Ranked(y_any, s) for n, (s, _) in preds.items()}
    monthly = pd.concat([b.monthly_scores(months, y_count, y_any, s, c).assign(model=n) for n, (s, c) in preds.items()],
                        ignore_index=True)
    per_month = {n: monthly[monthly["model"] == n].sort_values("month")["top_share"].to_numpy() for n in preds}
    boot = dict(ap={n: b.bootstrap_ap(r, month_index, draws) for n, r in ranked.items()},
                top_share={n: v[draws].mean(axis=1) for n, v in per_month.items()})
    point = dict(ap={n: r.ap() for n, r in ranked.items()}, top_share={n: float(v.mean()) for n, v in per_month.items()})

    metrics, by_year = [], []
    year = np.array([m[:4] for m in months])
    for n, (s, c) in preds.items():
        r = dict(model=n)
        for k in ("ap", "top_share"):
            r[k] = point[k][n]
            r[k + "_low"], r[k + "_high"] = b.interval(boot[k][n])
        r.update(ap_gain_over_base=point["ap"][n] - base, ap_report_cells=b.Ranked(y_any[universe], s[universe]).ap(),
                 roc_auc=float(roc_auc_score(y_any, s)), poisson_deviance=b.poisson_deviance(y_count, c),
                 mae=float(np.mean(np.abs(y_count - c))))
        if n in thresholds:
            r["threshold"] = thresholds[n]
            r["precision"], r["recall"], r["f1"] = f1_at(y_any, s, thresholds[n])
        metrics.append(r)
        for y in sorted(set(year)):
            i = year == y
            m = monthly[(monthly["model"] == n) & (monthly["month"].str[:4] == y)]
            by_year.append(dict(model=n, year=y, base_rate=float(y_any[i].mean()), ap=b.Ranked(y_any[i], s[i]).ap(),
                                top_share=float(m["top_share"].mean())))
    diffs = []
    for model, versus in COMPARE:
        for k in ("ap", "top_share"):
            lo, hi = b.interval(boot[k][model] - boot[k][versus])
            diffs.append(dict(model=model, versus=versus, metric=k, difference=point[k][model] - point[k][versus],
                              low=lo, high=hi))
    return pd.DataFrame(metrics), monthly, pd.DataFrame(by_year), pd.DataFrame(diffs), base


# ---------------- main ----------------
def main(argv=None):
    from sklearn.linear_model import LogisticRegression, PoissonRegressor
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--rehearsal", action="store_true")
    args = ap_.parse_args(argv)
    t0 = time.time()
    problems.clear()
    split = "val" if args.rehearsal else "test"
    out_dir = REHEARSAL_DIR if args.rehearsal else RES_DIR
    if args.rehearsal:
        print("REHEARSAL: validation year in place of the test years; no test row is read")

    panel = b.m26.PANEL_PATH
    chosen27 = json.loads((RES27 / "chosen_27.json").read_text())
    chosen28 = json.loads((RES28 / "chosen_28.json").read_text())
    old = pd.concat([pd.read_csv(RES27 / "metrics_27.csv"), pd.read_csv(RES28 / "metrics_28.csv").query("model in ['MLP', 'G']")])
    old = old.set_index("model")
    files = {s: find_file(CHICAGO, f"{s}_predictions_28.csv") for s in ("val", "test")}

    # ---- same inputs as script 28 saw ----
    for name, want in chosen28["inputs_sha256"].items():
        got = sha256_like(CHICAGO / (name if name.endswith(".gz") else name + ".gz"), name)
        check(got == want, f"{name} is the file script 28 was given")
    check(chosen27["features"] == b.FEATURES and chosen28["features"] == b.FEATURES, "scripts 27 and 28 used the same features")

    # ---- refit and reproduce validation ----
    train, val = b.load_train_val(panel)
    pre = b.Linear().fit(train)
    X = pre.transform(train)
    s2, s3 = chosen27["settings"]["B2"], chosen27["settings"]["B3"]
    logit = LogisticRegression(C=s2["logistic_C"], solver="newton-cholesky", max_iter=200).fit(X, train["y_any"])
    pois = PoissonRegressor(alpha=s2["poisson_alpha"], solver="newton-cholesky", max_iter=200).fit(X, train["y_count"])
    del X
    print("refitting B3 ...", flush=True)
    trees = {}
    for objective in ("binary", "poisson"):
        s = s3[objective]
        model, _ = b.fit_tree(train, val, objective, dict(num_leaves=s["num_leaves"], min_data_in_leaf=s["min_data_in_leaf"]),
                              rounds=s["rounds"])
        check(model.best_iteration == s["rounds"] and s["learning_rate"] == b.TREE_RATE,
              f"B3 {objective} refitted with {s['rounds']} rounds")
        trees[objective] = model

    def predict(rows, graph_file):
        out = {n: (rows[b.RULE_COLUMN[n]].to_numpy(float),) * 2 for n in BASELINES}
        Z = pre.transform(rows)
        out["B2"] = (logit.predict_proba(Z)[:, 1], pois.predict(Z))
        out["B3"] = tuple(trees[o].predict(rows[b.FEATURES], num_iteration=s3[o]["rounds"]) for o in ("binary", "poisson"))
        cols = ["MLP_score", "MLP_count", "G_score", "G_count"]
        g = join_predictions(rows, pd.read_csv(graph_file, dtype={"cell": str, "target_month": str}), cols)
        for m in ("MLP", "G"):
            out[m] = (g[f"{m}_score"].to_numpy(float), g[f"{m}_count"].to_numpy(float))
        check(all(np.isfinite(a).all() and np.isfinite(c).all() for a, c in out.values()), "every prediction is a number")
        return out

    val_preds = predict(val, files["val"])
    y_any, y_count = val["y_any"].to_numpy(float), val["y_count"].to_numpy(float)
    for n, (s, c) in val_preds.items():
        m = b.monthly_scores(val["target_month"].to_numpy(), y_count, y_any, s, c)
        gap = max(abs(b.Ranked(y_any, s).ap() - old.loc[n, "ap"]), abs(m["top_share"].mean() - old.loc[n, "top_share"]))
        check(gap < SAME, f"{n}: validation scores as before (largest gap {gap:.6f})")
    best = best_model(old["ap"])
    thresholds = {**chosen27["f1_thresholds"], **chosen28["f1_thresholds"], "B0": 1.0}

    # ---- the rows to score: keys first, targets only after every check and the lock ----
    keys = load_split(panel, split, targets=False)
    s26 = {r["split"]: r for r in json.loads((b.m26.RES_DIR / "summary_26.json").read_text())["splits"]}
    check(len(keys) == s26[split]["rows"], f"{len(keys):,} rows to score (script 26: {s26[split]['rows']:,})")
    head = pd.read_csv(files[split], nrows=0).columns
    if not args.rehearsal:
        check(not set(head) & set(b.m26.TARGETS), "script 28 test predictions hold no target")
    join_predictions(keys, pd.read_csv(files[split], dtype={"cell": str, "target_month": str}), ["G_score"])
    stop_if_problems("before the test years were opened")
    if not args.rehearsal:
        lock = dict(best_model=best, rule="best model beats B0, B1_same_month, B1_mean12; G beats B3; AP and top share",
                    inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (panel, RES27 / "chosen_27.json", RES28 / "chosen_28.json", files["test"])})
        try:
            first = write_or_check_lock(out_dir / "lock_29.json", lock)
        except ValueError as e:
            print(f"STOP: {e}")
            sys.exit(1)
        check(True, "lock written: opening the test years" if first else "same inputs as the locked run: repeating it")

    rows = load_split(panel, split)
    preds = predict(rows, files[split])
    print(f"scoring and resampling months {C.BOOTSTRAP_N:,} times ...", flush=True)
    metrics, monthly, by_year, diffs, base = score(rows, preds, thresholds)
    reports = int(rows["y_count"].sum())
    check(reports == s26[split]["reports"] and abs(base - s26[split]["positive_all"]) < 1e-9,
          f"{reports:,} reports, base rate {base:.4f}, as script 26 counted")

    works = beats(diffs, best, BASELINES)
    graph = beats(diffs, "G", ("B3",))
    verdicts = {"best_model": best,
                "prediction": f"{best} beats B0 and both B1 rules" if works else f"{best} does not meet the rule",
                "graph": "the graph model beats the trees" if graph else "no gain from the graph"}

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / "metrics_29.csv", index=False)
    monthly.to_csv(out_dir / "monthly_29.csv", index=False)
    by_year.to_csv(out_dir / "by_year_29.csv", index=False)
    diffs.to_csv(out_dir / "differences_29.csv", index=False)
    pred_dir = out_dir if args.rehearsal else CHICAGO
    out = rows[["cell", "target_month", "in_report_universe", "y_count", "y_any"]].copy()
    for n, (s, c) in preds.items():
        out[f"{n}_score"], out[f"{n}_count"] = s, c
    out.to_csv(pred_dir / "test_predictions_29.csv.gz", index=False, float_format="%.6g",
               compression={"method": "gzip", "compresslevel": 4, "mtime": 0})
    (out_dir / "summary_29.json").write_text(json.dumps(dict(
        script="29", rehearsal=args.rehearsal, rows=len(rows), reports=reports, base_rate=base, verdicts=verdicts,
        metrics=json.loads(metrics.to_json(orient="records")), differences=diffs.to_dict(orient="records"),
        bootstrap=C.BOOTSTRAP_N, top_k=C.TOP_K, problems=problems,
        labels="scores Measured (Chicago 311); settings tried [Assumed]"), indent=2))

    name = f"REHEARSAL on validation {C.VAL_YEAR}" if args.rehearsal else f"TEST {C.TEST_YEARS[0]} to {C.TEST_YEARS[1]}"
    print(f"\nSUMMARY (29)  {name}  [Chicago 311; Measured]")
    print(f"{len(rows):,} rows; {reports:,} reports; base rate {base:.4f}; F1 of 'all positive' {2 * base / (1 + base):.4f}")
    print("model              AP  [95% interval]    top10%  [95% interval]    ROC_AUC  deviance     MAE      F1")
    for r in metrics.itertuples():
        dev = "n/a" if r.poisson_deviance is None or pd.isna(r.poisson_deviance) else f"{r.poisson_deviance:.4f}"
        f1 = "n/a" if pd.isna(r.f1) else f"{r.f1:.4f}"
        print(f"{r.model:<14} {r.ap:.4f}  [{r.ap_low:.4f}, {r.ap_high:.4f}]  {r.top_share:.4f}  "
              f"[{r.top_share_low:.4f}, {r.top_share_high:.4f}]  {r.roc_auc:>7.4f}  {dev:>8}  {r.mae:>6.4f}  {f1:>6}")
    print("differences, 95% interval over months:")
    for r in diffs[diffs["model"].isin([best, "G", "B3"])].itertuples():
        print(f"  {r.model:<3} vs {r.versus:<14} {r.metric:<9} {r.difference:+.4f}  [{r.low:+.4f}, {r.high:+.4f}]")
    print("by year (AP / top10%): " + "; ".join(
        f"{m} " + ", ".join(f"{r.year} {r.ap:.3f}/{r.top_share:.3f}" for r in by_year[by_year["model"] == m].itertuples())
        for m in ("B1_mean12", "B3", "G") if m in set(by_year["model"])))
    print(f"EXIT RULE  prediction: {verdicts['prediction']}")
    print(f"EXIT RULE  graph: {verdicts['graph']}")
    print(f"minutes {(time.time() - t0) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

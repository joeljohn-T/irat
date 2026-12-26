import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import claim_limits as K
from irat import clean_test as T
from irat import config as C

LOCK = T.RESULTS / "lock_66.json"
NAMES = dict(M="LightGBM with the rule's features", R="seasonal rule, 12 months", old="LightGBM of script 29", side="seasonal rule, 18 months", mean12="12-month mean")
problems = []


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


b = load("s27_for_66", "27_chicago_baselines.py")
FEATURES = list(b.FEATURES) + list(T.EXTRA)


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text, flush=True)
    if not ok:
        problems.append(text)
    return ok


def stop_if_problems():
    if problems:
        sys.exit("STOP: " + "; ".join(problems))


def model_files():
    return [T.MODELS / f"{who}_{o}.txt" for who in ("M", "old") for o in ("binary", "poisson")]


def old_model(rows):
    chosen = json.loads((C.RESULTS / "phase5_27_baselines" / "chosen_27.json").read_text())["settings"]["B3"]
    train, val = rows[rows["target_month"] <= C.TRAIN_END], rows[rows["target_month"].str[:4] == str(C.VAL_YEAR)]
    out = {}
    for o in ("binary", "poisson"):
        s = chosen[o]
        out[o], _ = b.fit_tree(train, val, o, dict(num_leaves=s["num_leaves"], min_data_in_leaf=s["min_data_in_leaf"]), rounds=s["rounds"])
    return out


def same_as_script_29(models, rows):
    saved = pd.read_csv(C.PROCESSED / "chicago" / "test_predictions_29.csv.gz", usecols=["cell", "target_month", "B3_score", "B3_count"], dtype={"cell": str, "target_month": str})
    d = saved.merge(rows, on=["cell", "target_month"], how="left", validate="one_to_one")
    p, c = T.predict(models, d, list(b.FEATURES))
    gap = max(np.abs(p - d["B3_score"]).max(), np.abs(c - d["B3_count"]).max())
    check(gap < 1e-3, f"the script 29 model is rebuilt: largest gap to its saved predictions {gap:.6f}")


def scores(rows, preds, months):
    y_any, y_count, month = rows["y_any"].to_numpy(float), rows["y_count"].to_numpy(float), rows["target_month"].to_numpy()
    check(len(set(month)) == months, f"{len(rows):,} rows, {months} months, {min(month)} to {max(month)}, {int(y_count.sum()):,} reports, share of cells with one {y_any.mean():.4f}")
    check(all(np.isfinite(x).all() for p in preds.values() for x in p), "every method has a score for every row")
    index = pd.factorize(month, sort=True)[0]
    draws = b.month_draws(months, C.BOOTSTRAP_N)
    point, boot, table, monthly = {}, {}, [], []
    for n, (x, rank) in preds.items():
        m = b.monthly_scores(month, y_count, y_any, x, rank).sort_values("month")
        ranked = b.Ranked(y_any, x)
        series = dict(ap_inside_month=m["ap"].to_numpy(), top_share=m["top_share"].to_numpy())
        point[n] = dict(pooled_ap=ranked.ap(), **{k: float(v.mean()) for k, v in series.items()})
        boot[n] = dict(pooled_ap=b.bootstrap_ap(ranked, index, draws), **{k: v[draws].mean(axis=1) for k, v in series.items()})
        r = dict(method=n, name=NAMES[n])
        for k in point[n]:
            r[k] = point[n][k]
            r[k + "_low"], r[k + "_high"] = b.interval(boot[n][k])
        for y in sorted({v[:4] for v in m["month"]}):
            part = m[m["month"].str[:4] == y]
            r[f"ap_inside_month_{y}"], r[f"top_share_{y}"] = part["ap"].mean(), part["top_share"].mean()
        table.append(r)
        monthly.append(m.assign(method=n))
    diffs = []
    for n, v in [("M", v) for v in ("R", "side", "old", "mean12")] + [("old", "R")]:
        for k in point[n]:
            lo, hi = b.interval(boot[n][k] - boot[v][k])
            diffs.append(dict(method=n, versus=v, score=k, difference=point[n][k] - point[v][k], low=lo, high=hi))
    return pd.DataFrame(table), pd.DataFrame(diffs), pd.concat(monthly, ignore_index=True)


def all_predictions(rows, new, old):
    rule = lambda h: (rows[f"rule_{h}"].to_numpy(float),) * 2
    return dict(M=T.predict(new, rows, FEATURES), R=rule(T.RIVAL_MONTHS), old=T.predict(old, rows, list(b.FEATURES)), side=rule(T.SIDE_MONTHS), mean12=(rows["mean12"].to_numpy(float),) * 2)


def verdict_of(diffs):
    d = diffs[(diffs["method"] == "M") & (diffs["versus"] == "R") & diffs["score"].isin(T.MAIN)]
    return T.verdict({r.score: (r.low, r.high) for r in d.itertuples()})


def show(table, diffs, title):
    print(f"\n\nSUMMARY (66)  {title}  [Measured]")
    for r in table.itertuples():
        print(f"  {r.name:<34} AP inside a month {r.ap_inside_month:.4f}   top 10% {r.top_share:.4f}   pooled AP {r.pooled_ap:.4f}")
    for r in diffs.itertuples():
        print(f"  {r.method:<3} minus {r.versus:<6} {r.score:<16} {r.difference:+.4f} ({r.low:+.4f} to {r.high:+.4f})")
    years = [c[-4:] for c in table.columns if c.startswith("top_share_2")]
    for y in years:
        print(f"  {y}: " + "; ".join(f"{r['method']} {r[f'ap_inside_month_{y}']:.4f} / {r[f'top_share_{y}']:.4f}" for r in table.to_dict("records")))
    print(f"VERDICT, M against R: {verdict_of(diffs)}")


def build(plan):
    rows = T.rule_columns(T.read_panel(list(b.FEATURES) + ["y_count", "y_any"], f"{plan['stop_on']}-12"))
    check(rows["target_month"].max() < plan["first"], f"rows read up to {rows['target_month'].max()}, nothing from {plan['first']} on")
    train, stop = T.split(rows, plan)
    print(f"training on {len(train):,} rows to {train['target_month'].max()}, rounds chosen on {plan['stop_on']} ...", flush=True)
    new = T.fit(train, stop, FEATURES)
    print(f"         rounds: {new['binary'].best_iteration} and {new['poisson'].best_iteration}")
    return rows, new


def rehearsal():
    plan = T.PLAN["rehearsal"]
    _, new = build(plan)
    rows = T.rule_columns(T.read_panel(list(b.FEATURES) + ["y_count", "y_any"], plan["last"]))
    check(rows["target_month"].max() == plan["last"], "no row after 2024 was read")
    old = old_model(rows)
    same_as_script_29(old, rows)
    scored = rows[rows["target_month"] >= plan["first"]].reset_index(drop=True)
    table, diffs, _ = scores(scored, all_predictions(scored, new, old), plan["months"])
    show(table, diffs, "REHEARSAL on 2024, not a result")


def lock():
    if LOCK.exists():
        T.check_lock(LOCK, T.make_lock(model_files(), FEATURES))
        print("the lock is there and nothing changed")
        return
    rows, new = build(T.PLAN["test"])
    old = old_model(rows)
    same_as_script_29(old, rows)
    stop_if_problems()
    T.MODELS.mkdir(parents=True, exist_ok=True)
    T.RESULTS.mkdir(parents=True, exist_ok=True)
    for who, models in (("M", new), ("old", old)):
        for o, m in models.items():
            (T.MODELS / f"{who}_{o}.txt").write_text(m.model_to_string(num_iteration=m.best_iteration), encoding="utf-8", newline="\n")
    LOCK.write_text(json.dumps(T.make_lock(model_files(), FEATURES), indent=2), encoding="utf-8")
    print(f"lock written: {LOCK.name}")


def test():
    import lightgbm as lgb
    try:
        T.check_lock(LOCK, T.make_lock(model_files(), FEATURES) if LOCK.exists() else {})
    except ValueError as e:
        sys.exit(f"STOP: {e}")
    if (T.RESULTS / "scores_66.csv").exists():
        sys.exit("STOP: already scored once")
    check(True, "panel, code, models and rule are the locked ones")
    plan = T.PLAN["test"]
    models = {who: {o: lgb.Booster(model_file=str(T.MODELS / f"{who}_{o}.txt")) for o in ("binary", "poisson")} for who in ("M", "old")}
    rows = T.rule_columns(T.read_panel(list(b.FEATURES) + ["y_count", "y_any"], plan["last"]))
    same_as_script_29(models["old"], rows)
    scored = rows[rows["target_month"] >= plan["first"]].reset_index(drop=True)
    preds = all_predictions(scored, models["M"], models["old"])
    table, diffs, monthly = scores(scored, preds, plan["months"])
    table.to_csv(T.RESULTS / "scores_66.csv", index=False, float_format="%.6g")
    diffs.to_csv(T.RESULTS / "differences_66.csv", index=False, float_format="%.6g")
    monthly.to_csv(T.RESULTS / "monthly_66.csv", index=False, float_format="%.6g")
    out = scored[["cell", "target_month", "y_count", "y_any"]].assign(**{f"{n}_{k}": v for n, p in preds.items() for k, v in zip(("score", "count"), p)})
    out.to_csv(T.MODELS / "predictions_66.csv.gz", index=False, float_format="%.6g", compression={"method": "gzip", "mtime": 0})
    (T.RESULTS / "summary_66.json").write_text(json.dumps(dict(script="66", verdict=verdict_of(diffs), rows=len(scored), reports=int(scored["y_count"].sum()), base_rate=float(scored["y_any"].mean()), problems=problems, label="Measured (Chicago 311 reports, 2025-01 to 2026-11, scored once)"), indent=2), encoding="utf-8")
    show(table, diffs, "Chicago, January 2025 to November 2026, scored once")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["rehearsal", "lock", "test"])
    t0 = time.time()
    dict(rehearsal=rehearsal, lock=lock, test=test)[ap.parse_args().step]()
    print(f"minutes {(time.time() - t0) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

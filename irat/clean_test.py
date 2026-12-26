import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import claim_limits as K
from . import config as C

PANEL = C.PROCESSED / "chicago" / "panel_res9_monthly.csv.gz"
RESULTS = C.RESULTS / "phase9_66_clean_test"
MODELS = C.PROCESSED / "chicago" / "clean_test_66"
CODE = ("irat/clean_test.py", "irat/claim_limits.py", "scripts/66_clean_test.py", "scripts/27_chicago_baselines.py", "scripts/26_chicago_panel.py")
PLAN = dict(test=dict(train_to=2023, stop_on=2024, first="2025-01", last="2026-11", months=23), rehearsal=dict(train_to=2022, stop_on=2023, first="2024-01", last="2024-12", months=12))
TREES = dict(binary=dict(num_leaves=63, min_data_in_leaf=100, most_rounds=600), poisson=dict(num_leaves=15, min_data_in_leaf=100, most_rounds=1500))
RATE, STOP, SEED = 0.05, 60, 1
RIVAL_MONTHS, SIDE_MONTHS = 12, 18
EXTRA = ("recent_12", "recent_18", "season_level", "rule_18")
MAIN = ("ap_inside_month", "top_share")
RULE = ("M = LightGBM with the four rule features; R = seasonal rule with a 12-month half-life; scores: AP inside each month and top-10% share, mean over months; 95% intervals from whole months resampled; "
        "WORSE if an upper end is below zero on either score; BEATS SIMPLE HISTORY if both lower ends are above zero; PARTLY if one is; LEVEL otherwise; pooled AP, single years and the other methods are shown without a verdict; no second candidate afterwards")


def verdict(ends):
    if set(ends) != set(MAIN):
        raise ValueError("the verdict needs exactly the two main scores")
    if not np.isfinite([v for e in ends.values() for v in e]).all():
        raise ValueError("an interval is missing")
    if any(high < 0 for _, high in ends.values()):
        return "WORSE"
    up = [k for k in MAIN if ends[k][0] > 0]
    if len(up) == 2:
        return "BEATS SIMPLE HISTORY"
    return f"PARTLY: {up[0]}" if up else "LEVEL"


def read_panel(columns, last, path=PANEL, chunk=200_000):
    kinds = {"cell": str, "target_month": str}
    parts = [c[c["target_month"] <= last] for c in pd.read_csv(path, usecols=["cell", "target_month", *columns], chunksize=chunk, dtype=kinds)]
    return pd.concat(parts, ignore_index=True)


def rule_columns(rows):
    wide = K.month_matrix(rows, "cell", "target_month", "y_count")
    r, c = wide.index.get_indexer(rows["cell"]), wide.columns.get_indexer(rows["target_month"])
    level = K.season_level(wide.to_numpy(float), list(wide.columns))[:-1]
    out = {f"recent_{h}": K.rule_scores(wide, h, False).to_numpy()[r, c] for h in (RIVAL_MONTHS, SIDE_MONTHS)}
    out["season_level"] = level[c]
    for h in (RIVAL_MONTHS, SIDE_MONTHS):
        out[f"rule_{h}"] = out[f"recent_{h}"] * out["season_level"]
    return rows.assign(**out)


def split(rows, plan):
    year = rows["target_month"].str[:4].astype(int)
    train, stop = rows[year <= plan["train_to"]], rows[year == plan["stop_on"]]
    if not len(train) or not len(stop) or train["target_month"].max() >= stop["target_month"].min() or stop["target_month"].max() >= plan["first"]:
        raise ValueError("the training and stopping months must come before the scored months")
    return train, stop


def fit(train, stop, features):
    import lightgbm as lgb
    out = {}
    for objective, label in (("binary", "y_any"), ("poisson", "y_count")):
        t = TREES[objective]
        params = dict(objective=objective, metric="average_precision" if objective == "binary" else "poisson", learning_rate=RATE, seed=SEED, deterministic=True, force_row_wise=True, verbosity=-1, num_leaves=t["num_leaves"], min_data_in_leaf=t["min_data_in_leaf"])
        d = lgb.Dataset(train[features], train[label])
        m = lgb.train(params, d, t["most_rounds"], valid_sets=[lgb.Dataset(stop[features], stop[label], reference=d)], callbacks=[lgb.early_stopping(STOP, verbose=False)])
        out[objective] = m
    return out


def predict(models, rows, features):
    return tuple(models[o].predict(rows[features], num_iteration=models[o].best_iteration or None) for o in ("binary", "poisson"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_sha256(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def make_lock(model_files, features):
    import lightgbm as lgb
    lock = dict(script="66", rule=RULE, plan=PLAN["test"], trees=TREES, rate=RATE, stop=STOP, seed=SEED, half_lives=[RIVAL_MONTHS, SIDE_MONTHS], features=list(features), top_k=C.TOP_K, resamples=C.BOOTSTRAP_N, lightgbm=lgb.__version__,
                panel_sha256=sha256(PANEL), models_sha256={p.name: code_sha256(p) for p in model_files}, code_sha256={f: code_sha256(C.ROOT / f) for f in CODE})
    return json.loads(json.dumps(lock))


def check_lock(path, now):
    if not Path(path).exists():
        raise ValueError("there is no lock yet")
    old = json.loads(Path(path).read_text(encoding="utf-8"))
    changed = sorted(k for k in set(old) | set(now) if old.get(k) != now.get(k))
    if changed:
        raise ValueError("changed since the lock: " + ", ".join(changed))

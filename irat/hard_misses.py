import hashlib
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import sim_eval as E
from . import sim_map as M
from . import sim_run as R
from . import sim_truth as S
from .chennai import lock_diff

WARD_TABLE = C.DASH_DIR / "tables" / "phase7_wards_35.csv"
TUNE_DIR = C.RESULTS / "phase4_21_map"
METHODS = ("map",) + E.BASELINES
RULE = ("map minus baseline, seed by seed, 95% t interval, on " + ", ".join(C.EVAL_METRICS) + " (lower is better): WIN at least one better and none worse, "
        "LOSE at least one worse and none better, MIXED both, TIE neither, UNDECIDED no interval")


def ward_table_counts(path):
    w = pd.read_csv(path, usecols=["ward_no", "fms_potholes"])
    if w["ward_no"].duplicated().any():
        raise ValueError("a ward is listed twice")
    return w.set_index("ward_no")["fms_potholes"].astype(int)


def same_counts(a, b):
    wards = sorted({int(x) for x in a.index} | {int(x) for x in b.index})
    left = pd.Series(a.to_numpy(int), index=[int(x) for x in a.index]).reindex(wards, fill_value=0)
    right = pd.Series(b.to_numpy(int), index=[int(x) for x in b.index]).reindex(wards, fill_value=0)
    return bool((left == right).all())


def load_inputs(raw=C.FIX_MY_STREET, table=WARD_TABLE):
    raw, table = Path(raw), Path(table)
    inp = R.Inputs.__new__(R.Inputs)
    inp.pieces = pd.read_csv(C.PROCESSED / "osm" / "road_pieces.csv.gz")
    inp._cov, inp._cent, inp._probs = {}, {}, {}
    counts = ward_table_counts(table) if table.exists() else None
    if raw.exists():
        fms = pd.read_csv(raw, dtype=str)
        inp.counts, inp.standing = S.fms_ward_counts(fms), len(S.fms_potholes(fms))
        same = None if counts is None else same_counts(inp.counts, counts) and inp.standing == int(counts.sum())
        return inp, "complaint file", same
    if counts is None:
        raise FileNotFoundError("neither the complaint file nor the ward table is here")
    inp.counts, inp.standing = counts, int(counts.sum())
    return inp, "ward table", None


def fingerprint(path):
    data = Path(path).read_bytes()
    if Path(path).suffix != ".gz":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def input_files():
    sim = C.PROCESSED / "sim"
    return [C.PROCESSED / "osm" / "road_pieces.csv.gz", sim / "piece_trips.csv.gz", sim / f"cover_cells_res{C.H3_RESOLUTION}.csv.gz",
            sim / f"jitter_res{C.H3_RESOLUTION}_sd{C.SIM_GPS_SD_M:g}.csv.gz", WARD_TABLE, TUNE_DIR / "summary_21.json", TUNE_DIR / "tuning_grid.csv"]


def write_or_check_lock(path, lock):
    path = Path(path)
    if path.exists():
        changed = lock_diff(json.loads(path.read_text()), lock)
        if changed:
            raise ValueError("the seeds were already used with other settings: " + ", ".join(changed))
        return False
    if any((path.parent / "runs").glob("*.csv")):
        raise ValueError("there are saved runs without a lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lock, indent=2))
    return True


def check_seeds(seeds, trial):
    seeds, spent = set(seeds), set(C.SIM_SEEDS_TEST)
    if seeds & spent:
        raise ValueError("seeds 101 to 120 are spent")
    if not trial and seeds & set(C.SIM_SEEDS_TUNE):
        raise ValueError("a tuning seed cannot be used for a result")
    if trial and not seeds <= set(C.SIM_SEEDS_TUNE):
        raise ValueError("a trial may only use tuning seeds")


def chosen():
    summary = json.loads((TUNE_DIR / "summary_21.json").read_text())
    return E.chosen_settings(summary["chosen"], pd.read_csv(TUNE_DIR / "tuning_grid.csv", dtype={"param": str}))


def method_grid(settings):
    return dict(map=[settings["map"][0]], b1=[settings["B1"][0]], b2=[tuple(settings["B2"][0])])


def visible_chance(d, hidden):
    if not 0 <= hidden < 1:
        raise ValueError("the hidden share must be at least 0 and below 1")
    p = d / (1.0 - hidden)
    if p > 1:
        raise ValueError("the hidden share is too large for this detection rate")
    return p


def draw_visible(seed, n, hidden):
    return np.random.default_rng([seed, C.MISS_STREAM]).random(n) >= hidden


class HiddenPotholes:
    def __init__(self, hidden):
        self.hidden, self.info = float(hidden), {}

    def __call__(self, seed, truth, cov, cfg):
        p = visible_chance(cfg["d"], self.hidden)
        d_each = np.where(draw_visible(seed, len(truth), self.hidden), p, 0.0)
        on = cov["f"][truth["piece_idx"].to_numpy()].max(axis=1) > 0
        self.info = dict(hidden_share_real=float((d_each[on] == 0).mean()) if on.any() else math.nan,
                         mean_detect_real=float(d_each[on].mean()) if on.any() else math.nan)
        return dict(d_each=d_each)


def rough_candidates(seed, route_cell, share):
    if not 0 <= share <= 1:
        raise ValueError("the rough share must be between 0 and 1")
    route = np.flatnonzero(route_cell)
    order = np.random.default_rng([seed, C.ROUGH_STREAM]).permutation(route)
    out = np.zeros(len(route_cell), bool)
    out[order[:int(round(share * len(route)))]] = True
    return out


def rough_state(version, candidate, count):
    if version == "stays_rough":
        return np.repeat(candidate[None, :], count.shape[0], axis=0)
    if version == "patched_smooth":
        return candidate[None, :] & (count > 0)
    raise ValueError("unknown version")


def false_rates(rough, good_rate, rough_rate):
    return np.where(rough, float(rough_rate), float(good_rate))


class RoughRoads:
    def __init__(self, share, version, rough_rate=C.ROUGH_FA_PER_KM):
        self.share, self.version, self.rough_rate, self.info = float(share), version, float(rough_rate), {}

    def __call__(self, seed, truth, cov, cfg, days=C.SIM_DAYS):
        route = cov["N"].sum(axis=0) > 0
        cell = cov["piece_cell"][truth["piece_idx"].to_numpy()]
        count = M.cell_counts(truth["appear_day"].to_numpy(), truth["repair_day"].to_numpy(), cell, days, len(route))
        rough = rough_state(self.version, rough_candidates(seed, route, self.share), count)
        cells = max(int(route.sum()), 1)
        self.info = dict(rough_share_real=float(rough[:, route].sum() / (cells * days)), rough_empty_share_real=float((rough & (count == 0))[:, route].sum() / (cells * days)))
        return dict(fa_by_day=false_rates(rough, cfg["fa"], self.rough_rate))


def make_options(kind, params):
    return {"hidden": HiddenPotholes, "rough": RoughRoads}[kind](*params)


def _start():
    global _INPUTS
    _INPUTS = load_inputs()[0]


def score_one(job):
    name, seed, cfg, grid, kind, params, path, stop_at = job
    if stop_at is not None and time.time() > stop_at:
        return name, seed, None
    t0 = time.time()
    options = make_options(kind, params)
    rows = pd.DataFrame(R.run_seed(seed, cfg, _INPUTS, grid, pass_options=options)).assign(**options.info)
    tmp = Path(path).with_suffix(".tmp")
    rows.to_csv(tmp, index=False)
    tmp.replace(path)
    return name, seed, time.time() - t0


def run_file(out_dir, name, seed):
    return Path(out_dir) / "runs" / f"{name}_{seed}.csv"


def run_all(out_dir, variants, seeds, grid, workers=2, minutes=None):
    (Path(out_dir) / "runs").mkdir(parents=True, exist_ok=True)
    stop_at = None if minutes is None else time.time() + 60 * minutes
    jobs = [(v["name"], s, R.default_cfg(**v["cfg"]), grid, v["kind"], tuple(v["params"]), str(run_file(out_dir, v["name"], s)), stop_at)
            for v in variants for s in seeds if not run_file(out_dir, v["name"], s).exists()]
    left = len(jobs)
    print(f"{len(variants) * len(seeds) - left} of {len(variants) * len(seeds)} runs already saved", flush=True)
    if jobs:
        with mp.get_context("spawn").Pool(min(workers, len(jobs)), initializer=_start) as pool:
            for name, seed, took in pool.imap_unordered(score_one, jobs, chunksize=1):
                if took is not None:
                    left -= 1
                    print(f"  {name} seed {seed}: {took:.0f} s, {left} left", flush=True)
    return left


def read_runs(out_dir, variants, seeds):
    out = {}
    for v in variants:
        t = pd.concat([pd.read_csv(run_file(out_dir, v["name"], s), dtype={"param": str}) for s in seeds], ignore_index=True)
        if len(t) != len(seeds) * len(METHODS) or set(t["seed"]) != set(seeds) or set(t["method"]) != set(METHODS) or t.duplicated(["seed", "method"]).any():
            raise ValueError(f"runs of {v['name']} are not complete")
        out[v["name"]] = t
    return out


def crossing(x, diff):
    x, diff = [float(v) for v in x], [float(v) for v in diff]
    if len(x) != len(diff) or not x or x != sorted(set(x)):
        raise ValueError("x must be rising with one difference each")
    if any(math.isnan(v) for v in diff):
        return "unknown", math.nan
    if diff[0] >= 0:
        return "never better", x[0]
    for i in range(1, len(x)):
        if diff[i] >= 0:
            return "at", x[i - 1] + (0 - diff[i - 1]) / (diff[i] - diff[i - 1]) * (x[i] - x[i - 1])
    return "does not cross", x[-1]


def crossing_table(compare, group, level):
    rows = []
    for key, g in compare.groupby([group, "baseline", "metric"], sort=False):
        g = g.sort_values(level)
        kind, at = crossing(g[level], g["diff"])
        rows.append({group: key[0], "baseline": key[1], "metric": key[2], "kind": kind, level: at, "label": "Simulated"})
    return pd.DataFrame(rows)


def first_not_win(compare, group, level):
    rows = []
    for key, g in compare.drop_duplicates([group, "baseline", level]).groupby([group, "baseline"], sort=False):
        lost = g[g["verdict"] != "WIN"].sort_values(level)
        rows.append({group: key[0], "baseline": key[1], level: None if lost.empty else float(lost.iloc[0][level]), "verdict": None if lost.empty else lost.iloc[0]["verdict"]})
    return rows


def show(x):
    if x is None or math.isnan(x):
        return "-"
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.3f}"


def same_as_tuning(table, seeds, tol=0.005):
    old = pd.read_csv(TUNE_DIR / "tuning_grid.csv", dtype={"param": str})
    old = old.merge(table[["seed", "method", "param"]].drop_duplicates(), on=["seed", "method", "param"]).sort_values(["seed", "method"]).reset_index(drop=True)
    new = table.sort_values(["seed", "method"]).reset_index(drop=True)
    if len(old) != len(seeds) * len(METHODS) or len(new) != len(old):
        return False
    is_map = (new["method"] == "map").to_numpy()
    for c in E.REPORTED:
        if not np.allclose(new[c].to_numpy(float)[is_map], old[c].to_numpy(float)[is_map], rtol=0, atol=1e-9, equal_nan=True):
            return False
    return all(np.allclose(new[c].to_numpy(float), old[c].to_numpy(float), rtol=tol, atol=0) for c in C.EVAL_METRICS + ("flagged_cell_days",))


class Study:
    def __init__(self, script, out_dir, variants, rule_extra, trial, workers, minutes):
        self.script, self.variants, self.trial, self.workers, self.minutes = script, variants, trial, workers, minutes
        self.out = Path(str(out_dir) + "_trial") if trial else Path(out_dir)
        self.seeds = list(C.SIM_SEEDS_TUNE[:3] if trial else C.SIM_SEEDS_NEW)
        self.problems, self.rule_extra = [], rule_extra

    def check(self, ok, text):
        print(("OK       " if ok else "PROBLEM  ") + text, flush=True)
        if not ok:
            self.problems.append(text)
        return ok

    def run(self):
        check_seeds(self.seeds, self.trial)
        gone = [str(p) for p in input_files() if not p.exists()]
        if gone:
            raise SystemExit("Missing files:\n  " + "\n  ".join(gone))
        inp, source, same = load_inputs()
        self.source = source
        self.check(inp.standing == 8523, f"{inp.standing:,} standing potholes, read from the {source}")
        if same is not None:
            self.check(same, "the complaint file and the ward table give the same counts per ward")
        del inp
        settings = chosen()
        grid = method_grid(settings)
        self.settings = {m: [v[0], v[1]] for m, v in settings.items()}
        lock = dict(script=self.script, seeds=self.seeds, base=R.default_cfg(), settings=self.settings, hdbscan=C.BASELINE_HDBSCAN, variants=self.variants,
                    exit_rule=RULE, exit_metrics=C.EVAL_METRICS, confidence=C.EVAL_CONF, also_reported=self.rule_extra,
                    inputs_sha256={p.relative_to(C.ROOT).as_posix(): fingerprint(p) for p in input_files()})
        if self.problems:
            raise SystemExit("STOP: nothing was scored")
        try:
            new = write_or_check_lock(self.out / f"lock_{self.script}.json", lock)
        except ValueError as e:
            raise SystemExit(f"REFUSED: {e}")
        print("lock written before the first run" if new else "the lock is the same as before", flush=True)
        left = run_all(self.out, self.variants, self.seeds, grid, self.workers, self.minutes)
        if left:
            print(f"NOT FINISHED: {left} runs left. Run the same command again")
            return None
        tables = read_runs(self.out, self.variants, self.seeds)
        self.check(True, f"{len(tables)} variants with {len(METHODS)} methods on {len(self.seeds)} seeds")
        return tables

    def finish(self, compare):
        finite = compare[["diff", "low", "high"]].notna().all().all()
        self.check(bool(finite), "every difference has an interval")

    def end(self, t0):
        print(f"minutes {(time.time() - t0) / 60:.1f}")
        print("PROBLEMS: " + ("none" if not self.problems else "; ".join(self.problems)))
        print("ALL CHECKS PASSED" if not self.problems else "RESULT: look at the PROBLEM lines")
        return 0 if not self.problems else 1


def collect(tables, keys):
    methods, compare = [], []
    for name, t in tables.items():
        labels = dict(keys[name], variant=name, label="Simulated")
        methods.append(E.method_table(t).assign(**labels))
        compare.append(E.compare_table(t).assign(**labels))
    return pd.concat(methods, ignore_index=True), pd.concat(compare, ignore_index=True)


def cell(methods, variant, method, metric):
    r = methods[(methods["variant"] == variant) & (methods["method"] == method) & (methods["metric"] == metric)].iloc[0]
    return f"{show(r['mean'])} [{show(r['low'])}, {show(r['high'])}]"

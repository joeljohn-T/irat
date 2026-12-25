import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import fair_baselines as F
from . import hard_misses as H
from . import real_rates as Q
from . import sim_eval as E
from . import sim_run as R
from . import sim_truth as S
from . import spots as K
from . import spots_fast as X

NAMES = dict(M0="cell map", M1="spot map", M2="spot map, checked", M3="spot map, only confirmed spots", S1="share rule per spot", S2="share rule, only confirmed spots", S2b="share rule, checked")
PAIRS = tuple((k, e) for k in K.TEST_CHECKS for e in K.CHECK_ERRORS)
VARIANTS = (("M0", 0, 0.0), ("M1", 0, 0.0), ("S1", 0, 0.0)) + tuple((m, k, e) for k, e in PAIRS for m in ("M2", "M3", "S2", "S2b"))
WORLDS = tuple(dict(name=f"fixed{100 * s:.0f}", share=s, gps=C.SIM_GPS_SD_M, tuned=f"fixed{100 * s:.0f}") for s in K.FIXED_SHARES)
MAIN = f"fixed{100 * K.MAIN_FIXED:.0f}"
ROUGH = dict(name=f"{MAIN}_gps{K.GPS_ROUGH:.0f}", share=K.MAIN_FIXED, gps=K.GPS_ROUGH, tuned=MAIN)
SPENT = tuple(Q.SPENT) + tuple(C.RATE_SEEDS)
LIGHT = ("false_share", "found_share", "detect_route_never")
SHOWN = ("false_share", "found_share", "skill", "flagged_share", "detect_route_never", "detect_route_median", "repair_never", "repair_median_cens", "changes_per_cell_year", "fa_cell_days", "unflagged_share",
         "false_late", "found_late", "spot_right", "spot_found", "checks_per_day", "muted_real", "confirmed_wrong")
CODE = ("irat/spots.py", "irat/spots_fast.py", "irat/spot_test.py", "irat/real_rates.py", "irat/fair_baselines.py", "irat/hard_misses.py", "irat/sim_map.py", "irat/sim_passes.py", "irat/sim_run.py", "irat/sim_truth.py", "irat/sim_eval.py", "irat/config.py")
TUNING_RULE = (f"per fixed share, method, checks and error, on the means over the tuning seeds: among the settings with false_share at most {C.RATE_BUDGET_MAIN:g}, the highest found_share, then the lowest detect_route_never, then grid order. "
               "No such setting: the method cannot reach the budget and is not scored")
HEADLINE_RULE = f"M3 with {K.MAIN_CHECKS} checks a day and {K.MAIN_ERROR:.0%} wrong checks at {K.MAIN_FIXED:.0%} fixed share is useful by the rule of script 61: " + Q.USEFUL_RULE
COMPARE_RULE = "M3 against each other method with the same checks and error, by the margins and verdicts of scripts 60 and 61. WIN against S2 is needed to say that the map helps beyond the checks; otherwise the paper says the checks help, not the map"
CHOSEN_RULE = "M3, 200 and 400 checks were chosen after seeing tuning seed 1"


def label(variant):
    m, k, e = variant
    return f"{m}|{k}|{e:g}"


def map_grid():
    out = []
    for clip in K.CLIPS:
        for theta in K.LOW_GRID + K.GRID:
            odds = theta / (1.0 - theta)
            if 1.0 / clip < odds <= clip:
                out.append((clip, theta))
    return out


def share_grid():
    return [(d, n, s) for d in K.SHARE_DAYS for n in K.SHARE_LEAST for s in K.SHARE_GRID]


def grid_of(method):
    return list(C.RATE_MAP_GRID) if method == "M0" else map_grid() if method in ("M1", "M2", "M3") else share_grid()


def check_seeds(seeds, stage):
    seeds = set(seeds)
    if stage not in ("tune", "test") or not seeds:
        raise ValueError("unknown stage or no seeds")
    if seeds & set(SPENT):
        raise ValueError("these seeds are spent")
    if not seeds <= set(K.TEST_SEEDS if stage == "test" else C.SIM_SEEDS_TUNE):
        raise ValueError("these seeds do not belong to this stage")


def truth_of(seed, cfg, inp, cov):
    mean = S.mean_from_median(cfg["repair_median"])
    rates = S.arrival_rates(inp.standing, mean, cfg["arrival_scale"], S.day_months(C.SIM_START_DATE, C.SIM_DAYS), C.SIM_MONSOON_MONTHS, cfg["monsoon_mult"])
    truth = S.make_truth(seed, inp.probs(cfg["mode"]), inp.standing, mean, rates, cfg["arrival_scale"])
    return truth, H.HiddenPotholes(C.RATE_HIDDEN)(seed, truth, cov, cfg)["d_each"]


def load():
    inp = H.load_inputs()[0]
    t = pd.read_csv(C.PROCESSED / "sim" / "piece_trips.csv.gz")
    if not (t["piece_id"].to_numpy() == inp.pieces["piece_id"].to_numpy()).all():
        raise ValueError("the road pieces and the trips are in a different order")
    return inp, t[["T_wd", "T_sat", "T_sun"]].to_numpy(float)


class World:
    def __init__(self, seed, world, inp, trips):
        self.seed, self.name = seed, world["name"]
        cfg = dict(R.default_cfg(mode="P2", d=C.RATE_PAIRS["main"][0], fa=C.RATE_PAIRS["main"][1]), gps_sd=world["gps"])
        self.year = Q.RealYear(seed, cfg, inp, world["share"])
        truth, d_each = truth_of(seed, cfg, inp, self.year.cov)
        if not (np.array_equal(truth["appear_day"], self.year.appear) and np.array_equal(truth["repair_day"], self.year.repair)):
            raise ValueError("the potholes differ from script 61")
        self.roads = K.Roads(inp, self.year.cov, trips)
        self.spot = K.SpotYear(seed, world["share"], cfg, inp, self.roads, self.year, truth, d_each)
        if self.spot.lost >= 0.05:
            raise ValueError("too many bus km have no road piece")
        self.stock = inp.standing / self.roads.km_all
        self.light = X.Light(self.year)
        quiet = ~self.spot.hole
        work = (np.where(quiet, self.spot.n_pass, 0).sum(axis=0) * self.spot.rate).sum()
        self.info = dict(false_per_km=float(self.spot.n_seen[quiet].sum() / work * cfg["fa"]), look_alikes=self.spot.fixed_total, year_sha=self.year.digest)

    def candidates(self, method, source, lowest):
        score = X.map_score(self.spot, source, self.stock) if method[0] == "M" else X.share_score(self.spot, *source)
        return X.Candidates(score, lowest, self.spot.hole, self.roads.cell, self.roads.ncell)

    def results(self, wanted):
        groups = {}
        for method, k, e, param in wanted:
            kind = method[0]
            source, cut = (param[0], param[1]) if kind == "M" else (tuple(param[:2]), param[2])
            groups.setdefault((kind, source), {}).setdefault((cut, k, e), []).append((method, param))
        for (kind, source), runs in groups.items():
            level = X.map_level if kind == "M" else X.share_level
            c = self.candidates(kind, source, min(level(cut) for cut, _, _ in runs))
            for (cut, k, e), members in runs.items():
                shown, proven, log, both = X.scan(c, level(cut), k, e, self.seed)
                for method, param in members:
                    sure = method in ("M3", "S2")
                    yield (method, k, e, param), proven if sure else shown, dict(both[int(sure)], **log)


def late(flags, year, last=90):
    rc = year.route_cell
    f, empty, full = flags[-last:, rc], year.count[-last:, rc] == 0, year.count_cov[-last:, rc] > 0
    return dict(false_late=F.ratio(int((f & empty).sum()), int(empty.sum())), found_late=F.ratio(int((f & full).sum()), int(full.sum())))


def tune_rows(seed, world, inp, trips):
    check_seeds([seed], "tune")
    w, rows = World(seed, world, inp, trips), []
    for i, theta in enumerate(grid_of("M0")):
        r = w.year.line("map_fixed", theta)
        rows.append(dict({k: r[k] for k in LIGHT}, method="M0", checks=0, error=0.0, param=str(theta), order=i))
    order = {(m, str(p)): i for m in NAMES for i, p in enumerate(grid_of(m))}
    wanted = [(m, k, e, p) for m, k, e in VARIANTS if m != "M0" for p in grid_of(m)]
    for (m, k, e, p), flags, extra in w.results(wanted):
        rows.append(dict(w.light.score(flags), method=m, checks=k, error=e, param=str(p), order=order[m, str(p)], spot_found=extra["spot_found"], spot_right=extra["spot_right"], checks_done=extra["checks_done"]))
    return pd.DataFrame(rows).assign(world=world["name"], seed=seed, **w.info)


def curve_table(table):
    keys = ["world", "method", "checks", "error", "param", "order"]
    mean = table.groupby(keys, as_index=False).agg(seeds=("seed", "nunique"), **{k: (k, "mean") for k in LIGHT + ("spot_found", "spot_right", "checks_done")})
    if mean["seeds"].nunique() != 1:
        raise ValueError("some settings were not run on every tuning seed")
    return mean.sort_values(["world", "method", "checks", "error", "order"], ignore_index=True).assign(label="Simulated, tuning seeds")


def pick(rows, budget=C.RATE_BUDGET_MAIN):
    if rows.empty:
        raise ValueError("no tuning rows")
    ok = rows[rows["false_share"] <= budget + F.TIE]
    if ok.empty:
        low = rows.sort_values(["false_share", "order"]).iloc[0]
        return dict(param=None, lowest_false_share=float(low["false_share"]), lowest_param=low["param"])
    best = ok.sort_values(["found_share", "detect_route_never", "order"], ascending=[False, True, True], kind="stable").iloc[0]
    return dict(param=best["param"], false_share=float(best["false_share"]), found_share=float(best["found_share"]))


def pick_all(curves):
    out = {}
    for w in WORLDS:
        part = curves[curves["world"] == w["name"]]
        out[w["name"]] = {label(v): pick(part[(part["method"] == v[0]) & (part["checks"] == v[1]) & np.isclose(part["error"], v[2])]) for v in VARIANTS}
    return out


def test_worlds():
    return list(WORLDS) + [ROUGH]


def cases_of(world):
    out = [(world["name"], world["tuned"])]
    if world["tuned"] != MAIN:
        out.append((f"{world['name']}_set_at_{MAIN}", MAIN))
    return out


def test_rows(seed, world, settings, inp, trips):
    check_seeds([seed], "test")
    w, rows, done, wanted = World(seed, world, inp, trips), [], {}, []
    use = [(case, v, settings[source][label(v)]["param"]) for case, source in cases_of(world) for v in VARIANTS]
    use = [(case, v, F.parse(p)) for case, v, p in use if p is not None]
    for _, v, p in use:
        if v[0] == "M0" and (v, p) not in done:
            flags = F.M.map_flags(w.year.posterior_of("map_fixed", {}), p, w.year.route_cell)
            done[v, p] = dict(w.year.score_flags(flags), **late(flags, w.year))
        elif v[0] != "M0" and (*v, p) not in wanted:
            wanted.append((*v, p))
    for (m, k, e, p), flags, extra in w.results(wanted):
        done[(m, k, e), p] = dict(w.year.score_flags(flags), **late(flags, w.year), **extra, checks_per_day=extra["checks_done"] / C.SIM_DAYS)
    for case, v, p in use:
        rows.append(dict(done[v, p], case=case, method=v[0], checks=v[1], error=v[2], param=str(p)))
    return pd.DataFrame(rows).assign(world=world["name"], seed=seed, **w.info)


def run_file(out, stage, world, seed):
    return Path(out) / "runs" / stage / f"{world}_{seed}.csv"


def _start():
    global _DATA
    _DATA = load()


def _job(job):
    stage, seed, world, settings, path, stop_at = job
    if stop_at is not None and time.time() > stop_at:
        return world["name"], seed, None
    t0 = time.time()
    rows = tune_rows(seed, world, *_DATA) if stage == "tune" else test_rows(seed, world, settings, *_DATA)
    F.save_table(rows, path)
    return world["name"], seed, time.time() - t0


def run(stage, seeds, worlds, out, settings=None, workers=2, stop_at=None):
    check_seeds(seeds, stage)
    (Path(out) / "runs" / stage).mkdir(parents=True, exist_ok=True)
    jobs = [(stage, s, w, settings, str(run_file(out, stage, w["name"], s)), stop_at) for s in seeds for w in worlds]
    left = [j for j in jobs if not Path(j[4]).exists()]
    n, total = len(left), len(jobs)
    print(f"{total - n} of {total} runs already saved", flush=True)
    if left:
        with mp.get_context("spawn").Pool(max(1, min(workers, n)), initializer=_start) as pool:
            for name, seed, took in pool.imap_unordered(_job, left, chunksize=1):
                if took is not None:
                    n -= 1
                    print(f"  {name} seed {seed}: {took:.0f} s, {n} of {total} left", flush=True)
    return n


def read_runs(out, stage, seeds, worlds):
    return pd.concat([F.read_table(run_file(out, stage, w["name"], s)) for w in worlds for s in seeds], ignore_index=True)


def make_lock(curves_path):
    files = H.input_files()[:4] + [C.PROCESSED / "sim" / f"jitter_res{C.H3_RESOLUTION}_sd{K.GPS_ROUGH:g}.csv.gz", H.WARD_TABLE]
    lock = dict(script="63", tuning_seeds=C.SIM_SEEDS_TUNE, test_seeds=K.TEST_SEEDS, settings=pick_all(F.read_table(curves_path)), worlds=test_worlds(), headline=label(("M3", K.MAIN_CHECKS, K.MAIN_ERROR)), rate_pair=C.RATE_PAIRS["main"], hidden=C.RATE_HIDDEN,
                fixed_p=C.RATE_FIXED_P, budget=C.RATE_BUDGET_MAIN, bar=C.RATE_USEFUL_FOUND, reopen_days=K.REOPEN_DAYS, recheck_days=K.RECHECK_DAYS, tuning_rule=TUNING_RULE, headline_rule=HEADLINE_RULE, compare_rule=COMPARE_RULE, chosen_rule=CHOSEN_RULE,
                margins=C.FAIR_MARGINS, grid={m: [str(p) for p in grid_of(m)] for m in NAMES}, tuning_sha256=H.fingerprint(curves_path), inputs_sha256=F.hashes(files), code_sha256=F.hashes([C.ROOT / p for p in CODE]))
    return json.loads(json.dumps(lock))


def write_or_check_lock(path, lock, out):
    path = Path(path)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        changed = sorted(k for k in set(old) | set(lock) if old.get(k) != lock.get(k))
        if changed:
            raise ValueError("the lock was made with other settings: " + ", ".join(changed))
        return False
    if any((Path(out) / "runs" / "test").glob("*.csv")):
        raise ValueError("there are test runs without a lock")
    path.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return True


def method_table(table, settings):
    rows = []
    for w in test_worlds():
        for case, source in cases_of(w):
            for v in VARIANTS:
                s = settings[source][label(v)]
                base = dict(case=case, fixed_share=w["share"], gps_error_m=w["gps"], tuned_at=source, method=v[0], name=NAMES[v[0]], checks=v[1], error=v[2], param=s["param"])
                if s["param"] is None:
                    rows.append(dict(base, seeds=0, useful=False, status="cannot reach the budget", lowest_false_share_tuning=s["lowest_false_share"]))
                    continue
                g = table[(table["case"] == case) & (table["method"] == v[0]) & (table["checks"] == v[1]) & np.isclose(table["error"], v[2])]
                row = dict(base, seeds=len(g), status="scored")
                for k in SHOWN:
                    row[k], row[k + "_low"], row[k + "_high"] = E.mean_ci(g[k].to_numpy(float)) if k in g else (math.nan,) * 3
                row["useful"] = Q.useful(row["false_share"], row["found_share"], row["skill_low"])
                rows.append(row)
    return pd.DataFrame(rows).assign(label="Simulated")


def compare_table(table, settings):
    rows = []
    for w in test_worlds():
        for case, source in cases_of(w):
            for k, e in PAIRS:
                own = ("M3", k, e)
                for other in (("M0", 0, 0.0), ("M1", 0, 0.0), ("S1", 0, 0.0), ("M2", k, e), ("S2", k, e), ("S2b", k, e)):
                    head = dict(case=case, checks=k, error=e, other=other[0])
                    reach = [settings[source][label(v)]["param"] is not None for v in (own, other)]
                    if not all(reach):
                        rows.append(dict(head, verdict="NEITHER REACHES" if not any(reach) else "M3 CANNOT REACH" if reach[1] else "OTHER CANNOT REACH"))
                        continue
                    t = pd.concat([table[(table["case"] == case) & (table["method"] == v[0]) & (table["checks"] == v[1]) & np.isclose(table["error"], v[2])] for v in (own, other)])
                    part = []
                    for metric in F.SCORES:
                        d, low, high = E.paired(t, "M3", other[0], metric)
                        z = float(t.loc[t["method"] == other[0], metric].mean())
                        margin = F.margin_of(metric, z)
                        part.append(dict(head, metric=metric, m3_mean=float(t.loc[t["method"] == "M3", metric].mean()), other_mean=z, diff=d, low=low, high=high, margin=margin, call=F.call(d, low, high, margin)))
                    result = F.verdict(p["call"] for p in part)
                    rows += [dict(p, verdict=result) for p in part]
    return pd.DataFrame(rows).assign(label="Simulated")

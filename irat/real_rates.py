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
from . import sim_eval as E
from . import sim_run as R

MAPS = ("map_fixed", "map_now")
SHARES = ("share", "share_fine")
OLD = ("B1", "B2")
METHODS = MAPS + SHARES + OLD
SCORES = F.SCORES
EXTRA = ("false_share", "found_share", "flagged_share", "skill", "changes_per_cell_year", "strict_fa_cell_days", "detect_route_median", "repair_median")
SPENT = F.SPENT + tuple(C.FAIR_SEEDS)
REACHED, OVER = "within budget", "cannot reach this budget"
CODE = ("irat/real_rates.py", "scripts/61_real_rates.py") + tuple(p for p in F.CODE if p != "scripts/60_fair_baselines.py")
TUNING_RULE = ("per rate pair, fixed-spot share, budget and method, on the means over the tuning seeds: among the settings whose false_share is at most the budget, the highest found_share, "
               "then the lowest detect_route_never, then grid order. No such setting: " + OVER + ", nothing is scored. false_share = flagged share of route cell-days with no pothole, found_share = flagged share of cell-days with a pothole a bus can see")
USEFUL_RULE = (f"a method is useful in a case if, on the test seeds and with the setting tuned for the {C.RATE_BUDGET_MAIN:.0%} budget, mean false_share is at most {C.RATE_BUDGET_MAIN * (1 + C.RATE_USEFUL_TOL):.0%} "
               f"(the budget plus the {C.RATE_USEFUL_TOL:.0%} tolerance of script 60), mean found_share is at least {C.RATE_USEFUL_FOUND:.0%}, and the 95% interval of found_share minus false_share lies above 0 (flagging the same number of cell-days at random gives 0)")
VERDICT_RULE = F.VERDICT_RULE.split(" The main verdict")[0] + ". If only one of the two can reach the budget: BASELINE CANNOT REACH or MAP CANNOT REACH. If neither can: NEITHER REACHES"
CLAIM_RULE = "'the map beats the share rule' may be said for a case and budget only if the corrected map has the verdict WIN against both share and share_fine"


def pass_factors(q, d):
    if not 0 < d < 1:
        raise ValueError("the hit rate must be between 0 and 1")
    q = np.clip(np.asarray(q, float), C.MAP_Q_FLOOR, 1.0 - 1e-6)
    return (1.0 - (1.0 - d) * (1.0 - q)) / q, np.full(q.shape, 1.0 - d)


def map_posterior_fixed(n_pass, n_seen, q, d, prior, clip):
    seen, silent = (np.log(x) for x in pass_factors(q, d))
    limit = math.log(clip)
    odds = np.full(len(seen), math.log(prior / (1.0 - prior)))
    out = np.empty(n_pass.shape, np.float32)
    for t in range(len(n_pass)):
        odds = np.clip(odds + n_seen[t] * seen + (n_pass[t] - n_seen[t]) * silent, -limit, limit)
        out[t] = 1.0 / (1.0 + np.exp(-odds))
    return out


def alarm_rates(seed, length_km, fa, share, p):
    if not 0 <= share <= 1 or not 0 < p < 1:
        raise ValueError("the fixed-spot share must be from 0 to 1 and the chance between 0 and 1")
    length = np.asarray(length_km, float)
    spots = np.random.default_rng([seed, C.RATE_FIXED_STREAM]).poisson(share * fa / p * length)
    fixed = np.divide(-spots * math.log(1.0 - p), length, out=np.zeros(len(length)), where=length > 0)
    return (1.0 - share) * fa + fixed, spots


class RealRoads:
    def __init__(self, share):
        self.share, self.info = float(share), {}

    def __call__(self, seed, truth, cov, cfg):
        hidden = H.HiddenPotholes(C.RATE_HIDDEN)
        d_each = hidden(seed, truth, cov, cfg)["d_each"]
        km = cov["Lbar_m"] / 1000.0
        rate, spots = alarm_rates(seed, km, cfg["fa"], self.share, C.RATE_FIXED_P)
        trips = cov["N"].sum(axis=0) * km
        per_pass = (1.0 - self.share) * cfg["fa"] * km + spots * C.RATE_FIXED_P
        self.info = dict(hidden.info, alarms_per_km_real=float((cov["N"].sum(axis=0) * per_pass).sum() / trips.sum()), cells_with_spot=float((spots[trips > 0] > 0).mean()))
        return dict(d_each=d_each, fa_by_day=np.repeat(rate[None, :], C.SIM_DAYS, axis=0))


class RealYear(F.Year):
    def __init__(self, seed, cfg, inp, share):
        super().__init__(seed, cfg, inp, RealRoads(share))
        rc = self.route_cell
        self.cell_days = C.SIM_DAYS * int(rc.sum())
        self.empty = int((self.count[:, rc] == 0).sum())
        self.info.update(empty_cell_days=self.empty, cell_days=self.cell_days, full_share=1.0 - self.empty / self.cell_days)
        self._maps = {}

    def posterior_of(self, method, belief):
        key = method, json.dumps(belief, sort_keys=True)
        if key not in self._maps:
            d, fa = belief.get("map_d", self.cfg["d"]), belief.get("map_fa", self.cfg["fa"])
            q = 1.0 - np.exp(-fa * self.cov["Lbar_m"] / 1000.0)
            if method == "map_fixed":
                self._maps[key] = map_posterior_fixed(self.n_pass, self.n_seen, q, d, C.MAP_PRIOR, C.MAP_ODDS_CLIP)
            else:
                self._maps[key] = F.M.map_posterior(self.n_pass, self.n_seen, q, d, C.MAP_PRIOR, C.MAP_Q_FLOOR, C.MAP_ODDS_CLIP)
        return self._maps[key]

    def score_flags(self, flags):
        r = F.M.score_flags(flags, self.count, self.appear, self.repair, self.cell_idx, self.on_route, self.route_cell, self.count_cov)
        row = dict(R._flat(self.seed, "", "", r), **F.extra_scores(flags, self.count_cov, self.route_cell))
        row["false_share"] = F.ratio(row["fa_cell_days"], self.empty)
        row["found_share"] = 1.0 - row["unflagged_share"]
        row["flagged_share"] = F.ratio(row["flagged_cell_days"], self.cell_days)
        row["skill"] = row["found_share"] - row["false_share"]
        return row

    def line(self, method, param, belief=None, cache=None):
        if method in MAPS:
            flags = F.M.map_flags(self.posterior_of(method, belief or {}), param, self.route_cell)
        else:
            flags = self.flags("share" if method in SHARES else method, param, cache)
        return dict(self.score_flags(flags), method=method, param=str(param))


def share_grid():
    return [(d, s, m) for d in C.FAIR_DAYS for s in C.FAIR_SHARES + C.RATE_EXTRA_SHARES for m in C.FAIR_LEAST]


def fine_grid():
    out = [(d, s, m) for d in C.FAIR_FINE_DAYS for s in C.FAIR_FINE_SHARES + C.RATE_EXTRA_SHARES for m in C.FAIR_FINE_LEAST]
    if not set(share_grid()) <= set(out):
        raise ValueError("the finer grid must hold the approved one")
    return out


def grids():
    return dict(map_fixed=list(C.RATE_MAP_GRID), map_now=list(C.RATE_MAP_GRID), share=share_grid(), share_fine=fine_grid(), B1=list(C.RATE_THRESHOLDS), B2=[(t, n) for t in C.RATE_THRESHOLDS for n in C.FAIR_CLEAR])


def world_name(pair, share, mode="P2"):
    return f"{pair}_fixed{100 * share:.0f}" + ("" if mode == "P2" else f"_{mode}")


def tuning_worlds():
    return [dict(name=world_name(p, s), pair=p, share=s, mode="P2") for p in C.RATE_PAIRS for s in C.RATE_FIXED_SHARES]


def world_methods(world):
    return METHODS if world["share"] == C.RATE_FIXED_MAIN else MAPS + SHARES


def config_of(world):
    d, fa = C.RATE_PAIRS[world["pair"]]
    return R.default_cfg(mode=world["mode"], d=d, fa=fa)


def cases():
    out = [dict(name=w["name"], world=w, tuned=w["name"], belief={}, methods=list(world_methods(w))) for w in tuning_worlds()]
    for share in (0.0, C.RATE_FIXED_MAIN):
        p1 = dict(name=world_name("main", share, "P1"), pair="main", share=share, mode="P1")
        out.append(dict(name=p1["name"], world=p1, tuned=world_name("main", share), belief={}, methods=list(world_methods(p1))))
    plain = next(w for w in tuning_worlds() if w["name"] == world_name("main", 0.0))
    out += [dict(name=f"{plain['name']}_believes_{k}", world=plain, tuned=plain["name"], belief=dict(b), methods=list(MAPS)) for k, b in C.RATE_BELIEFS.items()]
    for w in tuning_worlds():
        if w["pair"] == "main" and w["share"] > 0:
            out.append(dict(name=w["name"] + "_tuned_at_0", world=w, tuned=world_name("main", 0.0), belief={}, methods=list(MAPS + SHARES)))
    return out


def check_seeds(seeds, stage):
    seeds = set(seeds)
    if stage not in ("tune", "trial", "test") or not seeds:
        raise ValueError("unknown stage or no seeds")
    if seeds & set(SPENT):
        raise ValueError("seeds 101 to 120 and 201 to 240 are spent")
    if not seeds <= set(C.RATE_SEEDS if stage == "test" else C.SIM_SEEDS_TUNE):
        raise ValueError("these seeds do not belong to this stage")


def tune_rows(seed, world, group, inp):
    check_seeds([seed], "tune")
    year, cache, grid = RealYear(seed, config_of(world), inp, world["share"]), {}, grids()
    names = OLD if group == "old" else MAPS + ("share_fine",)
    return pd.DataFrame([year.line(m, p, cache=cache) for m in names for p in grid[m]]).assign(world=world["name"], **year.info)


def tuning_jobs():
    return [(w, g) for w in tuning_worlds() for g in (("fast", "old") if w["share"] == C.RATE_FIXED_MAIN else ("fast",))]


def curve_table(table):
    mean = table.drop(columns="seed").groupby(["world", "method", "param"], as_index=False).mean(numeric_only=True)
    approved = {str(p) for p in share_grid()}
    own = mean[(mean["method"] == "share_fine") & mean["param"].isin(approved)].assign(method="share")
    mean = pd.concat([mean, own], ignore_index=True)
    order = {(m, str(p)): i for m, ps in grids().items() for i, p in enumerate(ps)}
    mean.insert(3, "grid_order", [order[k] for k in zip(mean["method"], mean["param"])])
    return mean.sort_values(["world", "method", "grid_order"], ignore_index=True).assign(seeds=table["seed"].nunique(), label="Simulated")


def pick(curves, budget):
    if curves.empty:
        raise ValueError("no tuning rows")
    ok = curves[curves["false_share"] <= budget + F.TIE]
    if ok.empty:
        low = curves.sort_values(["false_share", "grid_order"]).iloc[0]
        return dict(param=None, status=OVER, lowest_false_share=float(low["false_share"]), lowest_param=low["param"])
    best = ok.sort_values(["found_share", "detect_route_never", "grid_order"], ascending=[False, True, True], kind="stable").iloc[0]
    return dict(param=best["param"], status=REACHED, false_share=float(best["false_share"]), found_share=float(best["found_share"]))


def pick_all(curves):
    out = {}
    for w in tuning_worlds():
        for b in C.RATE_BUDGETS:
            for m in world_methods(w):
                out.setdefault(w["name"], {}).setdefault(f"{b:g}", {})[m] = pick(curves[(curves["world"] == w["name"]) & (curves["method"] == m)], b)
    return out


def score_world(seed, world, settings, inp, stage):
    check_seeds([seed], stage)
    year, cache, done, rows = RealYear(seed, config_of(world), inp, world["share"]), {}, {}, []
    for case in (c for c in cases() if c["world"]["name"] == world["name"]):
        for budget, picks in settings[case["tuned"]].items():
            for m in case["methods"]:
                if picks[m]["param"] is None:
                    continue
                key = m, picks[m]["param"], json.dumps(case["belief"], sort_keys=True)
                if key not in done:
                    done[key] = year.line(m, F.parse(picks[m]["param"]), case["belief"], cache)
                rows.append(dict(done[key], case=case["name"], budget=float(budget)))
    everything = year.score_flags(np.repeat(year.route_cell[None, :], C.SIM_DAYS, axis=0))
    rows.append(dict(everything, method="flag_all", param="-", case=world["name"], budget=math.nan))
    return pd.DataFrame(rows).assign(world=world["name"], year_sha=year.digest, **year.info)


def test_worlds():
    out = {}
    for c in cases():
        out.setdefault(c["world"]["name"], c["world"])
    return list(out.values())


def tune_file(out, world, group, seed):
    return Path(out) / "runs" / "tune" / f"{world}_{group}_{seed}.csv"


def test_file(out, world, seed):
    return Path(out) / "runs" / "test" / f"{world}_{seed}.csv"


def _start():
    global _INPUTS
    _INPUTS = H.load_inputs()[0]


def _job(job):
    kind, world, extra, seed, path, stage, stop_at = job
    if stop_at is not None and time.time() > stop_at:
        return world["name"], seed, None
    t0 = time.time()
    rows = tune_rows(seed, world, extra, _INPUTS) if kind == "tune" else score_world(seed, world, extra, _INPUTS, stage)
    F.save_table(rows, path)
    return world["name"], seed, time.time() - t0


def run(jobs, workers):
    left = [j for j in jobs if not Path(j[4]).exists()]
    n = len(left)
    print(f"{len(jobs) - n} of {len(jobs)} runs already saved", flush=True)
    if left:
        with mp.get_context("spawn").Pool(max(1, min(workers, n)), initializer=_start) as pool:
            for name, seed, took in pool.imap_unordered(_job, left, chunksize=1):
                if took is not None:
                    n -= 1
                    print(f"  {name} seed {seed}: {took:.0f} s, {n} left", flush=True)
    return n


def run_tuning(out, workers=2, stop_at=None):
    seeds = list(C.SIM_SEEDS_TUNE)
    check_seeds(seeds, "tune")
    (Path(out) / "runs" / "tune").mkdir(parents=True, exist_ok=True)
    return run([("tune", w, g, s, str(tune_file(out, w["name"], g, s)), "tune", stop_at) for s in seeds for w, g in tuning_jobs()], workers)


def run_test(out, seeds, settings, stage, workers=2, stop_at=None):
    check_seeds(seeds, stage)
    (Path(out) / "runs" / "test").mkdir(parents=True, exist_ok=True)
    return run([("test", w, settings, s, str(test_file(out, w["name"], s)), stage, stop_at) for s in seeds for w in test_worlds()], workers)


def limit_worlds():
    return [dict(name=world_name(p, s), pair=p, share=s, mode="P2") for p in C.RATE_PAIRS for s in C.RATE_LIMIT_SHARES]


def run_limits(out, workers=2, stop_at=None):
    (Path(out) / "runs" / "tune").mkdir(parents=True, exist_ok=True)
    return run([("tune", w, "fast", s, str(tune_file(out, w["name"], "fast", s)), "tune", stop_at) for s in C.SIM_SEEDS_TUNE for w in limit_worlds()], workers)


def limit_table(curves):
    rows = []
    for w in sorted(limit_worlds() + tuning_worlds(), key=lambda x: (list(C.RATE_PAIRS).index(x["pair"]), x["share"])):
        for b in C.RATE_BUDGETS:
            for m in ("map_fixed", "share_fine"):
                p = pick(curves[(curves["world"] == w["name"]) & (curves["method"] == m)], b)
                rows.append(dict(pair=w["pair"], fixed_share=w["share"], budget=b, method=m, **p))
    t = pd.DataFrame(rows)
    return t.assign(reaches_bar=t["param"].notna() & (t["found_share"] >= C.RATE_USEFUL_FOUND), label="Simulated, tuning seeds only")


def read_tuning(out):
    seeds = list(C.SIM_SEEDS_TUNE)
    t = pd.concat([F.read_table(tune_file(out, w["name"], g, s)) for w, g in tuning_jobs() for s in seeds], ignore_index=True)
    grid = grids()
    want = {(w["name"], s, m, str(p)) for w, g in tuning_jobs() for s in seeds for m in (OLD if g == "old" else MAPS + ("share_fine",)) for p in grid[m]}
    if len(t) != len(want) or set(zip(t["world"], t["seed"], t["method"], t["param"])) != want:
        raise ValueError("the tuning runs are not complete")
    return t


def read_test(out, seeds, settings):
    t = pd.concat([F.read_table(test_file(out, w["name"], s)) for w in test_worlds() for s in seeds], ignore_index=True)
    want = {(c["name"], float(b), s, m, p[m]["param"]) for c in cases() for b, p in settings[c["tuned"]].items() for m in c["methods"] if p[m]["param"] is not None for s in seeds}
    own = t[t["method"] != "flag_all"]
    if len(own) != len(want) or set(zip(own["case"], own["budget"], own["seed"], own["method"], own["param"])) != want:
        raise ValueError("the test runs are not complete or used other settings")
    return t


def useful(false_mean, found_mean, skill_low):
    if any(math.isnan(v) for v in (false_mean, found_mean, skill_low)):
        return False
    return bool(false_mean <= C.RATE_BUDGET_MAIN * (1 + C.RATE_USEFUL_TOL) + F.TIE and found_mean >= C.RATE_USEFUL_FOUND - F.TIE and skill_low > 0)


def method_table(table, settings):
    rows = []
    for c in cases():
        for b, picks in settings[c["tuned"]].items():
            for m in c["methods"]:
                base = dict(case=c["name"], tuned=c["tuned"], budget=float(b), method=m, param=picks[m]["param"], status=picks[m]["status"])
                if picks[m]["param"] is None:
                    rows.append(dict(base, seeds=0, useful=False, lowest_false_share_tuning=picks[m]["lowest_false_share"]))
                    continue
                g = table[(table["case"] == c["name"]) & (table["budget"] == float(b)) & (table["method"] == m)]
                row = dict(base, seeds=len(g))
                for k in SCORES + EXTRA:
                    row[k], row[k + "_low"], row[k + "_high"] = E.mean_ci(g[k].to_numpy(float))
                row["useful"] = useful(row["false_share"], row["found_share"], row["skill_low"]) if float(b) == C.RATE_BUDGET_MAIN else math.nan
                rows.append(row)
    return pd.DataFrame(rows).assign(label="Simulated")


def compare_table(table, settings):
    rows = []
    for c in cases():
        if c["belief"]:
            continue
        for b, picks in settings[c["tuned"]].items():
            t = table[(table["case"] == c["name"]) & (table["budget"] == float(b))]
            for base in [m for m in c["methods"] if m != "map_fixed"]:
                own, other = picks["map_fixed"]["param"] is not None, picks[base]["param"] is not None
                head = dict(case=c["name"], budget=float(b), baseline=base)
                if not (own and other):
                    rows.append(dict(head, verdict="NEITHER REACHES" if not own and not other else "MAP CANNOT REACH" if other else "BASELINE CANNOT REACH"))
                    continue
                part = []
                for k in SCORES:
                    d, low, high = E.paired(t, "map_fixed", base, k)
                    a, z = (float(t.loc[t["method"] == m, k].mean()) for m in ("map_fixed", base))
                    margin = F.margin_of(k, z)
                    part.append(dict(head, metric=k, map_mean=a, baseline_mean=z, diff=d, low=low, high=high, margin=margin, call=F.call(d, low, high, margin), call_strict=F.call_strict(d, low, high, margin)))
                verdict, strict = F.verdict(p["call"] for p in part), F.verdict(p["call_strict"] for p in part)
                rows += [dict(p, verdict=verdict, verdict_strict=strict) for p in part]
    return pd.DataFrame(rows).assign(label="Simulated")


def claims(compare):
    v = compare.drop_duplicates(["case", "budget", "baseline"])
    return {f"{c} at {b:g}": bool(set(SHARES) <= set(g["baseline"]) and (g.loc[g["baseline"].isin(SHARES), "verdict"] == "WIN").all()) for (c, b), g in v.groupby(["case", "budget"], sort=False)}


def make_lock(curves_path, seeds, trial=False):
    return dict(script="61", trial=trial, tuning_seeds=list(C.SIM_SEEDS_TUNE), test_seeds=list(seeds), settings=pick_all(F.read_table(curves_path)), rate_pairs=C.RATE_PAIRS, hidden=C.RATE_HIDDEN, fixed_shares=C.RATE_FIXED_SHARES, fixed_p=C.RATE_FIXED_P,
                budgets=C.RATE_BUDGETS, tuning_rule=TUNING_RULE, useful_rule=USEFUL_RULE, verdict_rule=VERDICT_RULE, claim_rule=CLAIM_RULE, margins=C.FAIR_MARGINS, confidence=C.EVAL_CONF, cases=cases(), base=R.default_cfg(), hdbscan=C.BASELINE_HDBSCAN,
                grid={m: [str(p) for p in ps] for m, ps in grids().items()}, versions=F.versions(), tuning_sha256=H.fingerprint(curves_path), inputs_sha256=F.hashes(H.input_files()), code_sha256=F.hashes([C.ROOT / p for p in CODE]))

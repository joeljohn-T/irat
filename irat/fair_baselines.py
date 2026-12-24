import ast
import hashlib
import json
import math
import multiprocessing as mp
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

from . import config as C
from . import hard_misses as H
from . import sim_eval as E
from . import sim_map as M
from . import sim_passes as P
from . import sim_run as R
from . import sim_truth as S

SCORES = tuple(C.FAIR_MARGINS)
RELATIVE = ("fa_cell_days",)
BESIDE = ("changes_per_cell_year", "strict_fa_cell_days", "flagged_cell_days", "appear_median", "appear_never", "detect_route_median", "detect_all_never", "repair_median", "repair_median_cens")
SHARE_PICKS = ("share", "share_fine", "share_alt")
REPAIR_BESIDE = ("repair_all_n", "repair_uncleared_all")
METHODS = ("map", "B1", "B2") + SHARE_PICKS
BASELINES = METHODS[1:]
TIE = 1e-9
SPENT = tuple(C.SIM_SEEDS_TEST) + tuple(C.SIM_SEEDS_NEW)
APPROVED, FINE_ONLY = "approved", "fine only"
MATCHED, BELOW, NOT_MATCHED = "matched", "matched from below", "not matched"
CODE = ("irat/fair_baselines.py", "scripts/60_fair_baselines.py", "irat/sim_run.py", "irat/sim_map.py", "irat/sim_passes.py", "irat/sim_truth.py", "irat/sim_eval.py", "irat/hard_misses.py", "irat/config.py")
TUNING_RULE = (f"target: mean fa_cell_days of the map at its threshold over the tuning seeds. Among the settings within {C.FAIR_TOL:.0%} of the target on both sides: lowest repair_median_cens, then lowest appear_median_cens, "
               f"then lowest detect_route_never, then grid order. No setting there: the same order among the settings at most {C.FAIR_TOL:.0%} above the target, marked '{BELOW}'. "
               f"No setting at most {C.FAIR_TOL:.0%} above the target with detect_route_never at most {C.FAIR_MAX_NEVER:g}: the fewest fa_cell_days among the settings with detect_route_never at most {C.FAIR_MAX_NEVER:g}, marked '{NOT_MATCHED}'. "
               "share uses this rule on the approved grid of the share rule, share_fine uses it on the finer grid, which holds the approved one. share_alt: finer grid, two-sided band, lowest detect_route_never, then lowest unflagged_share, then grid order")
VERDICT_RULE = ("map minus baseline, seed by seed, mean and 95% t interval, on " + ", ".join(SCORES) + " (lower is better). BETTER: mean below minus the margin and the interval entirely below 0. "
                "WORSE: mean above the margin and the interval entirely above 0. LEVEL otherwise. WIN at least one better and none worse, LOSE at least one worse and none better, MIXED both, TIE neither, "
                "UNDECIDED if an interval cannot be computed. The margin of fa_cell_days is a share of the mean of the baseline, the others are absolute. "
                "Strict column: the whole interval must lie beyond the margin. The main verdict of a case on the share rule is the one against share")
CLAIM_RULE = ("'the map beats the share rule' may be said for a case only if the verdict is WIN against " + ", ".join(SHARE_PICKS[:-1]) + " and " + SHARE_PICKS[-1] + ". Otherwise the verdict against each of them is listed and the claim is not made")


BESIDE_RULE = ("beside the verdict, in no verdict, margin, tuning pick or claim: repair_uncleared_all is the repairs flagged at the time and never cleared over all repairs that empty a route cell, the same repairs for every method; "
               "repair_both is the never cleared share of the map and of the baseline on the repairs that both had flagged; map minus baseline, seed by seed, 95% t interval")


def versions():
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, scikit_learn=sklearn.__version__)


def map_threshold():
    summary = json.loads((H.TUNE_DIR / "summary_21.json").read_text(encoding="utf-8"))
    return E.parse_param("map", summary["chosen"]["map"])


def share_grid():
    return [(d, s, m) for d in C.FAIR_DAYS for s in C.FAIR_SHARES for m in C.FAIR_LEAST]


def fine_grid():
    out = [(d, s, m) for d in C.FAIR_FINE_DAYS for s in C.FAIR_FINE_SHARES for m in C.FAIR_FINE_LEAST]
    if not set(share_grid()) <= set(out):
        raise ValueError("the finer grid must hold the approved one")
    return out


def rule_of(name):
    return "share" if name in SHARE_PICKS else name


def tuning_grid():
    return dict(map=[float(t) for t in C.MAP_THRESHOLD_GRID], B1=[float(t) for t in C.FAIR_THRESHOLDS], B2=[(float(t), n) for t in C.FAIR_THRESHOLDS for n in C.FAIR_CLEAR], share=fine_grid())


def tuning_parts():
    grid = tuning_grid()
    parts = {"map_share": [("map", p) for p in grid["map"]] + [("share", p) for p in share_grid()]}
    approved = set(share_grid())
    parts["share_fine"] = [("share", p) for p in grid["share"] if p not in approved]
    for t in C.FAIR_THRESHOLDS:
        parts[f"clusters{t:g}"] = [("B1", float(t))] + [("B2", (float(t), n)) for n in C.FAIR_CLEAR]
    return parts


def parse(text):
    return ast.literal_eval(str(text))


def window_sums(x, days):
    if days < 1:
        raise ValueError("the window needs at least one day")
    total = np.vstack([np.zeros((1, x.shape[1]), np.int64), np.cumsum(x, axis=0, dtype=np.int64)])
    start = np.maximum(np.arange(1, len(x) + 1) - days, 0)
    return total[1:] - total[start]


def share_rule(passes, seen, share, least, route_cell):
    if least < 1 or not 0 < share <= 1:
        raise ValueError("the rule needs at least one report and a share above 0 and at most 1")
    return (passes > 0) & (seen >= least) & (seen >= share * passes - TIE) & route_cell[None, :]


def share_flags(n_pass, n_seen, days, share, least, route_cell):
    return share_rule(window_sums(n_pass, days), window_sums(n_seen, days), share, least, route_cell)


def ratio(top, bottom):
    return float(top) / float(bottom) if bottom > 0 else math.nan


def extra_scores(flags, count_cov, route_cell):
    f = flags[:, route_cell]
    seeable = count_cov[:, route_cell] > 0
    flips = int((f[1:] != f[:-1]).sum())
    return dict(unflagged_share=ratio(int((seeable & ~f).sum()), int(seeable.sum())), strict_fa_cell_days=int((f & ~seeable).sum()), changes_per_cell_year=ratio(flips, int(route_cell.sum())))


def repair_events(count, route_cell):
    day, cell = np.nonzero((count[1:] == 0) & (count[:-1] > 0) & route_cell[None, :])
    day = day + 1
    return dict(day=day, cell=cell, refill=M.next_true(count > 0)[day, cell])


def repair_outcome(flags, events, route_cell):
    f = flags & route_cell[None, :]
    day, cell = events["day"], events["cell"]
    flagged = f[day - 1, cell]
    clear = M.next_true(~f)[day, cell]
    return dict(flagged=flagged, uncleared=flagged & ~((clear < events["refill"]) & (clear < M.BIG)))


def all_repairs(outcome):
    n = len(outcome["flagged"])
    return dict(repair_all_n=n, repair_uncleared_all=ratio(int(outcome["uncleared"].sum()), n))


def both_flagged(map_outcome, outcome):
    if len(map_outcome["flagged"]) != len(outcome["flagged"]):
        raise ValueError("the two methods were not scored on the same repairs")
    both = map_outcome["flagged"] & outcome["flagged"]
    n = int(both.sum())
    return dict(repair_both_n=n, repair_both_map=ratio(int(map_outcome["uncleared"][both].sum()), n), repair_both_own=ratio(int(outcome["uncleared"][both].sum()), n))


NO_PAIR = dict(repair_both_n=math.nan, repair_both_map=math.nan, repair_both_own=math.nan)


class Year:
    def __init__(self, seed, cfg, inp, options=None):
        self.seed, self.cfg = seed, cfg
        self.cov, self.centres = inp.cov(cfg["res"], cfg["gps_sd"])
        mean = S.mean_from_median(cfg["repair_median"])
        rates = S.arrival_rates(inp.standing, mean, cfg["arrival_scale"], S.day_months(C.SIM_START_DATE, C.SIM_DAYS), C.SIM_MONSOON_MONTHS, cfg["monsoon_mult"])
        truth = S.make_truth(seed, inp.probs(cfg["mode"]), inp.standing, mean, rates, cfg["arrival_scale"])
        extra = {} if options is None else options(seed, truth, self.cov, cfg)
        self.info = {} if options is None else dict(options.info)
        ps = P.simulate_passes(seed, truth, self.cov, share=cfg["share"], d=cfg["d"], fa_per_km=cfg["fa"], repeat_share=cfg["repeat_share"], repeat_p=cfg["repeat_p"], **extra)
        self.n_pass, self.n_seen, self.n_events = ps["n_pass"], ps["n_seen"], ps["n_events"]
        self.route_cell = self.cov["N"].sum(axis=0) > 0
        piece = truth["piece_idx"].to_numpy()
        self.appear, self.repair = truth["appear_day"].to_numpy(), truth["repair_day"].to_numpy()
        self.cell_idx = self.cov["piece_cell"][piece]
        self.on_route = self.cov["f"][piece].max(axis=1) > 0
        ncell, on = len(self.route_cell), self.on_route
        self.count = M.cell_counts(self.appear, self.repair, self.cell_idx, C.SIM_DAYS, ncell)
        self.count_cov = M.cell_counts(self.appear[on], self.repair[on], self.cell_idx[on], C.SIM_DAYS, ncell)
        self.digest = digest(piece, self.appear, self.repair, self.n_pass, self.n_seen, self.n_events)
        self._post, self._score, self._window, self._events = None, {}, {}, None

    def posterior(self):
        if self._post is None:
            c = self.cfg
            q = 1.0 - np.exp(-(c["fa"] if c["map_fa"] is None else c["map_fa"]) * self.cov["Lbar_m"] / 1000.0)
            self._post = M.map_posterior(self.n_pass, self.n_seen, q, c["d"] if c["map_d"] is None else c["map_d"], c["prior"], C.MAP_Q_FLOOR, C.MAP_ODDS_CLIP)
        return self._post

    def score(self, clear=None):
        if clear not in self._score:
            self._score[clear] = M.decayed_score(self.n_events, C.BASELINE_DECAY_PER_DAY, clear, self.n_pass, self.n_seen)
        return self._score[clear]

    def window(self, days):
        if days not in self._window:
            self._window[days] = window_sums(self.n_pass, days), window_sums(self.n_seen, days)
        return self._window[days]

    def events(self):
        if self._events is None:
            self._events = repair_events(self.count, self.route_cell)
        return self._events

    def flags(self, method, param, cache=None):
        if method == "map":
            return M.map_flags(self.posterior(), param, self.route_cell)
        if method == "share":
            days, share, least = param
            return share_rule(*self.window(days), share, least, self.route_cell)
        if method not in ("B1", "B2"):
            raise ValueError(f"unknown method {method}")
        theta, clear = (param, None) if method == "B1" else param
        return M.baseline_flags(self.score(clear), theta, self.centres, self.route_cell, C.BASELINE_HDBSCAN, cache)

    def row(self, method, param, cache=None, outcomes=None):
        flags = self.flags(method, param, cache)
        if outcomes is not None:
            outcomes[method, param] = repair_outcome(flags, self.events(), self.route_cell)
        r = M.score_flags(flags, self.count, self.appear, self.repair, self.cell_idx, self.on_route, self.route_cell, self.count_cov)
        return dict(R._flat(self.seed, method, param, r), **extra_scores(flags, self.count_cov, self.route_cell))


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype=np.int64).tobytes())
    return h.hexdigest()


def check_seeds(seeds, stage):
    seeds = set(seeds)
    if stage not in ("tune", "trial", "test"):
        raise ValueError("unknown stage")
    if not seeds:
        raise ValueError("no seeds")
    if seeds & set(SPENT):
        raise ValueError("seeds 101 to 120 and 201 to 220 are spent")
    if stage == "test" and seeds & set(C.SIM_SEEDS_TUNE):
        raise ValueError("a tuning seed cannot be used for a result")
    if stage == "test" and not seeds <= set(C.FAIR_SEEDS):
        raise ValueError("the test may only use the seeds set aside for it")
    if stage != "test" and not seeds <= set(C.SIM_SEEDS_TUNE):
        raise ValueError("tuning and trials may only use tuning seeds")


def tune_rows(seed, settings, inp):
    check_seeds([seed], "tune")
    year, cache = Year(seed, R.default_cfg(), inp), {}
    return pd.DataFrame([year.row(method, param, cache) for method, param in settings])


def cases():
    out = [dict(name="central_P2", cfg=dict(mode="P2"), kind=None, params=[], source=None), dict(name="central_P1", cfg=dict(mode="P1"), kind=None, params=[], source=None),
           dict(name="hidden", cfg=dict(mode="P2"), kind="hidden", params=[C.FAIR_HIDDEN], source=None)]
    out += [dict(name=f"rough_{100 * s:.0f}", cfg=dict(mode="P2"), kind="rough", params=[s, "stays_rough", C.ROUGH_FA_PER_KM], source=None) for s in C.FAIR_ROUGH]
    for k in C.FAIR_BELIEFS:
        out.append(dict(name=f"belief_x{k:g}", cfg=dict(mode="P2", map_d=k * C.SIM_DETECT_PER_PASS, map_fa=k * C.SIM_FA_PER_KM), kind=None, params=[], source="central_P2"))
    if any(not 0 < c["cfg"].get("map_d", 0.5) < 1 for c in out):
        raise ValueError("the hit rate the map believes must stay between 0 and 1")
    return out


def with_repairs(rows, outcomes):
    extra = [dict(all_repairs(outcomes[m]), **(NO_PAIR if m == "map" else both_flagged(outcomes["map"], outcomes[m]))) for m in rows["method"]]
    return rows.assign(**{k: [e[k] for e in extra] for k in extra[0]})


def score_case(seed, case, settings, inp, stage, source=None):
    check_seeds([seed], stage)
    year = Year(seed, R.default_cfg(**case["cfg"]), inp, H.make_options(case["kind"], case["params"]) if case["kind"] else None)
    if case["source"] is None:
        done, rows, seen, outcomes = {}, [], {}, {}
        for name in METHODS:
            method = rule_of(name)
            param = parse(settings[name]["param"])
            if (method, param) not in done:
                done[method, param] = year.row(method, param, outcomes=seen)
            outcomes[name] = seen[method, param]
            rows.append(dict(done[method, param], method=name))
        return with_repairs(pd.DataFrame(rows), outcomes).assign(case=case["name"], year_sha=year.digest, **year.info), outcomes
    source_rows, source_outcomes = (None, None) if source is None else source
    if source_rows is None or set(source_rows["seed"]) != {seed} or set(source_rows["method"]) != set(METHODS):
        raise ValueError(f"{case['name']} needs the saved rows of {case['source']} for seed {seed}")
    if set(source_rows["year_sha"]) != {year.digest}:
        raise ValueError(f"{case['name']} seed {seed}: the potholes and passes differ from {case['source']}")
    want = {name: settings[name]["param"] for name in METHODS}
    if dict(zip(source_rows["method"], source_rows["param"])) != want:
        raise ValueError(f"{case['source']} seed {seed} was scored with other settings")
    seen, param = {}, parse(settings["map"]["param"])
    own = pd.DataFrame([year.row("map", param, outcomes=seen)])
    outcomes = dict(source_outcomes, map=seen["map", param])
    rest = source_rows[source_rows["method"] != "map"].drop(columns=["case", "year_sha"])
    return with_repairs(pd.concat([own, rest], ignore_index=True), outcomes).assign(case=case["name"], year_sha=year.digest), outcomes


def read_table(path):
    return pd.read_csv(path, dtype={"param": str}, float_precision="round_trip")


def save_table(table, path):
    tmp = Path(path).with_suffix(".tmp")
    table.to_csv(tmp, index=False)
    tmp.replace(path)


def save_outcomes(outcomes, year_sha, settings, path):
    tmp = Path(path).with_suffix(".npz_tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, year_sha=np.array(year_sha), methods=np.array(METHODS), params=np.array([settings[m]["param"] for m in METHODS]), flagged=np.array([outcomes[m]["flagged"] for m in METHODS]), uncleared=np.array([outcomes[m]["uncleared"] for m in METHODS]))
    tmp.replace(path)


def read_outcomes(path, year_sha, settings):
    with np.load(path, allow_pickle=False) as z:
        if str(z["year_sha"]) != year_sha:
            raise ValueError("the saved repairs belong to other potholes and passes")
        if dict(zip(z["methods"].tolist(), z["params"].tolist())) != {m: settings[m]["param"] for m in METHODS}:
            raise ValueError("the saved repairs belong to other settings")
        flagged, uncleared = z["flagged"], z["uncleared"]
    return {m: dict(flagged=flagged[i], uncleared=uncleared[i]) for i, m in enumerate(METHODS)}


def _start():
    global _INPUTS
    _INPUTS = H.load_inputs()[0]


def tune_file(out, part, seed):
    return Path(out) / "runs" / "tune" / f"{part}_{seed}.csv"


def case_file(out, case, seed):
    return Path(out) / "runs" / "test" / f"{case}_{seed}.csv"


def outcome_file(out, case, seed):
    return case_file(out, case, seed).with_suffix(".npz")


def _tune_job(job):
    out, part, seed, stop_at = job
    if stop_at is not None and time.time() > stop_at:
        return part, seed, None
    t0 = time.time()
    save_table(tune_rows(seed, tuning_parts()[part], _INPUTS), tune_file(out, part, seed))
    return part, seed, time.time() - t0


def _case_job(job):
    out, case, seed, settings, stage, stop_at = job
    if stop_at is not None and time.time() > stop_at:
        return case["name"], seed, None
    t0 = time.time()
    source = None
    if case["source"] is not None:
        saved = read_table(case_file(out, case["source"], seed))
        source = saved, read_outcomes(outcome_file(out, case["source"], seed), saved["year_sha"].iloc[0], settings)
    rows, outcomes = score_case(seed, case, settings, _INPUTS, stage, source)
    if case["name"] in {c["source"] for c in cases()}:
        save_outcomes(outcomes, rows["year_sha"].iloc[0], settings, outcome_file(out, case["name"], seed))
    save_table(rows, case_file(out, case["name"], seed))
    return case["name"], seed, time.time() - t0


def run_jobs(work, jobs, total, workers):
    left = len(jobs)
    print(f"{total - left} of {total} runs already saved", flush=True)
    if jobs:
        with mp.get_context("spawn").Pool(max(1, min(workers, left)), initializer=_start) as pool:
            for name, seed, took in pool.imap_unordered(work, jobs, chunksize=1):
                if took is not None:
                    left -= 1
                    print(f"  {name} seed {seed}: {took:.0f} s, {left} left", flush=True)
    return left


def run_tuning(out, seeds, workers=2, stop_at=None):
    check_seeds(seeds, "tune")
    parts = list(tuning_parts())
    tune_file(out, parts[0], seeds[0]).parent.mkdir(parents=True, exist_ok=True)
    jobs = [(str(out), p, s, stop_at) for p in parts for s in seeds if not tune_file(out, p, s).exists()]
    return run_jobs(_tune_job, jobs, len(parts) * len(seeds), workers)


def run_cases(out, seeds, settings, stage, workers=2, stop_at=None):
    check_seeds(seeds, stage)
    todo = cases()
    case_file(out, todo[0]["name"], seeds[0]).parent.mkdir(parents=True, exist_ok=True)
    for first in (True, False):
        group = [c for c in todo if (c["source"] is None) == first]
        jobs = [(str(out), c, s, settings, stage, stop_at) for c in group for s in seeds if not case_file(out, c["name"], s).exists()]
        left = run_jobs(_case_job, jobs, len(group) * len(seeds), workers)
        if left:
            return left + (len(todo) - len(group)) * len(seeds) * first
    return 0


def read_tuning(out, seeds):
    parts = tuning_parts()
    t = pd.concat([read_table(tune_file(out, p, s)) for p in parts for s in seeds], ignore_index=True)
    want = {(s, m, str(p)) for s in seeds for settings in parts.values() for m, p in settings}
    if len(t) != len(want) or set(zip(t["seed"], t["method"], t["param"])) != want:
        raise ValueError("the tuning runs are not complete")
    return t


def read_cases(out, seeds, settings):
    t = pd.concat([read_table(case_file(out, c["name"], s)) for c in cases() for s in seeds], ignore_index=True)
    want = {(c["name"], s, m) for c in cases() for s in seeds for m in METHODS}
    if len(t) != len(want) or set(zip(t["case"], t["seed"], t["method"])) != want:
        raise ValueError("the runs are not complete")
    if any(p != settings[m]["param"] for m, p in zip(t["method"], t["param"])):
        raise ValueError("the saved runs were scored with other settings than the lock")
    return t


def in_band(fa, target, tol=C.FAIR_TOL):
    return (np.asarray(fa, float) - target <= tol * target + TIE) & (target - np.asarray(fa, float) <= tol * target + TIE)


def curve_table(table, target):
    mean = table.drop(columns="seed").groupby(["method", "param"], as_index=False).mean(numeric_only=True)
    order = {(m, str(p)): i for m, ps in tuning_grid().items() for i, p in enumerate(ps)}
    rank = {m: i for i, m in enumerate(tuning_grid())}
    mean.insert(2, "grid_order", [order[k] for k in zip(mean["method"], mean["param"])])
    approved = {str(p) for p in share_grid()}
    mean.insert(3, "grid", [FINE_ONLY if m == "share" and p not in approved else APPROVED for m, p in zip(mean["method"], mean["param"])])
    mean.insert(4, "in_band", in_band(mean["fa_cell_days"], target))
    mean = mean.sort_values(["method", "grid_order"], key=lambda c: c.map(rank) if c.name == "method" else c, ignore_index=True)
    return mean.assign(seeds=table["seed"].nunique(), label="Simulated")


def target_of(table, theta):
    rows = table[(table["method"] == "map") & (table["param"] == str(theta))]
    if rows.empty:
        raise ValueError("the map has no tuning row at its threshold")
    return float(rows["fa_cell_days"].mean())


def first_by(table, keys):
    return table.sort_values(list(keys) + ["grid_order"], na_position="last", kind="stable").iloc[0]


def pick(curves, method, target, tol=C.FAIR_TOL, max_never=C.FAIR_MAX_NEVER):
    t = curves[curves["method"] == method]
    if t.empty:
        raise ValueError(f"no tuning rows for {method}")
    below = t[t["fa_cell_days"] <= target * (1 + tol) + TIE]
    if not (below["detect_route_never"] <= max_never).any():
        useful = t[t["detect_route_never"] <= max_never]
        if useful.empty:
            raise ValueError(f"every setting of {method} misses too many potholes")
        return dict(param=first_by(useful, ["fa_cell_days", "detect_route_never"])["param"], status=NOT_MATCHED)
    band = t[in_band(t["fa_cell_days"], target, tol)]
    pool, status = (below, BELOW) if band.empty else (band, MATCHED)
    return dict(param=first_by(pool, ["repair_median_cens", "appear_median_cens", "detect_route_never"])["param"], status=status)


def pick_alt(curves, target, tol=C.FAIR_TOL):
    t = curves[curves["method"] == "share"]
    band = t[in_band(t["fa_cell_days"], target, tol)]
    if band.empty:
        return dict(pick(curves, "share", target, tol))
    return dict(param=first_by(band, ["detect_route_never", "unflagged_share"])["param"], status=MATCHED)


def pick_all(curves, theta):
    target = target_of(curves, theta)
    out = dict(map=dict(param=str(theta), status="reference"))
    for method in ("B1", "B2", "share"):
        out[method] = pick(curves[curves["grid"] == APPROVED], method, target)
    out["share_fine"] = pick(curves, "share", target)
    out["share_alt"] = pick_alt(curves, target)
    return out, target


def same_picks(settings):
    return [[a, b] for i, a in enumerate(SHARE_PICKS) for b in SHARE_PICKS[i + 1:] if settings[a]["param"] == settings[b]["param"]]


def band_table(curves, settings):
    t = curves[(curves["method"] == "share") & curves["in_band"]].copy()
    parts = [parse(p) for p in t["param"]]
    t = t.assign(window_days=[p[0] for p in parts], share=[p[1] for p in parts], least=[p[2] for p in parts], picked_as=[" ".join(n for n in SHARE_PICKS if settings[n]["param"] == p) for p in t["param"]])
    return t[["param", "grid", "window_days", "share", "least", *SCORES, "changes_per_cell_year", "repair_median_cens", "appear_median_cens", "picked_as", "label"]].reset_index(drop=True)


def margin_of(metric, baseline_mean):
    m = C.FAIR_MARGINS[metric]
    return m * baseline_mean if metric in RELATIVE else m


def call(mean, low, high, margin):
    if any(math.isnan(v) for v in (mean, low, high, margin)):
        return "UNDECIDED"
    if mean < -margin and high < 0:
        return "BETTER"
    if mean > margin and low > 0:
        return "WORSE"
    return "LEVEL"


def call_strict(mean, low, high, margin):
    if any(math.isnan(v) for v in (mean, low, high, margin)):
        return "UNDECIDED"
    return "BETTER" if high < -margin else "WORSE" if low > margin else "LEVEL"


def verdict(calls):
    calls = list(calls)
    if not calls or "UNDECIDED" in calls:
        return "UNDECIDED"
    return {(True, False): "WIN", (False, True): "LOSE", (True, True): "MIXED", (False, False): "TIE"}["BETTER" in calls, "WORSE" in calls]


def may_claim(verdicts):
    return all(verdicts[n] == "WIN" for n in SHARE_PICKS)


def fa_matched(map_fa, baseline_fa, tol=C.FAIR_TOL):
    return bool(abs(baseline_fa - map_fa) <= tol * map_fa + TIE)


def compare_repairs(table, base):
    own, ref = (table[table["method"] == m].set_index("seed").sort_index() for m in (base, "map"))
    if not own.index.equals(ref.index):
        raise ValueError(f"map and {base} were not scored on the same seeds")
    out = {}
    for key, a, b in (("uncleared_all", ref["repair_uncleared_all"], own["repair_uncleared_all"]), ("both", own["repair_both_map"], own["repair_both_own"])):
        d, low, high = E.mean_ci((a - b).to_numpy(float))
        out.update({f"{key}_map": float(a.mean()), f"{key}_baseline": float(b.mean()), f"{key}_diff": d, f"{key}_low": low, f"{key}_high": high, f"{key}_pairs": int((a - b).notna().sum())})
    return dict(repair_all_n=float(own["repair_all_n"].mean()), repair_both_n=float(own["repair_both_n"].mean()), **out)


def compare_case(table, settings):
    rows = []
    mean = table.groupby("method")[list(SCORES)].mean()
    for base in BASELINES:
        part = []
        for metric in SCORES:
            both = table[table["method"].isin(["map", base])].pivot(index="seed", columns="method", values=metric)
            d, low, high = E.paired(table, "map", base, metric)
            margin = margin_of(metric, float(mean.loc[base, metric]))
            part.append(dict(baseline=base, param=settings[base]["param"], tuned=settings[base]["status"], metric=metric, map_mean=float(mean.loc["map", metric]), baseline_mean=float(mean.loc[base, metric]), diff=d, low=low, high=high,
                             margin=margin, pairs=int(both.notna().all(axis=1).sum()), call=call(d, low, high, margin), call_strict=call_strict(d, low, high, margin)))
        beside = compare_repairs(table, base)
        close = fa_matched(float(mean.loc["map", "fa_cell_days"]), float(mean.loc[base, "fa_cell_days"]))
        rows += [dict(r, main=base in ("B1", "B2", "share"), verdict=verdict(p["call"] for p in part), verdict_strict=verdict(p["call_strict"] for p in part), fa_within_tol=close, **beside) for r in part]
    out = pd.DataFrame(rows)
    return out.assign(may_claim_share=may_claim(dict(zip(out["baseline"], out["verdict"]))))


def method_case(table, settings):
    rows = []
    for name in METHODS:
        g = table[table["method"] == name]
        for metric in SCORES + BESIDE + REPAIR_BESIDE:
            m, low, high = E.mean_ci(g[metric].to_numpy())
            rows.append(dict(method=name, param=settings[name]["param"], metric=metric, in_verdict=metric in SCORES, mean=m, low=low, high=high, seeds=len(g)))
    return pd.DataFrame(rows)


def code_files():
    return [C.ROOT / p for p in CODE]


def hashes(files):
    return {p.relative_to(C.ROOT).as_posix(): H.fingerprint(p) for p in files}


def make_lock(curves_path, theta, seeds, trial=False):
    settings, target = pick_all(read_table(curves_path), theta)
    return dict(script="60", trial=trial, tuning_seeds=list(C.SIM_SEEDS_TUNE), test_seeds=list(seeds), base=R.default_cfg(), settings=settings, target_fa_cell_days=target, tuning_rule=TUNING_RULE,
                tolerance=C.FAIR_TOL, most_never_found=C.FAIR_MAX_NEVER, grid={m: [str(p) for p in ps] for m, ps in dict(tuning_grid(), share=share_grid(), share_fine=fine_grid()).items()}, hdbscan=C.BASELINE_HDBSCAN, cases=cases(), scores=SCORES, margins=C.FAIR_MARGINS,
                relative_margins=RELATIVE, verdict_rule=VERDICT_RULE, claim_rule=CLAIM_RULE, beside_rule=BESIDE_RULE, versions=versions(), confidence=C.EVAL_CONF, tuning_sha256=H.fingerprint(curves_path), inputs_sha256=hashes(H.input_files()), code_sha256=hashes(code_files()))


def saved_cases(out):
    return any((Path(out) / "runs" / "test").glob("*.csv"))


def saved_lock(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def other_versions(path, lock):
    old = saved_lock(path).get("versions", {})
    return [f"{k} {old.get(k)} in the lock, {v} here" for k, v in lock["versions"].items() if old.get(k) != v]


def write_lock(path, lock):
    path = Path(path)
    if path.exists():
        lock = dict(lock, versions=saved_lock(path).get("versions"))
    if not path.exists() and saved_cases(path.parent):
        raise ValueError("there are saved runs without a lock")
    return H.write_or_check_lock(path, lock)


def check_lock(path, lock):
    path = Path(path)
    if not path.exists():
        raise ValueError("there is no lock, run --step lock first")
    old = saved_lock(path)
    changed = H.lock_diff(old, dict(lock, versions=old.get("versions")))
    if changed:
        raise ValueError("these parts differ from the lock: " + ", ".join(changed))


def same_as_script_21(table, seeds, tol=0.005):
    old = pd.read_csv(H.TUNE_DIR / "tuning_grid.csv", dtype={"param": str}, float_precision="round_trip")
    old = old[old["seed"].isin(seeds)]
    both = old.merge(table, on=["seed", "method", "param"], suffixes=("_old", "_new"))
    m = both[both["method"] == "map"]
    b = both[both["method"] != "map"]
    map_gap = max((float(np.nanmax(np.abs(m[f"{c}_old"].to_numpy(float) - m[f"{c}_new"].to_numpy(float)), initial=0.0)) for c in E.REPORTED), default=math.nan) if len(m) else math.nan
    same_nan = all((m[f"{c}_old"].isna() == m[f"{c}_new"].isna()).all() for c in E.REPORTED)
    base_gap = float((b["fa_cell_days_new"] / b["fa_cell_days_old"] - 1).abs().max()) if len(b) else 0.0
    return dict(rows=len(both), of=len(old), map_rows=len(m), map_gap=map_gap, base_rows=len(b), base_gap=base_gap, ok=bool(len(m) > 0 and same_nan and map_gap <= 1e-9 and base_gap <= tol))

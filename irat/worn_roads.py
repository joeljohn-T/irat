import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from . import config as C
from . import fair_baselines as F
from . import hard_misses as H
from . import real_rates as Q
from . import sim_eval as E
from . import sim_run as R
from . import spot_test as T
from . import spots as K
from . import spots_fast as X

STREAM = 100
GOOD, WORN, GOOD_HIGH = 0.7, 12.1, 2.4
HIT, HIT_LOW = C.RATE_PAIRS["main"][0], (36 - 18.3) / (58 - 18.3)
BELIEVED_FA, BELIEVED_HIT = C.RATE_PAIRS["main"][1], C.RATE_PAIRS["main"][0]
MISTAKES = 0.1
MISTAKES_LOW = 0.05
CHECKS = K.MAIN_CHECKS
MIN_GAIN = 0.10
TEST_SEEDS = tuple(range(321, 341))
SPENT = tuple(range(101, 121)) + tuple(range(201, 321))
RESULTS = C.RESULTS / "phase9_67_worn_roads"
LOCK63 = K.RESULTS / "lock_63.json"
TUNING63 = K.RESULTS / "tuning_63.csv"
BASE = dict(worn=0.5, good=GOOD, bad=WORN, hit=HIT, mode="P2", only_worn=False, fixed=K.MAIN_FIXED)
RANDOM, REPEAT = ("random", MISTAKES), ("repeat", MISTAKES)
MAIN = "W50"
SAME = dict(BASE, name="same_rate", good=BELIEVED_FA, bad=BELIEVED_FA)
CASES = (
    dict(BASE, name="W50"),
    dict(BASE, name="W20", worn=0.2),
    dict(BASE, name="W80", worn=0.8),
    dict(BASE, name="G", good=GOOD_HIGH),
    dict(BASE, name="H", hit=HIT_LOW),
    dict(BASE, name="V20", worn=0.2, only_worn=True),
    dict(BASE, name="V50", only_worn=True),
    dict(BASE, name="P1", mode="P1"),
    dict(BASE, name="F97", fixed=0.97),
    dict(BASE, name="ALL", worn=0.8, good=GOOD_HIGH, hit=HIT_LOW),
)
SHOWN = ("false_share", "found_share", "skill", "rule_found", "gain", "spot_right", "spot_found", "false_late", "found_late", "checks_per_day", "checks_wrong_share", "flagged_share", "fa_cell_days")
CODE = ("irat/worn_roads.py", "scripts/67_worn_roads.py") + T.CODE
USEFUL_RULE = Q.USEFUL_RULE + f"; and the mean of found_share minus the found_share of the road-length rule at the same false_share is at least {MIN_GAIN:.0%}, with its 95% interval above 0"
TUNING_RULE = f"strict setting: case {MAIN} with repeating mistakes, tuning seeds, script 63's grid; among the settings with mean false_share at most {C.RATE_BUDGET_MAIN:.0%} the highest found_share, then the lowest detect_route_never, then grid order"
KNOWN_BEFORE = "a trial on tuning seeds 1 and 2 was seen before the margin and the cases were fixed"


def check_seeds(seeds, stage):
    seeds = set(seeds)
    if stage not in ("tune", "test") or not seeds:
        raise ValueError("unknown stage or no seeds")
    if seeds & set(SPENT):
        raise ValueError("these seeds are spent")
    if not seeds <= set(TEST_SEEDS if stage == "test" else C.SIM_SEEDS_TUNE):
        raise ValueError("these seeds do not belong to this stage")


def mistakes_of(name):
    return (RANDOM, REPEAT) + ((("repeat", MISTAKES_LOW),) if name == MAIN else ())


def draw_worn(seed, share, road, bus_km):
    if not 0 < share < 1:
        raise ValueError("the worn share must be between 0 and 1")
    names, of = np.unique(np.asarray(road), return_inverse=True)
    order = np.random.default_rng([seed, STREAM]).permutation(len(names))
    km = np.cumsum(np.bincount(of, weights=bus_km, minlength=len(names))[order])
    if km[-1] <= 0:
        raise ValueError("no bus road")
    worn = np.zeros(len(names), bool)
    worn[order[:int(np.searchsorted(km, share * km[-1])) + 1]] = True
    return worn[of]


class OnlyWorn:
    def __init__(self, inp, worn):
        self._inp, self._worn = inp, np.asarray(worn, bool)

    def __getattr__(self, name):
        return getattr(self._inp, name)

    def probs(self, mode):
        p = np.where(self._worn, np.asarray(self._inp.probs(mode), float), 0.0)
        if p.sum() <= 0:
            raise ValueError("no worn road can hold a pothole")
        return p / p.sum()


def year_on_roads(seed, fixed, cfg, inp, roads, year, truth, d_each, worn, good, bad):
    rates = np.where(worn, bad, good).astype(float)
    with np.errstate(divide="ignore"):
        spot = K.SpotYear(seed, fixed, dict(cfg, fa=rates), inp, roads, year, truth, d_each)
    spot.true_rate = spot.rate
    spot.rate = spot.rate / rates * BELIEVED_FA
    spot.cfg = dict(spot.cfg, d=BELIEVED_HIT)
    return spot


@njit(cache=True)
def _repeat(start, spot, value, real, level, n, cell, ncell, misses, fooled, per_day, reopen, recheck):
    days = len(start) - 1
    proven = np.zeros((days, ncell), np.bool_)
    open_again, next_check, waiting = np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32)
    last = np.full(n, -2, np.int32)
    confirmed = np.zeros(n, np.bool_)
    able, high = np.empty(n + 1, np.int64), np.empty(n + 1, np.int64)
    log = np.zeros(4, np.int64)
    for t in range(days):
        count = size = 0
        for k in range(start[t], start[t + 1]):
            high[size] = k
            size += value[k] >= level
        for k in high[:size]:
            i = spot[k]
            kept = last[i] == t - 1
            waiting[i] = waiting[i] if kept else t
            confirmed[i] &= kept
            last[i] = t
            able[count] = k
            count += (open_again[i] <= t) & (next_check[i] <= t)
        if per_day and count:
            chosen = X._first(able[:count], value, waiting, spot, per_day) if count > per_day else able[:count]
            for k in chosen:
                i = spot[k]
                wrong = misses[i] if real[k] else fooled[i]
                says = real[k] != wrong
                log[2] += 1
                log[3] += wrong
                confirmed[i] = says
                if says:
                    next_check[i] = t + recheck
                else:
                    open_again[i] = t + reopen
        for k in high[:size]:
            i = spot[k]
            if confirmed[i]:
                proven[t, cell[i]] = True
                log[0] += 1
                log[1] += real[k]
    return proven, log


def wrong_spots(seed, n, share):
    if not 0 <= share < 1:
        raise ValueError("bad share of mistakes")
    rng = np.random.default_rng([seed, STREAM, 1])
    return rng.random(n) < share, rng.random(n) < share


def scan(c, level, per_day, kind, share, seed, reopen=K.REOPEN_DAYS, recheck=K.RECHECK_DAYS):
    if kind == "random":
        _, proven, log, both = X.scan(c, level, per_day, share, seed, reopen, recheck)
        wrong = log["muted_real"] + log["confirmed_wrong"]
        return proven, dict(both[1], checks_done=log["checks_done"], checks_wrong_share=F.ratio(wrong, log["checks_done"]))
    if kind != "repeat" or per_day < 0:
        raise ValueError("unknown kind of mistakes or bad number of checks")
    if level < c.lowest:
        raise ValueError("the threshold is below the lowest one the candidates were collected for")
    misses, fooled = wrong_spots(seed, c.n, share)
    proven, log = _repeat(c.start, c.spot, c.value, c.real, np.float32(level), c.n, c.cell, c.ncell, misses, fooled, per_day, reopen, recheck)
    shown, right, done, wrong = log.tolist()
    return proven, dict(spot_right=F.ratio(right, shown), spot_found=F.ratio(right, c.holes), checks_done=done, checks_wrong_share=F.ratio(wrong, done))


def length_rule(false_share, road_km, route, count, count_cov):
    cells = np.flatnonzero(route)
    order = cells[np.argsort(-np.asarray(road_km, float)[cells], kind="stable")]
    empty, full = (count[:, order] == 0).sum(axis=0), (count_cov[:, order] > 0).sum(axis=0)
    if empty.sum() == 0 or full.sum() == 0:
        return math.nan
    take = int(np.searchsorted(np.cumsum(empty) / empty.sum(), false_share + F.TIE, side="right"))
    return float(full[:take].sum() / full.sum())


class World:
    def __init__(self, seed, case, inp, trips):
        self.seed, self.case = seed, case
        cfg = dict(R.default_cfg(mode=case["mode"], d=case["hit"], fa=BELIEVED_FA), gps_sd=C.SIM_GPS_SD_M)
        length = inp.pieces["length_m"].to_numpy(float)
        cov, _ = inp.cov(C.H3_RESOLUTION, C.SIM_GPS_SD_M)
        roads = K.Roads(inp, cov, trips)
        use = roads.of_piece >= 0
        worn = draw_worn(seed, case["worn"], inp.pieces["edge_id"].to_numpy(), np.where(use, length, 0.0) / 1000.0)
        place = OnlyWorn(inp, worn) if case["only_worn"] else inp
        self.year = Q.RealYear(seed, cfg, place, case["fixed"])
        truth, d_each = T.truth_of(seed, cfg, place, self.year.cov)
        if not (np.array_equal(truth["appear_day"], self.year.appear) and np.array_equal(truth["repair_day"], self.year.repair)):
            raise ValueError("the potholes differ from the ones that are scored")
        if case["only_worn"] and not worn[truth["piece_idx"].to_numpy()].all():
            raise ValueError("a pothole sits on a good road")
        self.roads, self.worn = roads, worn[use]
        self.spot = year_on_roads(seed, case["fixed"], cfg, inp, roads, self.year, truth, d_each, self.worn, case["good"], case["bad"])
        self.stock = inp.standing / roads.km_all
        self.road_km = np.bincount(self.year.cov["piece_cell"], weights=length, minlength=roads.ncell) / 1000.0
        km = roads.length / 1000.0
        self.info = dict(worn_km_share=float(km[self.worn].sum() / km.sum()), good_per_km=self.per_km(~self.worn, case["good"]), worn_per_km=self.per_km(self.worn, case["bad"]), pothole_cells=float(1 - self.year.empty / self.year.cell_days))

    def per_km(self, spots, rate):
        s = self.spot
        quiet = ~s.hole[:, spots]
        work = float((np.where(quiet, s.n_pass[:, spots], 0).sum(axis=0) * s.true_rate[spots]).sum())
        return F.ratio(float(s.n_seen[:, spots][quiet].sum()) * rate, work)

    def candidates(self, clip, lowest):
        return X.Candidates(X.map_score(self.spot, clip, self.stock), X.map_level(lowest), self.spot.hole, self.roads.cell, self.roads.ncell)

    def row(self, flags, extra):
        r = self.year.score_flags(flags)
        r = dict({k: r[k] for k in ("false_share", "found_share", "skill", "flagged_share", "fa_cell_days", "detect_route_never")}, **T.late(flags, self.year), **extra)
        r["rule_found"] = length_rule(r["false_share"], self.road_km, self.year.route_cell, self.year.count, self.year.count_cov)
        r["gain"] = r["found_share"] - r["rule_found"]
        r["checks_per_day"] = extra["checks_done"] / C.SIM_DAYS
        return r

    def results(self, wanted):
        for clip in sorted({p[0] for _, _, p in wanted}):
            part = [w for w in wanted if w[2][0] == clip]
            c = self.candidates(clip, min(p[1] for _, _, p in part))
            for name, (kind, share), p in part:
                flags, extra = scan(c, X.map_level(p[1]), CHECKS, kind, share, self.seed)
                yield dict(self.row(flags, extra), setting=name, mistakes=kind, mistake_share=share, param=str(p))


def tune_rows(seed, case, settings, inp, trips):
    check_seeds([seed], "tune")
    grid = T.map_grid()
    mistakes = RANDOM if case["name"] == SAME["name"] else REPEAT
    wanted = [(f"grid{i:03d}", mistakes, p) for i, p in enumerate(grid)]
    w = World(seed, case, inp, trips)
    return pd.DataFrame(w.results(wanted)).assign(case=case["name"], seed=seed, **w.info)


def test_rows(seed, case, settings, inp, trips):
    check_seeds([seed], "test")
    w = World(seed, case, inp, trips)
    wanted = [(name, m, F.parse(p)) for name, p in settings.items() for m in mistakes_of(case["name"])]
    return pd.DataFrame(w.results(wanted)).assign(case=case["name"], seed=seed, **w.info)


def run_file(out, stage, case, seed):
    return Path(out) / "runs" / stage / f"{case}_{seed}.csv"


def _start():
    global _DATA
    _DATA = T.load()


def _job(job):
    stage, seed, case, settings, path, stop_at = job
    if stop_at is not None and time.time() > stop_at:
        return case["name"], seed, None
    t0 = time.time()
    F.save_table((tune_rows if stage == "tune" else test_rows)(seed, case, settings, *_DATA), path)
    return case["name"], seed, time.time() - t0


def run(stage, seeds, cases, out, settings=None, workers=2, stop_at=None):
    check_seeds(seeds, stage)
    (Path(out) / "runs" / stage).mkdir(parents=True, exist_ok=True)
    jobs = [(stage, s, c, settings, str(run_file(out, stage, c["name"], s)), stop_at) for s in seeds for c in cases]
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


def read_runs(out, stage, seeds, cases):
    return pd.concat([F.read_table(run_file(out, stage, c["name"], s)) for c in cases for s in seeds], ignore_index=True)


def curves(table):
    out = table.groupby(["case", "setting", "param", "mistakes", "mistake_share"], as_index=False).agg(seeds=("seed", "nunique"), **{k: (k, "mean") for k in ("false_share", "found_share", "detect_route_never", "rule_found", "gain", "spot_right")})
    if set(out["seeds"]) != {len(C.SIM_SEEDS_TUNE)}:
        raise ValueError("some settings were not run on every tuning seed")
    return out.assign(order=out["setting"].str[4:].astype(int), label="Simulated, tuning seeds")


def locked_setting(path=LOCK63):
    lock = json.loads(Path(path).read_text(encoding="utf-8"))
    return lock["settings"][T.MAIN][T.label(("M3", CHECKS, MISTAKES))]["param"]


def same_as_63(table, path=TUNING63):
    old = F.read_table(path)
    old = old[(old["world"] == T.MAIN) & (old["method"] == "M3") & (old["checks"] == CHECKS) & np.isclose(old["error"], MISTAKES)].set_index("param")
    new = table[table["case"] == SAME["name"]].set_index("param")
    if len(old) != len(new) or set(old.index) != set(new.index):
        raise ValueError("script 63 used another grid")
    return max(float((new[k] - old[k].reindex(new.index)).abs().max()) for k in ("false_share", "found_share", "spot_right"))


def make_lock(curves_path):
    table = F.read_table(curves_path)
    strict = T.pick(table[(table["case"] == MAIN) & (table["mistakes"] == "repeat")])
    if strict["param"] is None:
        raise ValueError("no setting stays inside the budget with repeating mistakes")
    files = H.input_files()[:4] + [H.WARD_TABLE, LOCK63]
    lock = dict(script="67", tuning_seeds=C.SIM_SEEDS_TUNE, test_seeds=TEST_SEEDS, settings=dict(locked=locked_setting(), strict=strict["param"]), strict_on_tuning=strict, headline=dict(case=MAIN, setting="locked", mistakes=RANDOM), cases=CASES, mistakes={c["name"]: mistakes_of(c["name"]) for c in CASES},
                believed=dict(false_per_km=BELIEVED_FA, hit=BELIEVED_HIT), checks=CHECKS, reopen_days=K.REOPEN_DAYS, recheck_days=K.RECHECK_DAYS, budget=C.RATE_BUDGET_MAIN, tolerance=C.RATE_USEFUL_TOL, bar=C.RATE_USEFUL_FOUND, min_gain=MIN_GAIN, useful_rule=USEFUL_RULE, tuning_rule=TUNING_RULE, known_before=KNOWN_BEFORE,
                tuning_sha256=H.fingerprint(curves_path), inputs_sha256=F.hashes(files), code_sha256=F.hashes([C.ROOT / p for p in CODE]))
    return json.loads(json.dumps(lock))


def useful(row):
    base = Q.useful(row["false_share"], row["found_share"], row["skill_low"])
    if math.isnan(row["gain"]) or math.isnan(row["gain_low"]):
        return False
    return bool(base and row["gain"] >= MIN_GAIN - F.TIE and row["gain_low"] > 0)


def result_table(table):
    rows = []
    for c in CASES:
        for setting in ("locked", "strict"):
            for kind, share in mistakes_of(c["name"]):
                g = table[(table["case"] == c["name"]) & (table["setting"] == setting) & (table["mistakes"] == kind) & np.isclose(table["mistake_share"], share)]
                row = dict(case=c["name"], worn=c["worn"], good_per_km=c["good"], worn_per_km=c["bad"], hit=c["hit"], layout=c["mode"], potholes_only_on_worn=c["only_worn"], fixed_share=c["fixed"], setting=setting, mistakes=kind, mistake_share=share, seeds=len(g))
                for k in SHOWN:
                    row[k], row[k + "_low"], row[k + "_high"] = E.mean_ci(g[k].to_numpy(float))
                row["useful"] = useful(row)
                row["fails"] = ", ".join(reasons(row))
                rows.append(row)
    return pd.DataFrame(rows).assign(label="Simulated")


def reasons(row):
    out = []
    if not row["false_share"] <= C.RATE_BUDGET_MAIN * (1 + C.RATE_USEFUL_TOL) + F.TIE:
        out.append("false alarms")
    if not row["found_share"] >= C.RATE_USEFUL_FOUND - F.TIE:
        out.append("found share")
    if not row["skill_low"] > 0:
        out.append("not above random")
    if not (row["gain"] >= MIN_GAIN - F.TIE and row["gain_low"] > 0):
        out.append("gain over road length")
    return out


def answer(results):
    ok = {(r["case"], r["setting"], r["mistakes"]): r["useful"] for r in results.to_dict("records") if math.isclose(r["mistake_share"], MISTAKES)}
    mixed = ("W20", "W50", "W80")
    def part(setting, kind):
        good = [c for c in mixed if ok[c, setting, kind]]
        return "all" if len(good) == 3 else ", ".join(good) if good else "none"
    return dict(headline_useful=ok[MAIN, "locked", "random"], rerun_fairness=not ok[MAIN, "locked", "random"], **{f"{s}_{k}": part(s, k) for s in ("locked", "strict") for k in ("random", "repeat")})

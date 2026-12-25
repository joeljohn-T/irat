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
from . import fairness_run as FR
from . import fairness_stats as FS
from . import hard_misses as H
from . import real_rates as Q
from . import sim_complaints as SC
from . import sim_eval as E
from . import sim_recheck as RC
from . import sim_run as R
from . import spot_test as T
from . import spots as K
from . import spots_fast as X

TEST_SEEDS = tuple(range(301, 321))
SPENT = tuple(range(101, 121)) + tuple(range(201, 301))
SHARES = (0.0, 0.5, 0.97)
MAIN_SHARE = 0.5
METHODS = ("M3", "S2")
MAIN_METHOD = "M3"
CHECKS = 200
ERROR = 0.1
LATE_DAYS = 14
MODES = ("C0", "F0", "F3", "F3_late")
FUSION = dict(F3=0, F3_late=LATE_DAYS)
COUNTS = dict(known="planned: cell flagged", known_strict="on a bus route and cell flagged", known_spot="own spot confirmed")
MAIN_COUNT = "known"
N_WARDS = 198
RESULTS = C.RESULTS / "phase7_64_rerun"
WARDS = C.FAIR_DIR / "wards_35.csv"
HAZARD = C.FAIR_DIR / "hazard_37.csv"
LOCK63 = C.RESULTS / "phase9_63_spot_map" / "lock_63.json"
TUNING63 = C.RESULTS / "phase9_63_spot_map" / "tuning_63.csv"
LOCK39 = C.RESULTS / "phase7_39_test" / "lock_39.json"
CODE = ("irat/fairness_spots.py", "scripts/64_fairness_rerun.py", "irat/fairness_run.py", "irat/fairness_stats.py", "irat/sim_complaints.py", "irat/sim_recheck.py") + T.CODE
WARD_COLUMNS = ("placement", "seed", "share", "method", "mode", "ward_no", "potholes", "known", "known_strict", "known_spot", "potholes_on_route", "checks", "delay_median")
CITY_COLUMNS = ("placement", "seed", "share", "method", "mode", "potholes", "known", "known_strict", "known_spot", "fa_cell_days", "flagged_cell_days", "false_share", "found_share", "checks_done", "delay_median")
RULES = dict(
    known="planned count: C0 = a complaint is filed before the repair; F0 = the cell is flagged on a day the pothole stands; F3 = the cell is flagged by the map or by an open complaint",
    known_strict="F0 = planned count and the pothole lies on a bus route; F3 = the same or its own complaint; C0 = planned count",
    known_spot="F0 = the pothole's own 25 m spot is confirmed on a day it stands; F3 = the same or its own complaint; C0 = planned count",
    fusion="a complaint flags its cell from the day it is filed until the ticket closes, without a photo check; the ticket closes on the repair day (F3) or 14 days later (F3_late)",
    t1="rho of SC/ST share against known share, F0 minus C0, verdicts of script 39",
    t2="rho of known share under C0 against known share under F0, verdicts of script 39",
    holm="Holm over T1 and T2 inside one placement, share, method and count",
    primary="M3, 50% fixed share, planned count; FIRM only if P2 and P1 give the same verdict; everything else is secondary",
    f3="HELPS only if both closings HELP; HARMS if one of them HARMS; otherwise NO HELP; rule and guards of script 39",
    headline="the new numbers are the headline whichever way they fall; script 39 stays beside them",
    weaker="if verdicts differ between M3 and S2 or between fixed shares, the paper says so and claims no more than the weaker one",
    settings="settings tuned at 50% fixed share in script 63, used at every fixed share and on both placements; nothing is tuned here",
    seen_before="before the lock, on tuning seeds 1 to 5 only: city numbers, T2 and the F3 verdicts (F3_late breaks the false alarm guard on both layouts); no link with SC/ST share was seen, the dry run used a shuffled trait; no rule was changed after it",
)


def check_seeds(seeds, stage):
    seeds = set(seeds)
    if stage not in ("trial", "test") or not seeds:
        raise ValueError("unknown stage or no seeds")
    if seeds & set(SPENT):
        raise ValueError("these seeds are spent")
    if not seeds <= set(TEST_SEEDS if stage == "test" else C.SIM_SEEDS_TUNE):
        raise ValueError("these seeds do not belong to this stage")


def settings_from(lock63):
    main = lock63["settings"][T.MAIN]
    out = {m: main[T.label((m, CHECKS, ERROR))]["param"] for m in METHODS}
    if any(v is None for v in out.values()):
        raise ValueError("a method has no setting inside the budget")
    return out


def load():
    inp, trips = T.load()
    tab = pd.read_csv(WARDS).sort_values("ward_no").reset_index(drop=True)
    haz = pd.read_csv(HAZARD).sort_values("ward_no").reset_index(drop=True)
    order, idx = SC.ward_index(tab["ward_no"], inp.pieces)
    if not (np.array_equal(order.to_numpy(), tab["ward_no"]) and np.array_equal(order.to_numpy(), haz["ward_no"])):
        raise ValueError("the ward tables do not hold the same wards")
    return dict(inp=inp, trips=trips, order=order.to_numpy(), ward_of_piece=np.asarray(idx), hazard={p: haz[f"h_{p}"].to_numpy(float) for p in C.FAIR_PLACEMENTS})


class World(T.World):
    def __init__(self, seed, placement, share, inp, trips):
        self.seed, self.name = seed, f"{placement}_fixed{100 * share:.0f}"
        cfg = dict(R.default_cfg(mode=placement, d=C.RATE_PAIRS["main"][0], fa=C.RATE_PAIRS["main"][1]), gps_sd=C.SIM_GPS_SD_M)
        self.year = Q.RealYear(seed, cfg, inp, share)
        truth, d_each = T.truth_of(seed, cfg, inp, self.year.cov)
        if not (np.array_equal(truth["appear_day"], self.year.appear) and np.array_equal(truth["repair_day"], self.year.repair)):
            raise ValueError("the potholes differ from script 61")
        self.piece = truth["piece_idx"].to_numpy()
        self.roads = K.Roads(inp, self.year.cov, trips)
        self.spot = K.SpotYear(seed, share, cfg, inp, self.roads, self.year, truth, d_each)
        if self.spot.lost >= 0.05:
            raise ValueError("too many bus km have no road piece")
        self.stock = inp.standing / self.roads.km_all
        self.light = X.Light(self.year)


@njit(cache=True)
def _confirmed(start, spot, value, real, level, n, draws, per_day, error, reopen, recheck):
    days = len(start) - 1
    proven = np.zeros((days, n), np.bool_)
    asked = np.zeros(n, np.int64)
    open_again, next_check, waiting = np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32)
    last = np.full(n, -2, np.int32)
    confirmed = np.zeros(n, np.bool_)
    able, high = np.empty(n + 1, np.int64), np.empty(n + 1, np.int64)
    used = 0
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
                says = real[k] != (draws[used] < error)
                used += 1
                asked[i] += 1
                confirmed[i] = says
                if says:
                    next_check[i] = t + recheck
                else:
                    open_again[i] = t + reopen
        for k in high[:size]:
            proven[t, spot[k]] = confirmed[spot[k]]
    return proven, asked


def confirmed_spots(c, level, per_day, error, seed, reopen=K.REOPEN_DAYS, recheck=K.RECHECK_DAYS):
    draws = np.random.default_rng([seed, K.STREAM, 1]).random(max(per_day * (len(c.start) - 1), 1))
    return _confirmed(c.start, c.spot, c.value, c.real, np.float32(level), c.n, draws, per_day, error, reopen, recheck)


@njit(cache=True)
def _on_while(flags, spot, appear, stop):
    out = np.zeros(len(spot), np.bool_)
    for k in range(len(spot)):
        if spot[k] >= 0:
            for t in range(appear[k], stop[k]):
                if flags[t, spot[k]]:
                    out[k] = True
                    break
    return out


def spot_known(proven, spot, appear, repair):
    stop = np.minimum(np.asarray(repair, np.int64), len(proven))
    return _on_while(proven, np.asarray(spot, np.int64), np.asarray(appear, np.int64), stop)


def tickets(cday, repair, cell_idx, days, ncell, late):
    if late < 0:
        raise ValueError("a ticket cannot close before the repair")
    return RC.open_complaints(cday, np.asarray(repair) + int(late), cell_idx, days, ncell) > 0


def by_ward(ward, n_wards, **masks):
    return {k: np.bincount(ward[m], minlength=n_wards) for k, m in masks.items()}


def delay_by_ward(delay, known, ward, n_wards):
    out = np.full(n_wards, np.nan)
    if known.any():
        s = pd.Series(delay[known]).groupby(ward[known]).median()
        out[s.index.to_numpy()] = s.to_numpy()
    return out


def rows_of(head, order, ward, on_route, counts, delay, checks, city):
    n = len(order)
    known = counts["known"]
    got = by_ward(ward, n, potholes=np.ones(len(ward), bool), potholes_on_route=on_route, **counts)
    w = pd.DataFrame(dict(got, ward_no=order, checks=checks, delay_median=delay_by_ward(delay, known, ward, n))).assign(**head)
    c = dict(head, potholes=len(ward), **{k: int(v.sum()) for k, v in counts.items()}, delay_median=float(np.median(delay[known])) if known.any() else math.nan, **city)
    return w[list(WARD_COLUMNS)], c


def run_world(seed, placement, share, settings, data):
    w = World(seed, placement, share, data["inp"], data["trips"])
    y, order = w.year, data["order"]
    n, ncell = len(order), len(y.route_cell)
    ward = data["ward_of_piece"][w.piece]
    spot = w.roads.of_piece[w.piece]
    ward_of_spot = data["ward_of_piece"][w.roads.of_piece >= 0]
    cday = SC.complaint_days(seed, y.appear, y.repair, ward, data["hazard"][placement])
    filed = cday >= 0
    wards, cities = [], []

    def add(method, mode, counts, delay, checks, flags, done):
        head = dict(placement=placement, seed=seed, share=share, method=method, mode=mode)
        city = dict(fa_cell_days=0, flagged_cell_days=0, false_share=math.nan, found_share=math.nan, checks_done=done)
        if flags is not None:
            s = w.light.score(flags)
            city.update(fa_cell_days=int((flags & (y.count == 0)).sum()), flagged_cell_days=int(flags.sum()), false_share=s["false_share"], found_share=s["found_share"])
        a, b = rows_of(head, order, ward, y.on_route, counts, delay, checks, city)
        wards.append(a)
        cities.append(b)

    add("none", "C0", dict(known=filed, known_strict=filed, known_spot=filed), np.where(filed, cday - y.appear, -1), np.zeros(n, np.int64), None, 0)
    for method in METHODS:
        p = F.parse(settings[method])
        source, level = (p[0], X.map_level(p[1])) if method[0] == "M" else (tuple(p[:2]), X.share_level(p[2]))
        c = w.candidates(method, source, level)
        _, sure, log, _ = X.scan(c, level, CHECKS, ERROR, seed)
        proven, asked = confirmed_spots(c, level, CHECKS, ERROR, seed)
        if not np.array_equal(w.spot.cells(proven), sure) or int(asked.sum()) != log["checks_done"]:
            raise ValueError("the spots and the cells of the same checks differ")
        checks = np.bincount(ward_of_spot, weights=asked, minlength=n).astype(np.int64)
        base = sure & y.route_cell[None, :]
        own = spot_known(proven, spot, y.appear, y.repair)
        for mode in MODES[1:]:
            flags = base if mode == "F0" else base | tickets(cday, y.repair, y.cell_idx, C.SIM_DAYS, ncell, FUSION[mode])
            known, delay = RC.known_delay(flags, y.appear, y.repair, y.cell_idx)
            also = np.zeros(len(ward), bool) if mode == "F0" else filed
            add(method, mode, dict(known=known, known_strict=(known & y.on_route) | also, known_spot=own | also), delay, checks, flags, log["checks_done"])
    return pd.concat(wards, ignore_index=True), pd.DataFrame(cities)[list(CITY_COLUMNS)]


def run_files(out, stage, seed, placement, share):
    stem = f"{placement}_fixed{100 * share:.0f}_{seed}.csv"
    folder = Path(out) / "runs" / stage
    return folder / f"ward_{stem}", folder / f"city_{stem}"


def _start():
    global _DATA
    _DATA = load()


def _job(job):
    stage, seed, placement, share, settings, out = job
    t0 = time.time()
    wards, city = run_world(seed, placement, share, settings, _DATA)
    a, b = run_files(out, stage, seed, placement, share)
    F.save_table(wards, a)
    F.save_table(city, b)
    return placement, share, seed, time.time() - t0


def run(stage, seeds, settings, out, workers=2, placements=C.FAIR_PLACEMENTS, shares=SHARES):
    check_seeds(seeds, stage)
    (Path(out) / "runs" / stage).mkdir(parents=True, exist_ok=True)
    jobs = [(stage, s, p, x, settings, str(out)) for s in seeds for p in placements for x in shares]
    left = [j for j in jobs if not all(f.exists() for f in run_files(out, stage, *j[1:4]))]
    print(f"{len(jobs) - len(left)} of {len(jobs)} runs already saved", flush=True)
    took = []
    if left:
        with mp.get_context("spawn").Pool(max(1, min(workers, len(left))), initializer=_start) as pool:
            for i, (p, x, s, t) in enumerate(pool.imap_unordered(_job, left, chunksize=1), 1):
                took.append(t)
                print(f"  {p} {x:.0%} fixed seed {s}: {t:.0f} s, {len(left) - i} left", flush=True)
    return took


def read_runs(out, stage, seeds, placements=C.FAIR_PLACEMENTS, shares=SHARES):
    files = [run_files(out, stage, s, p, x) for s in seeds for p in placements for x in shares]
    return tuple(pd.concat([F.read_table(f[i]) for f in files], ignore_index=True) for i in (0, 1))


def select(table, placement, share, method):
    t = table[(table["placement"] == placement) & np.isclose(table["share"], share)]
    return t[(t["mode"] == "C0") | (t["method"] == method)]


def totals(ward_df, ward_ids, count):
    g = ward_df.groupby(["mode", "ward_no"])[["potholes", count]].sum()
    out = {m: (s["potholes"].to_numpy(float), s[count].to_numpy(float)) for m in ward_df["mode"].unique() for s in [g.loc[m].reindex(list(ward_ids)).fillna(0.0)]}
    for m, (pot, _) in out.items():
        if not np.array_equal(pot, out["C0"][0]):
            raise ValueError("potholes per ward differ between modes")
    return out


def analyse(ward_df, city_df, ward_ids, trait, group, count=MAIN_COUNT, fixes=("F3", "F3_late")):
    ward_ids = np.asarray(ward_ids)
    tot = totals(ward_df, ward_ids, count)
    pot = tot["C0"][0]
    x_all = FR.orientation(C.FAIR_PRIMARY_TRAIT) * np.asarray(trait, float)
    use = (pot > 0) & np.isfinite(x_all)
    if use.sum() < 10:
        raise ValueError("too few wards with potholes")
    conf = C.EVAL_CONF
    idx = FS.boot_indices(int(use.sum()), C.BOOTSTRAP_N, C.FAIR_BOOT_SEED)
    share = {m: FR.known_share(pot[use], v[1][use]) for m, v in tot.items()}
    rho = {m: FR.rho_boots(x_all[use], s, idx) for m, s in share.items()}
    one = {m: FR.summarise(*r, conf) for m, r in rho.items()}
    diff = FR.paired(*rho["C0"], *rho["F0"], conf)
    t1 = dict(c0=one["C0"], f0=one["F0"], diff=diff, verdict=FR.demographic_verdict(*[(d["lo"], d["hi"]) for d in (one["C0"], one["F0"], diff)]))
    t2 = FR.summarise(*FR.rho_boots(share["C0"], share["F0"], idx), conf)
    t2["verdict"] = FR.overlap_verdict(t2["lo"], t2["hi"])
    t1["holm_p"], t2["holm_p"] = (float(p) for p in FS.holm([diff["p"], t2["p"]]))
    inside = np.isin(ward_ids, np.asarray(group)) & (pot > 0)
    gidx = FS.boot_indices(int(inside.sum()), C.BOOTSTRAP_N, C.FAIR_BOOT_SEED)
    low = {m: (FR.pooled_share(pot[inside], v[1][inside]), FR.group_share_boots(pot[inside], v[1][inside], gidx)) for m, v in tot.items()}
    city = {m: FR.pooled_share(pot, v[1]) for m, v in tot.items()}
    fa = city_df.groupby("mode")["fa_cell_days"].mean()
    out = {}
    for m in fixes:
        cover = FR.paired(*low["F0"], *low[m], conf)
        targets = [(cover["lo"], cover["hi"])]
        if one["F0"]["hi"] < 0:
            r = FR.paired(*rho["F0"], *rho[m], conf)
            targets.append((r["lo"], r["hi"]))
        change = FR.relative_change(float(fa[m]), float(fa["F0"]))
        verdict, why = FR.fix_verdict(targets, city[m] - city["F0"], change, C.FAIR_FIX_KNOWN_GUARD, C.FAIR_FIX_FA_GUARD)
        out[m] = dict(verdict=verdict, why=why, coverage=cover, known_diff=city[m] - city["F0"], fa_change=change)
    return dict(n_wards=int(use.sum()), t1=t1, t2=t2, rho=one, city=city, group={m: v[0] for m, v in low.items()}, fixes=out)


def both_closings(verdicts):
    v = list(verdicts)
    if not v or "UNDEFINED" in v:
        return "UNDEFINED"
    return "HARMS" if "HARMS" in v else "HELPS" if set(v) == {"HELPS"} else "NO HELP"


def checks_link(ward_df, tab, km_column):
    f0 = ward_df[ward_df["mode"] == "F0"].groupby("ward_no")["checks"].mean().reindex(tab["ward_no"]).to_numpy(float)
    km = tab[km_column].to_numpy(float)
    ok = (km > 0) & np.isfinite(f0)
    rate = f0[ok] / km[ok]
    x = FR.orientation(C.FAIR_PRIMARY_TRAIT) * tab[C.FAIR_PRIMARY_TRAIT].to_numpy(float)[ok]
    return dict(FR.summarise(*FR.rho_boots(x, rate, FS.boot_indices(int(ok.sum()), C.BOOTSTRAP_N, C.FAIR_BOOT_SEED)), C.EVAL_CONF), wards=int(ok.sum()), per_km_year=float(f0[ok].sum() / km[ok].sum()))


def cases():
    return [(p, s, m, k) for p in C.FAIR_PLACEMENTS for s in SHARES for m in METHODS for k in COUNTS]


def test_table(results):
    rows = []
    for (p, s, m, k), r in results.items():
        head = dict(placement=p, fixed_share=s, method=m, count=k, primary=(s, m, k) == (MAIN_SHARE, MAIN_METHOD, MAIN_COUNT))
        for name, d, v, h in (("T1 rho C0", r["t1"]["c0"], "", math.nan), ("T1 rho F0", r["t1"]["f0"], "", math.nan), ("T1 F0 minus C0", r["t1"]["diff"], r["t1"]["verdict"], r["t1"]["holm_p"]), ("T2 rho C0 vs F0", r["t2"], r["t2"]["verdict"], r["t2"]["holm_p"])):
            rows.append(dict(head, test=name, est=d["est"], lo=d["lo"], hi=d["hi"], p=d["p"], holm_p=h, verdict=v or FR.label(d["lo"], d["hi"])))
        for mode, f in r["fixes"].items():
            c = f["coverage"]
            rows.append(dict(head, test=f"{mode} against F0", est=c["est"], lo=c["lo"], hi=c["hi"], p=c["p"], holm_p=math.nan, verdict=f["verdict"], why="; ".join(f["why"]), known_diff=f["known_diff"], fa_change=f["fa_change"]))
    return pd.DataFrame(rows).assign(label="Simulated")


def city_table(city):
    keys = ["placement", "share", "method", "mode"]
    g = city.groupby(keys, as_index=False).agg(seeds=("seed", "nunique"), **{k: (k, "sum") for k in ("potholes",) + tuple(COUNTS)}, **{k: (k, "mean") for k in ("fa_cell_days", "flagged_cell_days", "false_share", "found_share", "checks_done", "delay_median")})
    for k in COUNTS:
        g[k] = g[k] / g["potholes"]
    g["precision"] = [FR.precision(a, b) for a, b in zip(g["fa_cell_days"], g["flagged_cell_days"])]
    return g.assign(label="Simulated")


def bottom_group(tab):
    group = FR.bottom_wards(tab["ward_no"], tab[C.FAIR_COVERAGE_MEASURE], C.FAIR_QUANTILES)
    if group != json.loads(LOCK39.read_text())["bottom_fifth_wards"]:
        raise ValueError("the bottom fifth of wards differs from script 39")
    return group


def make_lock():
    lock63 = json.loads(LOCK63.read_text(encoding="utf-8"))
    now = F.hashes([C.ROOT / p for p in T.CODE])
    changed = [p for p in T.CODE if now[p] != lock63["code_sha256"][p]]
    if changed:
        raise ValueError("code differs from script 63's lock: " + ", ".join(changed))
    files = H.input_files()[:4] + [H.WARD_TABLE, WARDS, HAZARD, LOCK63]
    sums = F.hashes(files)
    if any(sums[p] != h for p, h in lock63["inputs_sha256"].items() if p in sums):
        raise ValueError("an input differs from script 63's lock")
    tab = pd.read_csv(WARDS).sort_values("ward_no")
    lock = dict(script="64", test_seeds=TEST_SEEDS, placements=C.FAIR_PLACEMENTS, shares=SHARES, main_share=MAIN_SHARE, methods=METHODS, main_method=MAIN_METHOD, modes=MODES, counts=COUNTS, main_count=MAIN_COUNT, settings=settings_from(lock63), checks=CHECKS, error=ERROR, late_days=LATE_DAYS,
                reopen_days=K.REOPEN_DAYS, recheck_days=K.RECHECK_DAYS, rate_pair=C.RATE_PAIRS["main"], hidden=C.RATE_HIDDEN, fixed_p=C.RATE_FIXED_P, trait=C.FAIR_PRIMARY_TRAIT, bootstrap_n=C.BOOTSTRAP_N, boot_seed=C.FAIR_BOOT_SEED, confidence=C.EVAL_CONF,
                known_guard=C.FAIR_FIX_KNOWN_GUARD, fa_guard=C.FAIR_FIX_FA_GUARD, bottom_fifth_wards=bottom_group(tab), rules=RULES, inputs_sha256=sums, code_sha256=F.hashes([C.ROOT / p for p in CODE]))
    return json.loads(json.dumps(lock))

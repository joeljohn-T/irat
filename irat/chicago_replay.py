import copy
import json
import multiprocessing as mp
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from . import chicago_bus as B
from . import chicago_truth as CT
from . import config as C
from . import fair_baselines as F
from . import hard_misses as H
from . import real_rates as Q
from . import sim_eval as E
from . import sim_map as M
from . import sim_passes as P
from . import sim_run as R
from . import spot_test as T
from . import spots as K
from . import spots_fast as X

TUNE_YEAR = 2021
TEST_YEARS = (2022, 2023, 2024)
TEST_SEEDS = tuple(range(281, 301))
SPENT = T.SPENT + tuple(K.TEST_SEEDS)
CAPS = dict(cap_180=180, as_recorded=None, cap_90=90, cap_30=30)
MAIN_READING = "cap_180"
DECIDING = ("cap_180", "as_recorded")
FIXED = (0.0, 0.5, 0.97)
CHECKS = (50, 100, 200)
MAIN_CHECKS = 100
MAIN_ERROR = 0.1
SAME_EFFORT = {50: 100, 100: 200, 200: 400}
CAMERAS = (1, 3, 10)
BATCH_CAP = 30
BLOCK_RES = 6
BOOT_DRAWS = 1000
BOOT_SEED = 57
RESULTS = C.RESULTS / "phase9_57_chicago_replay"
LOCK_63 = K.RESULTS / "lock_63.json"

PAIRS = tuple((k, e) for k in CHECKS for e in K.CHECK_ERRORS)
VARIANTS = (("M0", 0, 0.0), ("M1", 0, 0.0), ("S1", 0, 0.0)) + tuple((m, k, e) for k, e in PAIRS for m in ("M2", "M3", "S2", "S2b"))
HEAD, RIVAL = ("M3", MAIN_CHECKS, MAIN_ERROR), ("S2", MAIN_CHECKS, MAIN_ERROR)
PARTS = ("false", "empty", "missed", "seeable", "late_never", "late_all", "kept_never", "kept_all")
RATIOS = dict(false_share=("false", "empty"), unflagged_share=("missed", "seeable"), detect_route_never=("late_never", "late_all"), repair_never=("kept_never", "kept_all"))
CODE = ("irat/chicago_replay.py", "irat/chicago_truth.py", "irat/chicago_bus.py") + T.CODE
TUNING_RULE = T.TUNING_RULE.replace("per fixed share", "on 2021 only, per reading of the repair dates, fixed share and camera rate")
CLAIM_RULE = ("'M3 works on real Chicago records' may be said only if M3 with 100 checks a day and 10% wrong checks at 50% fixed share is useful in 2022, 2023 and 2024, both with cap_180 and as_recorded. Useful: " + Q.USEFUL_RULE
              + ". The lower end of found minus false is the lower of the interval over the repeats and the block bootstrap")
COMPARE_RULE = "M3 against S2 with the same checks: " + F.VERDICT_RULE.split(" Strict column")[0] + ". Each interval is the wider of the one over the repeats and the block bootstrap. 'The map helps beyond the checks' may be said only after WIN in all three years and both readings"


def world(reading, share, passes=C.CHICAGO_BUS_PASSES, extra=""):
    base = f"{reading}_fixed{100 * share:.0f}" + ("" if passes == C.CHICAGO_BUS_PASSES else f"_cam{passes}")
    return dict(name=base + (f"_{extra}" if extra else ""), reading=reading, share=share, passes=passes, extra=extra, tuned=base)


MAIN_WORLD = world(MAIN_READING, K.MAIN_FIXED)["name"]
DECIDING_WORLDS = tuple(world(r, s) for r in DECIDING for s in FIXED)
TUNE_WORLDS = DECIDING_WORLDS + tuple(world(r, K.MAIN_FIXED) for r in ("cap_90", "cap_30")) + tuple(world(MAIN_READING, K.MAIN_FIXED, n) for n in CAMERAS)
TEST_WORLDS = TUNE_WORLDS + tuple(world(MAIN_READING, K.MAIN_FIXED, extra=x) for x in ("batch", "tie"))


def variants_of(w):
    full = w["name"] in {x["name"] for x in DECIDING_WORLDS}
    return VARIANTS if full else tuple(v for v in VARIANTS if v[1:] in ((0, 0.0), (MAIN_CHECKS, MAIN_ERROR)))


def check_seeds(seeds, years, stage):
    seeds, years = set(seeds), set(years)
    if stage not in ("tune", "test") or not seeds or not years:
        raise ValueError("unknown stage, no seeds or no years")
    if seeds & set(SPENT):
        raise ValueError("these seeds are spent")
    if not seeds <= set(TEST_SEEDS if stage == "test" else C.SIM_SEEDS_TUNE):
        raise ValueError("these seeds do not belong to this stage")
    if not years <= (set(TEST_YEARS) if stage == "test" else {TUNE_YEAR}):
        raise ValueError("these years do not belong to this stage")


@contextmanager
def calendar(year):
    old = C.SIM_START_DATE, C.SIM_DAYS
    C.SIM_START_DATE, C.SIM_DAYS = f"{year}-01-01", CT.year_days(year)
    try:
        yield
    finally:
        C.SIM_START_DATE, C.SIM_DAYS = old


class City:
    def __init__(self):
        self.pieces = pd.read_csv(C.PROCESSED / "chicago" / "road_pieces_chicago.csv.gz")
        self.table = CT.load_truth()
        self.cov = B.load_coverage(self.pieces)
        t = pd.read_csv(C.CHICAGO_BUS_DIR / "piece_trips.csv.gz")
        if not (t["piece_id"].to_numpy() == self.pieces["piece_id"].to_numpy()).all():
            raise ValueError("the road pieces and the trips are in a different order")
        if not (self.pieces["piece_id"].to_numpy()[self.table["piece_idx"].to_numpy()] == self.table["piece_id"].to_numpy()).all():
            raise ValueError("the potholes point at other road pieces")
        self.roads = K.Roads(self, self.cov, t[["T_wd", "T_sat", "T_sun"]].to_numpy(float))
        first = self.truth(TUNE_YEAR, MAIN_READING)
        days = CT.year_days(TUNE_YEAR)
        self.stock = float((np.minimum(first["repair_day"], days) - first["appear_day"]).sum() / days / self.roads.km_all)
        self._moved = None

    def moved(self):
        if self._moved is None:
            piece = self.table["piece_idx"].to_numpy().copy()
            main = self.pieces["feature_class"].isin(CT.MAIN_ROADS).to_numpy()
            tie = self.table["road_tie"].to_numpy(bool)
            for now, other in ((True, False), (False, True)):
                rows = np.flatnonzero(tie & (main[piece] == now) & (piece == self.table["piece_idx"].to_numpy()))
                pool = np.flatnonzero(main == other)
                near, _ = CT.nearest_piece(self.table["lat"].to_numpy()[rows], self.table["lon"].to_numpy()[rows], self.pieces["lat"].to_numpy()[pool], self.pieces["lon"].to_numpy()[pool])
                piece[rows] = pool[near]
            self._moved = self.table.assign(piece_idx=piece)
        return self._moved

    def truth(self, year, reading, extra=""):
        table = self.moved() if extra == "tie" else self.table
        repair = CT.capped_date(table["created_date"], table["closed_date"], CAPS[reading])
        if extra == "batch":
            short = CT.capped_date(table["created_date"], table["closed_date"], BATCH_CAP)
            repair = repair.where(~table["batch_closing"].to_numpy(bool), short)
        return CT.year_truth(table, year, repair=repair)


class ReplayYear(Q.RealYear):
    def __init__(self, seed, cfg, city, year, truth, share):
        self.seed, self.cfg, self.cov, self.centres = seed, cfg, city.cov, None
        days = CT.year_days(year)
        extra = Q.RealRoads(share)
        ps = P.simulate_passes(seed, truth, self.cov, share=cfg["share"], d=cfg["d"], fa_per_km=cfg["fa"], repeat_share=0.0, repeat_p=0.0, start_date=f"{year}-01-01", days=days, **extra(seed, truth, self.cov, cfg))
        self.n_pass, self.n_seen, self.n_events = ps["n_pass"], ps["n_seen"], ps["n_events"]
        self.route_cell = rc = self.cov["N"].sum(axis=0) > 0
        piece = truth["piece_idx"].to_numpy()
        self.appear, self.repair = truth["appear_day"].to_numpy(), truth["repair_day"].to_numpy()
        self.cell_idx = self.cov["piece_cell"][piece]
        self.on_route = on = self.cov["f"][piece].max(axis=1) > 0
        self.count = M.cell_counts(self.appear, self.repair, self.cell_idx, days, len(rc))
        self.count_cov = M.cell_counts(self.appear[on], self.repair[on], self.cell_idx[on], days, len(rc))
        self.digest = F.digest(piece, self.appear, self.repair, self.n_pass, self.n_seen, self.n_events)
        self.cell_days, self.empty = days * int(rc.sum()), int((self.count[:, rc] == 0).sum())
        self.info, self._maps, self._post, self._score, self._window, self._events = dict(extra.info), {}, None, {}, {}, None


class Place(T.World):
    def __init__(self, seed, year, w, city):
        self.seed, self.name = seed, w["name"]
        cfg = R.default_cfg(d=C.RATE_PAIRS["main"][0], fa=C.RATE_PAIRS["main"][1], share=B.equipped_share(w["passes"]))
        truth = city.truth(year, w["reading"], w["extra"])
        with calendar(year):
            self.year = ReplayYear(seed, cfg, city, year, truth, w["share"])
            d_each = H.HiddenPotholes(C.RATE_HIDDEN)(seed, truth, city.cov, cfg)["d_each"]
            self.spot = K.SpotYear(seed, w["share"], cfg, city, city.roads, self.year, truth, d_each)
        if self.spot.lost >= 0.05:
            raise ValueError("too many bus km have no road piece")
        self.roads, self.stock, self.light = city.roads, city.stock, X.Light(self.year)
        quiet = ~self.spot.hole
        work = (np.where(quiet, self.spot.n_pass, 0).sum(axis=0) * self.spot.rate).sum()
        self.info = dict(year=year, false_per_km=float(self.spot.n_seen[quiet].sum() / work * cfg["fa"]), look_alikes=self.spot.fixed_total, potholes=len(truth), potholes_on_route=int(self.year.on_route.sum()),
                         full_share=1.0 - self.year.empty / self.year.cell_days, year_sha=self.year.digest)

    def believing(self, belief):
        out, spot = copy.copy(self), copy.copy(self.spot)
        spot.cfg = dict(spot.cfg, d=belief.get("map_d", spot.cfg["d"]))
        spot.rate = spot.rate * belief.get("map_fa", spot.cfg["fa"]) / spot.cfg["fa"]
        out.spot = spot
        return out


def tune_rows(seed, w, city):
    check_seeds([seed], [TUNE_YEAR], "tune")
    p, rows = Place(seed, TUNE_YEAR, w, city), []
    for i, theta in enumerate(T.grid_of("M0")):
        r = p.year.line("map_fixed", theta)
        rows.append(dict({k: r[k] for k in T.LIGHT}, method="M0", checks=0, error=0.0, param=str(theta), order=i))
    order = {(m, str(q)): i for m in T.NAMES for i, q in enumerate(T.grid_of(m))}
    for (m, k, e, q), flags, extra in p.results([(m, k, e, q) for m, k, e in variants_of(w) if m != "M0" for q in T.grid_of(m)]):
        rows.append(dict(p.light.score(flags), method=m, checks=k, error=e, param=str(q), order=order[m, str(q)], spot_found=extra["spot_found"], spot_right=extra["spot_right"], checks_done=extra["checks_done"]))
    return pd.DataFrame(rows).assign(world=w["name"], seed=seed, **p.info)


def pick_all(curves):
    out = {}
    for w in TUNE_WORLDS:
        part = curves[curves["world"] == w["name"]]
        out[w["name"]] = {T.label(v): T.pick(part[(part["method"] == v[0]) & (part["checks"] == v[1]) & np.isclose(part["error"], v[2])]) for v in variants_of(w)}
    return out


def carried_over(path=LOCK_63):
    old = json.loads(Path(path).read_text(encoding="utf-8"))["settings"][T.MAIN]
    return {T.label(v): dict(param=old[T.label((v[0], SAME_EFFORT.get(v[1], 0), v[2]))]["param"]) for v in VARIANTS}


def sources(w):
    out = [("own", w["tuned"], None)]
    if w["name"] in {x["name"] for x in DECIDING_WORLDS}:
        if w["share"] != K.MAIN_FIXED:
            out.append(("set_at_fixed50", world(w["reading"], K.MAIN_FIXED)["name"], None))
        out.append(("bengaluru", "bengaluru", None))
    if w["name"] == MAIN_WORLD:
        out += [(f"believes_{k}", w["tuned"], b) for k, b in C.RATE_BELIEFS.items()]
    return out


def used(w, settings):
    return [(tag, v, F.parse(settings[key][T.label(v)]["param"]), belief) for tag, key, belief in sources(w) for v in variants_of(w)
            if settings[key][T.label(v)]["param"] is not None and (belief is None or v[0] in ("M1", "M2", "M3"))]


def cell_parts(flags, y):
    days, ncell = flags.shape
    f = flags & y.route_cell[None, :]
    empty, see = (y.count == 0) & y.route_cell, (y.count_cov > 0) & y.route_cell
    ahead = M.next_true(f)
    new = (y.appear >= 1) & y.on_route
    first = ahead[np.minimum(y.appear[new], days - 1), y.cell_idx[new]]
    never = first >= np.minimum(y.repair[new], days)
    t, c = np.nonzero((y.count[1:] == 0) & (y.count[:-1] > 0) & f[:-1])
    clear, refill = M.next_true(~f)[t + 1, c], M.next_true(y.count > 0)[t + 1, c]
    kept = ~((clear < refill) & (clear < M.BIG))
    where = y.cell_idx[new]
    return np.stack([(f & empty).sum(axis=0), empty.sum(axis=0), (see & ~f).sum(axis=0), see.sum(axis=0), np.bincount(where[never], minlength=ncell), np.bincount(where, minlength=ncell),
                     np.bincount(c[kept], minlength=ncell), np.bincount(c, minlength=ncell)]).astype(np.int32)


def test_rows(seed, year, w, settings, city):
    check_seeds([seed], [year], "test")
    p, use, done, parts = Place(seed, year, w, city), used(w, settings), {}, {}

    def keep(key, v, flags, extra):
        done[key] = dict(p.year.score_flags(flags), **extra)
        if v in (HEAD, RIVAL):
            parts[key] = cell_parts(flags, p.year)

    for belief in [None] + [b for _, _, b in sources(w) if b is not None]:
        name = json.dumps(belief, sort_keys=True)
        wanted = []
        for _, v, q, b in use:
            if b != belief or (v, q) in [(x[:3], x[3]) for x in wanted]:
                continue
            if v[0] == "M0":
                keep((name, v, q), v, M.map_flags(p.year.posterior_of("map_fixed", {}), q, p.year.route_cell), {})
            else:
                wanted.append((*v, q))
        for (m, k, e, q), flags, extra in (p if belief is None else p.believing(belief)).results(wanted):
            keep((name, (m, k, e), q), (m, k, e), flags, dict(extra, checks_per_day=extra["checks_done"] / len(flags)))
    rows, saved = [], {}
    for tag, v, q, b in use:
        key = json.dumps(b, sort_keys=True), v, q
        rows.append(dict(done[key], source=tag, method=v[0], checks=v[1], error=v[2], param=str(q)))
        if key in parts:
            saved[f"{tag}|{v[0]}"] = parts[key]
    everything = p.year.score_flags(np.repeat(p.year.route_cell[None, :], len(p.year.count), axis=0))
    rows.append(dict(everything, source="own", method="flag_all", checks=0, error=0.0, param="-"))
    return pd.DataFrame(rows).assign(world=w["name"], seed=seed, **p.info), saved


def run_file(out, stage, name, year, seed):
    return Path(out) / "runs" / stage / f"{name}_{year}_{seed}.csv"


def _start():
    global _CITY
    _CITY = City()


def _job(job):
    stage, seed, year, w, settings, path, stop_at = job
    if stop_at is not None and time.time() > stop_at:
        return w["name"], year, seed, None
    t0 = time.time()
    if stage == "tune":
        rows = tune_rows(seed, w, _CITY)
    else:
        rows, saved = test_rows(seed, year, w, settings, _CITY)
        np.savez_compressed(Path(path).with_suffix(".npz"), **saved)
    F.save_table(rows, path)
    return w["name"], year, seed, time.time() - t0


def run(stage, out, settings=None, workers=2, stop_at=None):
    seeds, years, worlds = (C.SIM_SEEDS_TUNE, (TUNE_YEAR,), TUNE_WORLDS) if stage == "tune" else (TEST_SEEDS, TEST_YEARS, TEST_WORLDS)
    check_seeds(seeds, years, stage)
    (Path(out) / "runs" / stage).mkdir(parents=True, exist_ok=True)
    jobs = [(stage, s, y, w, settings, str(run_file(out, stage, w["name"], y, s)), stop_at) for s in seeds for y in years for w in worlds]
    left = [j for j in jobs if not Path(j[5]).exists()]
    n, total = len(left), len(jobs)
    print(f"{total - n} of {total} runs already saved", flush=True)
    if left:
        with mp.get_context("spawn").Pool(max(1, min(workers, n)), initializer=_start) as pool:
            for name, year, seed, took in pool.imap_unordered(_job, left, chunksize=1):
                if took is not None:
                    n -= 1
                    print(f"  {name} {year} seed {seed}: {took:.0f} s, {n} of {total} left", flush=True)
    return n


def read_runs(out, stage):
    seeds, years, worlds = (C.SIM_SEEDS_TUNE, (TUNE_YEAR,), TUNE_WORLDS) if stage == "tune" else (TEST_SEEDS, TEST_YEARS, TEST_WORLDS)
    return pd.concat([F.read_table(run_file(out, stage, w["name"], y, s)) for w in worlds for y in years for s in seeds], ignore_index=True)


def input_files():
    d, b = C.PROCESSED / "chicago", C.CHICAGO_BUS_DIR
    return [C.CHICAGO_TRUTH_FILE, d / "road_pieces_chicago.csv.gz", b / "piece_trips.csv.gz", b / f"cover_cells_res{C.H3_RESOLUTION}.csv.gz", b / f"jitter_res{C.H3_RESOLUTION}_sd{C.SIM_GPS_SD_M:g}.csv.gz", LOCK_63]


def make_lock(curves_path):
    settings = dict(pick_all(F.read_table(curves_path)), bengaluru=carried_over())
    lock = dict(script="57", tuning_year=TUNE_YEAR, tuning_seeds=C.SIM_SEEDS_TUNE, test_years=TEST_YEARS, test_seeds=TEST_SEEDS, settings=settings, worlds=TEST_WORLDS, headline=T.label(HEAD), rival=T.label(RIVAL), caps=CAPS, batch_cap=BATCH_CAP,
                rate_pair=C.RATE_PAIRS["main"], beliefs=C.RATE_BELIEFS, hidden=C.RATE_HIDDEN, fixed_p=C.RATE_FIXED_P, budget=C.RATE_BUDGET_MAIN, bar=C.RATE_USEFUL_FOUND, reopen_days=K.REOPEN_DAYS, recheck_days=K.RECHECK_DAYS, tuning_rule=TUNING_RULE,
                claim_rule=CLAIM_RULE, compare_rule=COMPARE_RULE, margins=C.FAIR_MARGINS, block_res=BLOCK_RES, boot_draws=BOOT_DRAWS, boot_seed=BOOT_SEED, grid={m: [str(p) for p in T.grid_of(m)] for m in T.NAMES},
                tuning_sha256=H.fingerprint(curves_path), inputs_sha256=F.hashes(input_files()), code_sha256=F.hashes([C.ROOT / p for p in CODE]))
    return json.loads(json.dumps(lock))


def held_share(city, truth, days):
    rc = city.cov["N"].sum(axis=0) > 0
    count = M.cell_counts(truth["appear_day"].to_numpy(), truth["repair_day"].to_numpy(), city.cov["piece_cell"][truth["piece_idx"].to_numpy()], days, len(rc))
    return float((count[:, rc] > 0).mean())


def same_as_script_56(city):
    old = pd.read_csv(C.CHICAGO_BUS_RESULTS / "truth_on_routes_56.csv")
    rows = []
    for r in old.to_dict("records"):
        here = held_share(city, city.truth(r["year"], r["case"]), CT.year_days(r["year"]))
        rows.append(dict(year=r["year"], case=r["case"], here=here, same=abs(here - r["route_cell_days_share"]) < 1e-9))
    return rows


def truth_table(city):
    rows, on = [], city.roads.of_piece >= 0
    for year in (TUNE_YEAR,) + TEST_YEARS:
        for reading, extra in [(c, "") for c in CAPS] + [(MAIN_READING, "batch"), (MAIN_READING, "tie")]:
            t = city.truth(year, reading, extra)
            use = on[t["piece_idx"].to_numpy()]
            rows.append(dict(year=year, reading=reading + (f"_{extra}" if extra else ""), potholes=len(t), on_routes=int(use.sum()), on_routes_share=F.ratio(use.sum(), len(t)), route_cell_days_with_pothole=held_share(city, t, CT.year_days(year))))
    return pd.DataFrame(rows).assign(label="Measured dates and places, repair day Assumed")


def blocks_of(cells, res):
    import h3
    names, idx = np.unique([h3.cell_to_parent(c, res) for c in cells], return_inverse=True)
    return idx, len(names)


def by_block(parts, idx, n):
    out = np.zeros(parts.shape[:2] + (n,))
    for b in range(n):
        out[:, :, b] = parts[:, :, idx == b].sum(axis=2)
    return out


def draw_weights(rng, draws, n):
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(draws)]).astype(float)


def boot_scores(blocks, repeats, places):
    total = np.einsum("ds,spb,db->dp", repeats, blocks, places)
    out = {k: np.divide(total[:, PARTS.index(a)], total[:, PARTS.index(b)], out=np.full(len(total), np.nan), where=total[:, PARTS.index(b)] > 0) for k, (a, b) in RATIOS.items()}
    out["found_share"] = 1.0 - out["unflagged_share"]
    out["skill"] = out["found_share"] - out["false_share"]
    out["fa_cell_days"] = total[:, PARTS.index("false")] / blocks.shape[0]
    return out


def interval(x, conf=C.EVAL_CONF):
    good = x[np.isfinite(x)]
    low, high = np.quantile(good, [(1 - conf) / 2, (1 + conf) / 2]) if len(good) else (np.nan, np.nan)
    return dict(low=float(low), high=float(high), skipped=int(len(x) - len(good)))


def boot_table(out, resolutions=(BLOCK_RES, BLOCK_RES + 1)):
    cells = City().cov["cells"]
    places = {r: blocks_of(cells, r) for r in resolutions}
    rows = []
    for w in TEST_WORLDS:
        for year in TEST_YEARS:
            files = [np.load(run_file(out, "test", w["name"], year, s).with_suffix(".npz")) for s in TEST_SEEDS]
            for tag in sorted({k.split("|")[0] for k in files[0].files}):
                have = [m for m in (HEAD[0], RIVAL[0]) if f"{tag}|{m}" in files[0].files]
                stack = {m: np.stack([f[f"{tag}|{m}"] for f in files]) for m in have}
                for res, (idx, n) in places.items():
                    rng = np.random.default_rng([BOOT_SEED, year, res])
                    repeats, place = draw_weights(rng, BOOT_DRAWS, len(files)), draw_weights(rng, BOOT_DRAWS, n)
                    scores = {m: boot_scores(by_block(a, idx, n), repeats, place) for m, a in stack.items()}
                    if len(have) == 2:
                        scores["M3-S2"] = {k: scores["M3"][k] - scores["S2"][k] for k in scores["M3"]}
                    rows += [dict(world=w["name"], year=year, source=tag, block_res=res, blocks=n, method=m, metric=k, **interval(x)) for m, part in scores.items() for k, x in part.items()]
    return pd.DataFrame(rows).assign(label="Simulated")


def boot_of(boot, name, year, source, method):
    g = boot[(boot["world"] == name) & (boot["year"] == year) & (boot["source"] == source) & (boot["method"] == method) & (boot["block_res"] == BLOCK_RES)]
    return {r["metric"]: (r["low"], r["high"]) for r in g.to_dict("records")}


def method_table(table, settings, boot):
    rows = []
    shown = ("false_share", "found_share", "skill", "flagged_share", "detect_route_never", "detect_route_median", "repair_never", "changes_per_cell_year", "fa_cell_days", "unflagged_share", "spot_right", "spot_found", "checks_per_day", "muted_real", "confirmed_wrong")
    for w in TEST_WORLDS:
        listed = [(tag, v, settings[key][T.label(v)]) for tag, key, belief in sources(w) for v in variants_of(w) if belief is None or v[0] in ("M1", "M2", "M3")]
        listed.append(("own", ("flag_all", 0, 0.0), dict(param="-")))
        for tag, v, s in listed:
            for year in TEST_YEARS:
                base = dict(world=w["name"], reading=w["reading"], fixed_share=w["share"], passes_per_route=w["passes"], source=tag, year=year, method=v[0], checks=v[1], error=v[2], param=s["param"])
                if s["param"] is None:
                    rows.append(dict(base, seeds=0, useful=False, status="cannot reach the budget"))
                    continue
                g = table[(table["world"] == w["name"]) & (table["year"] == year) & (table["source"] == tag) & (table["method"] == v[0]) & (table["checks"] == v[1]) & np.isclose(table["error"], v[2])]
                row = dict(base, seeds=len(g), status="scored")
                for k in shown:
                    row[k], row[k + "_low"], row[k + "_high"] = E.mean_ci(g[k].to_numpy(float))
                place = boot_of(boot, w["name"], year, tag, v[0]) if v in (HEAD, RIVAL) else {}
                for k in ("found_share", "false_share", "skill") if place else ():
                    row[k + "_place_low"], row[k + "_place_high"] = place[k]
                row["useful"] = Q.useful(row["false_share"], row["found_share"], min(row["skill_low"], place["skill"][0]) if place else row["skill_low"])
                rows.append(row)
    return pd.DataFrame(rows).assign(label="Simulated on measured complaint records")


def compare_table(table, boot):
    rows = []
    for (name, tag, year, k, e), g in table[table["method"].isin(["M3", "S2"])].groupby(["world", "source", "year", "checks", "error"], sort=False):
        if set(g["method"]) != {"M3", "S2"}:
            continue
        head = (k, e) == HEAD[1:]
        place = boot_of(boot, name, year, tag, "M3-S2") if head else {}
        part = []
        for metric in F.SCORES:
            d, low, high = E.paired(g, "M3", "S2", metric)
            z = float(g.loc[g["method"] == "S2", metric].mean())
            wide = (min(low, place[metric][0]), max(high, place[metric][1])) if place else (low, high)
            margin = F.margin_of(metric, z)
            part.append(dict(world=name, source=tag, year=year, checks=k, error=e, metric=metric, m3_mean=float(g.loc[g["method"] == "M3", metric].mean()), s2_mean=z, diff=d, low=wide[0], high=wide[1], repeats_low=low, repeats_high=high,
                             interval="wider of repeats and places" if place else "repeats only", margin=margin, call=F.call(d, *wide, margin)))
        verdict = F.verdict(p["call"] for p in part)
        rows += [dict(p, verdict=verdict) for p in part]
    out = pd.DataFrame(rows).assign(label="Simulated on measured complaint records")
    return out.sort_values("checks", key=lambda x: x != MAIN_CHECKS, kind="stable").sort_values("error", key=lambda x: ~np.isclose(x, MAIN_ERROR), kind="stable").reset_index(drop=True)


def claims(methods, compare):
    names = [world(r, K.MAIN_FIXED)["name"] for r in DECIDING]
    head = methods[methods["world"].isin(names) & (methods["source"] == "own") & (methods["method"] == HEAD[0]) & (methods["checks"] == HEAD[1]) & np.isclose(methods["error"], HEAD[2])]
    duel = compare[compare["world"].isin(names) & (compare["source"] == "own") & (compare["checks"] == HEAD[1]) & np.isclose(compare["error"], HEAD[2])].drop_duplicates(["world", "year"])
    if len(head) != len(names) * len(TEST_YEARS):
        raise ValueError("the headline rows are not complete")
    return {"M3 works on real Chicago records": bool(head["useful"].all()), "the map helps beyond the checks": bool(len(duel) == len(head) and (duel["verdict"] == "WIN").all())}

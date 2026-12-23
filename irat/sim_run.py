"""
IRAT major project | Phase 4 | one simulated year, end to end: truth -> passes -> map and baselines -> scores.
Used by scripts 21 and 22. cfg holds the settings of a run (defaults from config.py).
"""
import numpy as np
import pandas as pd

from irat import config as C
from irat import sim_map as M
from irat import sim_passes as P
from irat import sim_truth as S


def default_cfg(**over):
    cfg = dict(res=9, mode="P2", share=C.SIM_EQUIPPED_SHARE, d=C.SIM_DETECT_PER_PASS, fa=C.SIM_FA_PER_KM, map_fa=None,
               prior=C.MAP_PRIOR, gps_sd=C.SIM_GPS_SD_M, repair_median=C.SIM_REPAIR_MEDIAN_DAYS,
               arrival_scale=C.SIM_ARRIVAL_SCALE, monsoon_mult=C.SIM_MONSOON_MULT, repeat_share=C.SIM_REPEAT_FA_SHARE,
               repeat_p=C.SIM_REPEAT_FA_P, map_d=None)
    unknown = set(over) - set(cfg)
    if unknown:
        raise KeyError(f"unknown setting(s): {sorted(unknown)}")
    cfg.update(over)
    return cfg


class Inputs:
    """Tables shared by all runs: road pieces, FMS ward counts, coverage per (resolution, GPS sd), cell centres."""

    def __init__(self):
        self.pieces = pd.read_csv(C.PROCESSED / "osm" / "road_pieces.csv.gz")
        fms = pd.read_csv(C.FIX_MY_STREET, dtype=str)
        self.counts = S.fms_ward_counts(fms)
        self.standing = len(S.fms_potholes(fms))
        self._cov, self._cent, self._probs = {}, {}, {}

    def cov(self, res, sd):
        if (res, sd) not in self._cov:
            self._cov[(res, sd)] = P.load_coverage(res, sd, self.pieces, C.PROCESSED / "sim")
            self._cent[(res, sd)] = M.cell_centres_m(list(self._cov[(res, sd)]["cells"]))
        return self._cov[(res, sd)], self._cent[(res, sd)]

    def probs(self, mode):
        if mode not in self._probs:
            self._probs[mode] = S.piece_probabilities(self.pieces["ward_no"].to_numpy(), self.pieces["length_m"].to_numpy(), mode, self.counts)
        return self._probs[mode]


def _flat(seed, method, param, r):
    row = dict(seed=seed, method=method, param=str(param), fa_cell_days=r["fa_cell_days"], flagged_cell_days=r["flagged_cell_days"])
    for key in ("detect_route", "detect_all", "appear", "repair"):
        for k, v in r[key].items():
            row[f"{key}_{k}"] = v
    return row


def run_seed(seed, cfg, inp, grid, hdbscan=None, pass_options=None):
    """Score the methods in `grid` on one simulated year.
    grid: dict with 'map': [theta], 'b1': [theta], 'b2': [(theta, N)]. Returns a list of flat result rows."""
    hdbscan = C.BASELINE_HDBSCAN if hdbscan is None else hdbscan
    cov, centres = inp.cov(cfg["res"], cfg["gps_sd"])
    days = C.SIM_DAYS
    mean = S.mean_from_median(cfg["repair_median"])
    months = S.day_months(C.SIM_START_DATE, days)
    rates = S.arrival_rates(inp.standing, mean, cfg["arrival_scale"], months, C.SIM_MONSOON_MONTHS, cfg["monsoon_mult"])
    truth = S.make_truth(seed, inp.probs(cfg["mode"]), inp.standing, mean, rates, cfg["arrival_scale"])
    extra = {} if pass_options is None else pass_options(seed, truth, cov, cfg)
    ps = P.simulate_passes(seed, truth, cov, share=cfg["share"], d=cfg["d"], fa_per_km=cfg["fa"], repeat_share=cfg["repeat_share"], repeat_p=cfg["repeat_p"], **extra)
    ncell = len(cov["cells"])
    route_cell = cov["N"].sum(axis=0) > 0
    pidx = truth["piece_idx"].to_numpy()
    cell_idx = cov["piece_cell"][pidx]
    appear, repair = truth["appear_day"].to_numpy(), truth["repair_day"].to_numpy()
    on_route = cov["f"][pidx].max(axis=1) > 0
    count = M.cell_counts(appear, repair, cell_idx, days, ncell)
    count_cov = M.cell_counts(appear[on_route], repair[on_route], cell_idx[on_route], days, ncell)
    map_fa = cfg["fa"] if cfg["map_fa"] is None else cfg["map_fa"]
    q_map = 1.0 - np.exp(-map_fa * cov["Lbar_m"] / 1000.0)
    rows = []

    def add(method, param, flags):
        rows.append(_flat(seed, method, param, M.score_flags(flags, count, appear, repair, cell_idx, on_route, route_cell, count_cov)))

    if grid.get("map"):
        post = M.map_posterior(ps["n_pass"], ps["n_seen"], q_map, cfg["d"] if cfg["map_d"] is None else cfg["map_d"], cfg["prior"], C.MAP_Q_FLOOR, C.MAP_ODDS_CLIP)
        for th in grid["map"]:
            add("map", th, M.map_flags(post, th, route_cell))
    if grid.get("b1"):
        s1 = M.decayed_score(ps["n_events"], C.BASELINE_DECAY_PER_DAY)
        for th in grid["b1"]:
            add("B1", th, M.baseline_flags(s1, th, centres, route_cell, hdbscan))
    for n_clear in sorted({n for _, n in grid.get("b2", [])}):
        s2 = M.decayed_score(ps["n_events"], C.BASELINE_DECAY_PER_DAY, n_clear, ps["n_pass"], ps["n_seen"])
        for th, n in grid["b2"]:
            if n == n_clear:
                add("B2", (th, n), M.baseline_flags(s2, th, centres, route_cell, hdbscan))
    return rows


def pick_matched(table, target_fa, tol=0.10):
    """Tuning rule. table: rows of the tuning seeds. For the map: the threshold with the false alarm cell-days closest to the
    target. For B1 and B2: among the settings whose mean false alarm cell-days are at most target x (1 + tol), the one with the
    lowest repair detection delay (median, a never counted as 365 days), then the lowest detection delay. Returns dict method -> param string
    and the per-parameter means."""
    g = table.groupby(["method", "param"], as_index=False).mean(numeric_only=True)
    out = {}
    m = g[g["method"] == "map"]
    out["map"] = m.loc[(m["fa_cell_days"] - target_fa).abs().idxmin(), "param"]
    for meth in ("B1", "B2"):
        b = g[g["method"] == meth]
        ok = b[b["fa_cell_days"] <= target_fa * (1 + tol)]
        if ok.empty:
            out[meth] = None
            continue
        out[meth] = ok.sort_values(["repair_median_cens", "appear_median_cens"], na_position="last").iloc[0]["param"]
    return out, g


def _init(cfg_inputs):
    global _INP
    _INP = Inputs()


def _job(args):
    seed, cfg, grid, hdbscan = args
    return run_seed(seed, cfg, _INP, grid, hdbscan)


def run_many(seeds, cfg, grid, workers=2, hdbscan=None):
    """run_seed over several seeds, on `workers` processes (each loads the inputs once). Returns one DataFrame."""
    import multiprocessing as mp
    jobs = [(s, cfg, grid, hdbscan) for s in seeds]
    if workers <= 1 or len(jobs) == 1:
        inp = Inputs()
        rows = [r for j in jobs for r in run_seed(j[0], cfg, inp, grid, hdbscan)]
    else:
        with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(None,)) as pool:
            rows = [r for part in pool.map(_job, jobs, chunksize=1) for r in part]
    return pd.DataFrame(rows)

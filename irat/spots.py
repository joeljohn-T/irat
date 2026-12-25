import math

import numpy as np

from . import config as C
from . import real_rates as Q
from . import sim_passes as P

STREAM = 98
CLIPS = (1e2, 1e6)
GRID = tuple(C.RATE_MAP_GRID) + (0.995, 0.999, 0.9999)
CHECKS = (0, 20, 50, 100, 200, 400)
CHECK_ERRORS = (0.0, 0.1)
REOPEN_DAYS = 180
RECHECK_DAYS = 30
SEEN_NEAR = 0.02
LOW_GRID = (1e-5, 1e-4, 1e-3, 0.002, 0.005, 0.01)
SHARE_DAYS = (1, 3, 7, 14, 30)
SHARE_LEAST = (1, 2, 4, 8)
SHARE_GRID = tuple(C.FAIR_SHARES) + tuple(C.RATE_EXTRA_SHARES)
TEST_CHECKS = (100, 200, 400)
MAIN_CHECKS = 200
MAIN_ERROR = 0.1
FIXED_SHARES = (0.0, 0.36, 0.5, 0.97)
MAIN_FIXED = 0.5
GPS_ROUGH = 15.0
TEST_SEEDS = tuple(range(261, 281))
RESULTS = C.RESULTS / "phase9_63_spot_map"


def neighbours(edge, use):
    edge, use = np.asarray(edge), np.asarray(use, bool)
    n = len(edge)
    place = np.where(use, np.cumsum(use) - 1, -1)
    before, after = np.full(n, -1), np.full(n, -1)
    joined = np.flatnonzero((edge[1:] == edge[:-1]) & use[1:] & use[:-1])
    before[joined + 1] = place[joined]
    after[joined] = place[joined + 1]
    return before[use], after[use]


def alarm_rate(fa, cell, trips, length_m, cell_trips, cell_len_m, ncell):
    work = np.bincount(cell, weights=trips * length_m, minlength=ncell)
    need = np.asarray(cell_trips, float) * np.asarray(cell_len_m, float)
    scale = np.divide(need, work, out=np.zeros(ncell), where=work > 0)
    return fa * scale[cell] * np.asarray(length_m, float) / 1000.0, float(need[work == 0].sum() / need.sum())


def spill(u, length, sd):
    from scipy.stats import norm
    u, length = np.asarray(u, float), np.asarray(length, float)
    if sd <= 0:
        return np.zeros(len(u)), np.zeros(len(u))
    return norm.cdf(-u / sd), norm.cdf(-(length - u) / sd)


class Roads:
    def __init__(self, inp, cov, trips):
        use = (trips.max(axis=1) > 0) & (cov["N"].sum(axis=0) > 0)[cov["piece_cell"]]
        self.of_piece = np.where(use, np.cumsum(use) - 1, -1)
        self.trips = np.rint(trips[use]).astype(np.int64)
        self.length = inp.pieces["length_m"].to_numpy(float)[use]
        self.cell = cov["piece_cell"][use]
        self.before, self.after = neighbours(inp.pieces["edge_id"].to_numpy(), use)
        self.ncell, self.n = len(cov["cells"]), int(use.sum())
        self.km_all = float(inp.pieces["length_m"].sum() / 1000.0)


class SpotYear:
    def __init__(self, seed, share, cfg, inp, roads, year, truth, d_each, chance=C.RATE_FIXED_P):
        self.roads, self.year, self.days = roads, year, C.SIM_DAYS
        rng = np.random.default_rng([seed, STREAM])
        cov = year.cov
        self.rate, self.lost = alarm_rate(cfg["fa"], roads.cell, roads.trips.sum(axis=1), roads.length, cov["N"].sum(axis=0), cov["Lbar_m"], roads.ncell)
        n_fixed = rng.poisson(share * self.rate / chance)
        self.fixed_total = int(n_fixed.sum())
        fixed = np.repeat(np.arange(roads.n), n_fixed)
        base = np.log1p(-self._hit(fixed, np.full(len(fixed), chance), rng.random(len(fixed)), cfg["gps_sd"], add=True)[0])
        base -= (1.0 - share) * self.rate
        self.fixed_here = n_fixed > 0
        spot = roads.of_piece[truth["piece_idx"].to_numpy()]
        on = spot >= 0
        spot, appear, repair, d = spot[on], truth["appear_day"].to_numpy()[on], truth["repair_day"].to_numpy()[on], d_each[on]
        parts, near = self._hit(spot, d, rng.random(len(spot)), cfg["gps_sd"], add=False)
        self.n_pass = np.zeros((self.days, roads.n), np.int16)
        self.n_seen = np.zeros((self.days, roads.n), np.int16)
        self.hole = np.zeros((self.days, roads.n), bool)
        miss = np.zeros(roads.n)
        holes = np.zeros(roads.n, np.int32)
        kinds = P.day_types(C.SIM_START_DATE, self.days)
        begin = [np.flatnonzero(appear == t) for t in range(self.days)]
        end = [np.flatnonzero(repair == t) for t in range(self.days)]
        self.reports = 0
        for t in range(self.days):
            for group, sign in ((begin[t], 1), (end[t], -1)):
                for where, chance_here, close in zip(*parts, near):
                    w = where[group]
                    ok = w >= 0
                    np.add.at(miss, w[ok], sign * np.log1p(-chance_here[group][ok]))
                    np.add.at(holes, w[ok], sign * close[group][ok].astype(np.int32))
            self.hole[t] = holes > 0
            n = rng.binomial(roads.trips[:, kinds[t]], cfg["share"])
            self.n_pass[t] = n
            self.n_seen[t] = rng.binomial(n, np.clip(-np.expm1(np.minimum(miss, 0.0) + base), 0.0, 1.0))
            self.reports += int(self.n_seen[t].sum())
        self.cfg = cfg

    def _hit(self, spot, chance, frac, sd, add):
        r = self.roads
        length = r.length[spot]
        back, ahead = spill(frac * length, length, sd)
        where = (spot, r.before[spot], r.after[spot])
        weight = (1.0 - back - ahead, back, ahead)
        if not add:
            return (where, [chance * w for w in weight]), [np.ones(len(spot), bool), back >= SEEN_NEAR, ahead >= SEEN_NEAR]
        log_miss = np.zeros(r.n)
        for w, part in zip(where, weight):
            ok = w >= 0
            np.add.at(log_miss, w[ok], np.log1p(-chance[ok] * part[ok]))
        return (-np.expm1(log_miss),)

    def posterior(self, clip, stock_per_km):
        q = -np.expm1(-self.rate)
        seen, silent = (np.log(x) for x in Q.pass_factors(q, self.cfg["d"]))
        prior = np.clip(-np.expm1(-stock_per_km * self.roads.length / 1000.0), 1e-6, 0.5)
        odds = np.log(prior / (1.0 - prior))
        limit = math.log(clip)
        out = np.empty(self.n_pass.shape, np.float32)
        for t in range(self.days):
            odds = np.clip(odds + self.n_seen[t] * seen + (self.n_pass[t] - self.n_seen[t]) * silent, -limit, limit)
            out[t] = odds
        return out

    def cells(self, spots):
        out = np.zeros((self.days, self.roads.ncell), bool)
        for t in range(self.days):
            out[t, self.roads.cell[spots[t]]] = True
        return out


def run_checks(odds, theta, hole, per_day, error, seed, reopen=REOPEN_DAYS, recheck=RECHECK_DAYS):
    if per_day < 0 or not 0 <= error < 1:
        raise ValueError("bad number of checks or error rate")
    level = math.log(theta / (1.0 - theta))
    days, n = odds.shape
    rng = np.random.default_rng([seed, STREAM, 1])
    open_again = np.zeros(n, np.int32)
    next_check = np.zeros(n, np.int32)
    waiting = np.full(n, days, np.int32)
    confirmed = np.zeros(n, bool)
    shown, proven = np.zeros((days, n), bool), np.zeros((days, n), bool)
    log = dict(checks_done=0, muted=0, muted_real=0, confirmed=0, confirmed_wrong=0)
    for t in range(days):
        high = odds[t] >= level
        confirmed &= high
        waiting = np.where(high, np.minimum(waiting, t), days)
        if per_day:
            wait = np.flatnonzero(high & (open_again <= t) & (next_check <= t))
            if len(wait) > per_day:
                wait = wait[np.lexsort((wait, waiting[wait], -odds[t, wait]))[:per_day]]
            real = hole[t, wait]
            says = real ^ (rng.random(len(wait)) < error)
            yes, no = wait[says], wait[~says]
            open_again[no] = t + reopen
            confirmed[no] = False
            confirmed[yes] = True
            next_check[yes] = t + recheck
            log["checks_done"] += len(wait)
            log["muted"] += len(no)
            log["muted_real"] += int(real[~says].sum())
            log["confirmed"] += len(yes)
            log["confirmed_wrong"] += int((~real[says]).sum())
        shown[t] = high & (open_again <= t)
        proven[t] = confirmed
    return shown, proven, log


def spot_scores(shown, hole):
    good = int((shown & hole).sum())
    flagged, real = int(shown.sum()), int(hole.sum())
    return dict(spot_right=good / flagged if flagged else math.nan, spot_found=good / real if real else math.nan)


def pick(rows, budget=C.RATE_BUDGET_MAIN):
    if not rows:
        raise ValueError("no rows")
    ok = [r for r in rows if r["false_share"] <= budget + 1e-12]
    if not ok:
        return dict(min(rows, key=lambda r: r["false_share"]), reached=False)
    return dict(max(ok, key=lambda r: (r["found_share"], -r["detect_route_never"])), reached=True)

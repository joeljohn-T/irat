import math

import numpy as np
from numba import njit

from . import fair_baselines as F
from . import spots as K

NEVER = -1e30


@njit(cache=True)
def _count(score, level):
    days, n = score.shape
    start = np.zeros(days + 1, np.int64)
    for t in range(days):
        s, k = score[t], 0
        for i in range(n):
            k += s[i] >= level
        start[t + 1] = start[t] + k
    return start


@njit(cache=True)
def _collect(score, level, hole, start):
    days, n = score.shape
    spot, value, real = np.empty(start[-1] + 1, np.int32), np.empty(start[-1] + 1, np.float32), np.empty(start[-1] + 1, np.bool_)
    k = 0
    for t in range(days):
        s, h = score[t], hole[t]
        for i in range(n):
            spot[k], value[k], real[k] = i, s[i], h[i]
            k += s[i] >= level
    return spot[:-1], value[:-1], real[:-1]


class Candidates:
    def __init__(self, score, lowest, hole, cell, ncell):
        if score.dtype != np.float32 or score.shape != hole.shape or len(cell) != score.shape[1]:
            raise ValueError("the scores, potholes and cells do not fit together")
        self.lowest, self.cell, self.ncell, self.n = float(lowest), cell.astype(np.int64), int(ncell), score.shape[1]
        self.start = _count(score, np.float32(lowest))
        self.spot, self.value, self.real = _collect(score, np.float32(lowest), hole, self.start)
        self.holes = int(np.count_nonzero(hole))


@njit(cache=True)
def _before(value, waiting, spot, a, b):
    if value[a] != value[b]:
        return value[a] > value[b]
    if waiting[spot[a]] != waiting[spot[b]]:
        return waiting[spot[a]] < waiting[spot[b]]
    return spot[a] < spot[b]


@njit(cache=True)
def _sink(heap, size, i, value, waiting, spot):
    while True:
        worst, left = i, 2 * i + 1
        for child in (left, left + 1):
            if child < size and _before(value, waiting, spot, heap[worst], heap[child]):
                worst = child
        if worst == i:
            return
        heap[i], heap[worst] = heap[worst], heap[i]
        i = worst


@njit(cache=True)
def _first(able, value, waiting, spot, most):
    heap = able[:most].copy()
    for j in range(most // 2 - 1, -1, -1):
        _sink(heap, most, j, value, waiting, spot)
    for k in able[most:]:
        if _before(value, waiting, spot, k, heap[0]):
            heap[0] = k
            _sink(heap, most, 0, value, waiting, spot)
    for end in range(most - 1, 0, -1):
        heap[0], heap[end] = heap[end], heap[0]
        _sink(heap, end, 0, value, waiting, spot)
    return heap


@njit(cache=True)
def _scan(start, spot, value, real, level, n, cell, ncell, draws, per_day, error, reopen, recheck):
    days = len(start) - 1
    shown, proven = np.zeros((days, ncell), np.bool_), np.zeros((days, ncell), np.bool_)
    open_again, next_check, waiting = np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32)
    last = np.full(n, -2, np.int32)
    confirmed = np.zeros(n, np.bool_)
    able, high = np.empty(n + 1, np.int64), np.empty(n + 1, np.int64)
    log = np.zeros(9, np.int64)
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
            chosen = _first(able[:count], value, waiting, spot, per_day) if count > per_day else able[:count]
            for k in chosen:
                i, true = spot[k], real[k]
                says = true != (draws[used] < error)
                used += 1
                log[4] += 1
                if says:
                    confirmed[i] = True
                    next_check[i] = t + recheck
                    log[7] += 1
                    log[8] += not true
                else:
                    open_again[i] = t + reopen
                    confirmed[i] = False
                    log[5] += 1
                    log[6] += true
        a = b = c = d = 0
        for k in high[:size]:
            i = spot[k]
            up, sure, hole, where = open_again[i] <= t, confirmed[i], real[k], cell[i]
            shown[t, where] |= up
            proven[t, where] |= sure
            a += up
            b += up & hole
            c += sure
            d += sure & hole
        log[0] += a
        log[1] += b
        log[2] += c
        log[3] += d
    return shown, proven, log


def scan(c, level, per_day, error, seed, reopen=K.REOPEN_DAYS, recheck=K.RECHECK_DAYS):
    if per_day < 0 or not 0 <= error < 1:
        raise ValueError("bad number of checks or error rate")
    if level < c.lowest:
        raise ValueError("the threshold is below the lowest one the candidates were collected for")
    draws = np.random.default_rng([seed, K.STREAM, 1]).random(max(per_day * (len(c.start) - 1), 1))
    shown, proven, log = _scan(c.start, c.spot, c.value, c.real, np.float32(level), c.n, c.cell, c.ncell, draws, per_day, error, reopen, recheck)
    log = log.tolist()
    both = [dict(spot_right=F.ratio(right, flagged), spot_found=F.ratio(right, c.holes)) for flagged, right in (log[0:2], log[2:4])]
    return shown, proven, dict(zip(("checks_done", "muted", "muted_real", "confirmed", "confirmed_wrong"), log[4:])), both


@njit(cache=True)
def _hide_unreported(score, n_seen, never):
    days, n = score.shape
    seen = np.zeros(n, np.bool_)
    for t in range(days):
        for i in range(n):
            seen[i] |= n_seen[t, i] > 0
            if not seen[i]:
                score[t, i] = never


def map_score(spot, clip, stock):
    odds = spot.posterior(clip, stock)
    _hide_unreported(odds, spot.n_seen, np.float32(NEVER))
    return odds


@njit(cache=True)
def _share_score(n_pass, n_seen, window, least, never):
    days, n = n_pass.shape
    out = np.empty((days, n), np.float32)
    passes, seen = np.zeros(n, np.int64), np.zeros(n, np.int64)
    for t in range(days):
        for i in range(n):
            passes[i] += n_pass[t, i]
            seen[i] += n_seen[t, i]
            if t >= window:
                passes[i] -= n_pass[t - window, i]
                seen[i] -= n_seen[t - window, i]
            out[t, i] = seen[i] / passes[i] if passes[i] > 0 and seen[i] >= least else never
    return out


def share_score(spot, window, least):
    if window < 1 or least < 1:
        raise ValueError("the rule needs at least one day and one report")
    return _share_score(spot.n_pass, spot.n_seen, window, least, np.float32(NEVER))


def map_level(theta):
    return math.log(theta / (1.0 - theta))


def share_level(share):
    if not 0 < share <= 1:
        raise ValueError("the share must be above 0 and at most 1")
    return share - 1e-6


@njit(cache=True)
def _light(flags, route, empty, seeable, appear, stop, cell):
    days, ncell = flags.shape
    false = found = 0
    ahead = np.full((days + 1, ncell), days + 1, np.int32)
    for t in range(days - 1, -1, -1):
        for c in range(ncell):
            f = flags[t, c] and route[c]
            ahead[t, c] = t if f else ahead[t + 1, c]
            if f:
                false += empty[t, c]
                found += seeable[t, c]
    never = 0
    for k in range(len(appear)):
        never += ahead[appear[k], cell[k]] >= stop[k]
    return false, found, never


class Light:
    def __init__(self, year):
        self.route = year.route_cell
        self.empty, self.seeable = year.count == 0, year.count_cov > 0
        days = len(year.count)
        new = (year.appear >= 1) & (year.appear < days) & year.on_route
        self.late = int(((year.appear >= days) & year.on_route).sum())
        self.appear, self.stop, self.cell = year.appear[new].astype(np.int64), np.minimum(year.repair[new], days).astype(np.int64), year.cell_idx[new].astype(np.int64)
        self.all_empty, self.all_seeable = int(self.empty[:, self.route].sum()), int(self.seeable[:, self.route].sum())

    def score(self, flags):
        false, found, never = _light(flags, self.route, self.empty, self.seeable, self.appear, self.stop, self.cell)
        return dict(false_share=F.ratio(false, self.all_empty), found_share=F.ratio(found, self.all_seeable), detect_route_never=F.ratio(never, len(self.appear)))

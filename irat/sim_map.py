"""
IRAT major project | Phase 4 | the self-updating map and the two baselines, and the scores that compare them.

Map: every route cell keeps odds that it holds a pothole. A pass that reports a detection multiplies the odds by d/q,
a pass that reports none by (1-d)/(1-q); empty passes count. d = detection chance of a pass for a pothole, q = chance
of a false alarm on a pass through the cell (floored). Odds are clipped, so a cell can always recover. The passes of
one day are applied together (and clipped once a day).
B1: the minor project's method: score = sum(weight x exp(-0.1 x days)) / max(sum(exp(-0.1 x days)), 1) over the
detections of the cell (weight 1, camera only), HDBSCAN on the centres of the cells whose score reaches a threshold,
cells in a cluster are the zones. It never clears a cell by itself, so the score threshold lets it forget.
B2: B1, and a cell's detections are cleared after N passes without a detection.
"""
import math

import numpy as np

BIG = 10 ** 6


# ---------------- the map ----------------
def map_posterior(n_pass, n_seen, q, d, prior, q_floor, odds_clip):
    """Posterior chance of a pothole per day and cell (days x cells, float32)."""
    if not (0 < d < 1) or not (0 < prior < 1):
        raise ValueError("d and prior must be between 0 and 1")
    qq = np.clip(np.asarray(q, float), q_floor, 1.0 - 1e-6)
    a = np.log(d / qq)
    b = np.log((1.0 - d) / (1.0 - qq))
    lim = math.log(odds_clip)
    L = np.full(len(qq), math.log(prior / (1.0 - prior)))
    out = np.empty(n_pass.shape, np.float32)
    for t in range(n_pass.shape[0]):
        L = np.clip(L + n_seen[t] * a + (n_pass[t] - n_seen[t]) * b, -lim, lim)
        out[t] = 1.0 / (1.0 + np.exp(-L))
    return out


# ---------------- baselines ----------------
def decayed_score(n_events, decay, clear_after=None, n_pass=None, n_seen=None):
    """B1 (clear_after None) and B2 score per day and cell: S = sum of exp(-decay x age) over the detections. The minor project's
    confidence is sum(w x exp)/max(sum(exp), 1) = min(S, 1) with weight 1, so a threshold up to 1 on S flags exactly the same
    cells; thresholds above 1 are a harder-tuned version of the same method (a baseline that cannot be set stricter than
    'one recent detection' would be a weak baseline). B2: after clear_after passes in a row without a detection S is reset."""
    ncell = n_events.shape[1]
    S = np.zeros(ncell)
    E = np.zeros(ncell)
    out = np.empty(n_events.shape, np.float32)
    g = math.exp(-decay)
    for t in range(n_events.shape[0]):
        S = S * g + n_events[t]
        if clear_after is not None:
            E = np.where(n_seen[t] > 0, 0.0, E + n_pass[t])
            S = np.where(E >= clear_after, 0.0, S)
        out[t] = S
    return out


def cell_centres_m(cells, utm_epsg=32643):
    """Cell centres as x, y in metres (UTM 43N). The minor project clustered with the haversine distance; planar metres give
    the same distances to better than 0.1% inside the city, and HDBSCAN runs about 5 times faster (a check on 500 to 3000
    cells gave the same cluster/noise label for 97.6 to 99.5% of cells; the rest are ties on the hexagon grid)."""
    import h3
    from pyproj import Transformer
    ll = np.array([h3.cell_to_latlng(c) for c in cells], float).reshape(-1, 2)
    x, y = Transformer.from_crs(4326, utm_epsg, always_xy=True).transform(ll[:, 1], ll[:, 0])
    return np.column_stack([x, y])


def zone_cells(idx, centres_m, min_cluster_size, min_samples):
    """Cells of idx that fall in an HDBSCAN cluster (cell centres in metres, eom); noise is dropped."""
    if len(idx) < max(min_cluster_size, min_samples, 2):
        return idx[:0]
    from sklearn.cluster import HDBSCAN
    lab = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples, metric="euclidean",
                  cluster_selection_method="eom", copy=True).fit_predict(centres_m[idx])
    return idx[lab >= 0]


def baseline_flags(score, theta, centres_m, route_cell, hdbscan, cache=None):
    """Flags (days x cells bool) of B1 or B2: cells with score >= theta that lie in a cluster."""
    flags = np.zeros(score.shape, bool)
    cache = {} if cache is None else cache
    for t in range(score.shape[0]):
        idx = np.flatnonzero((score[t] >= theta) & route_cell)
        if len(idx) == 0:
            continue
        key = idx.tobytes()
        if key not in cache:
            cache[key] = zone_cells(idx, centres_m, *hdbscan)
        flags[t, cache[key]] = True
    return flags


def map_flags(post, theta, route_cell):
    return (post >= theta) & route_cell[None, :]


# ---------------- truth per cell and scores ----------------
def cell_counts(appear, repair, cell_idx, days, ncell):
    """Potholes that exist per day and cell (days x cells, int32)."""
    diff = np.zeros((days + 1, ncell), np.int32)
    np.add.at(diff, (np.clip(appear, 0, days), cell_idx), 1)
    np.add.at(diff, (np.clip(repair, 0, days), cell_idx), -1)
    return np.cumsum(diff, axis=0)[:days]


def next_true(M):
    """For every day and cell the first day >= that day where M is true (BIG if none)."""
    t = np.arange(M.shape[0])[:, None]
    return np.minimum.accumulate(np.where(M, t, BIG)[::-1], axis=0)[::-1]


def summarise(delay, ok, cap=365.0):
    """n, median and 90th percentile of the delays that were found, share never found, and the median when a
    'never' counts as `cap` days (median_cens: it is high when more than half are never found)."""
    n = len(ok)
    if n == 0:
        return dict(n=0, median=np.nan, p90=np.nan, never=np.nan, median_cens=np.nan)
    found = delay[ok]
    return dict(n=int(n), median=float(np.median(found)) if len(found) else np.nan,
                p90=float(np.percentile(found, 90)) if len(found) else np.nan, never=float(1.0 - ok.mean()),
                median_cens=float(np.median(np.where(ok, delay, cap))))


def score_flags(flags, count, appear, repair, cell_idx, on_route, route_cell, count_cov=None):
    """Compare flags with the truth. flags/count: days x cells. Potholes: appear, repair, cell_idx, on_route (covered by a bus).
    Only potholes that appear after day 0 count for the detection delay. count_cov: potholes per day and cell that a bus can see
    (default: all of them); a cell-appearance event is a route cell going from no visible pothole to one, and its delay is the
    time until the cell is flagged (0 if it already is; never if the visible potholes are gone first).
    Returns false alarm cell-days (route cells flagged with no pothole), detection delay for covered potholes and for all
    potholes, and the delay to clear a flag after the last pothole of a cell is repaired (route cells)."""
    days = flags.shape[0]
    F = flags & route_cell[None, :]
    fa = int((F & (count == 0)).sum())
    nf = next_true(F)
    new = appear >= 1
    nxt = nf[np.minimum(appear, days - 1), cell_idx]
    ok_all = nxt < np.minimum(repair, days)
    delay = (nxt - appear).astype(float)
    res = dict(fa_cell_days=fa, flagged_cell_days=int(F.sum()),
               detect_route=summarise(delay[new & on_route], ok_all[new & on_route]),
               detect_all=summarise(delay[new], ok_all[new]))
    cc = count if count_cov is None else count_cov
    t_ap, c_ap = np.nonzero((cc[1:] > 0) & (cc[:-1] == 0) & route_cell[None, :])
    t_ap = t_ap + 1
    gone = next_true(cc == 0)
    got = nf[t_ap, c_ap]
    res["appear"] = summarise((got - t_ap).astype(float), (got < gone[t_ap, c_ap]) & (got < BIG))
    empty_now, was_full = count[1:] == 0, count[:-1] > 0
    ev = empty_now & was_full & F[:-1]                              # F is already limited to route cells
    t_ev, c_ev = np.nonzero(ev)
    t_ev = t_ev + 1
    nu = next_true(~F)
    npos = next_true(count > 0)
    unflag, refill = nu[t_ev, c_ev], npos[t_ev, c_ev]
    ok = (unflag < refill) & (unflag < BIG)
    res["repair"] = summarise((unflag - t_ev).astype(float), ok)
    return res


def match_threshold(fa_by_param, target):
    """The parameter whose false alarm cell-days are closest to the target (ties: the larger parameter)."""
    best = None
    for p, fa in fa_by_param.items():
        gap = abs(fa - target)
        if best is None or gap < best[0] or (gap == best[0] and p > best[1]):
            best = (gap, p)
    return best[1]

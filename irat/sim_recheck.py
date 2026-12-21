import math

import numpy as np
import pandas as pd

from irat import config as C
from irat import sim_map as M

VAN_STREAM = 38

SPEC = {
    "F0": dict(van=False, order="road", prior="flat", fusion=False),
    "F1": dict(van=True, order="road", prior="flat", fusion=False),
    "F2": dict(van=True, order="pred", prior="pred", fusion=False),
    "F3": dict(van=False, order="road", prior="flat", fusion=True),
    "F4": dict(van=True, order="pred", prior="pred", fusion=True),
}


def cell_tables(pieces, cells, ward_idx, res=9):
    pos = pd.Index(cells)
    cp = pos.get_indexer(pieces[f"cell_res{res}"].to_numpy(dtype=object))
    if (cp < 0).any():
        raise ValueError("a road piece lies in a cell that is not in the coverage table")
    length = pieces["length_m"].to_numpy(float)
    road_km = np.bincount(cp, weights=length, minlength=len(pos)) / 1000.0
    df = pd.DataFrame(dict(cell=cp, ward=np.asarray(ward_idx), length=length))
    g = df.groupby(["cell", "ward"], as_index=False)["length"].sum().sort_values(["cell", "length"], ascending=[True, False], kind="stable").drop_duplicates("cell")
    cell_ward = np.full(len(pos), -1, np.int64)
    cell_ward[g["cell"].to_numpy()] = g["ward"].to_numpy()
    return road_km, cell_ward


def scaled_prior(score_by_ward, cell_ward, base, lo, hi, mask):
    s = np.asarray(score_by_ward, float)
    if (s < 0).any() or not np.isfinite(s).all():
        raise ValueError("ward scores must be finite and not negative")
    cw = np.asarray(cell_ward)
    use = np.asarray(mask) & (cw >= 0)
    rel = np.zeros(len(cw))
    rel[use] = s[cw[use]]
    mean = rel[use].mean()
    if mean <= 0:
        raise ValueError("ward scores are all zero")
    rel = rel / mean
    a, b = 0.0, 1e6
    for _ in range(100):
        k = (a + b) / 2
        m = np.clip(k * rel[use], lo, hi).mean()
        if m < base:
            a = k
        else:
            b = k
    prior = np.full(len(cw), float(base))
    prior[use] = np.clip(((a + b) / 2) * rel[use], lo, hi)
    if abs(prior[use].mean() - base) > 1e-3:
        raise ValueError("the prior bounds make the city mean unreachable")
    return prior


def van_q(lbar_m, route_cell, road_km, fa_per_km, rule):
    if rule == "bus_like":
        ref = float(np.median(lbar_m[route_cell]))
        length_km = np.where(route_cell & (lbar_m > 0), lbar_m, ref) / 1000.0
    elif rule == "per_km":
        length_km = np.asarray(road_km, float)
    else:
        raise ValueError("rule must be bus_like or per_km")
    return 1.0 - np.exp(-fa_per_km * length_km)


def van_visits(seed, n_pass, count, road_km, tiebreak, q, d, k):
    days, ncell = n_pass.shape
    rng = np.random.default_rng([seed, VAN_STREAM])
    eligible = np.asarray(road_km) > 0
    n_el = int(eligible.sum())
    kk = int(min(k, n_el))
    last = np.full(ncell, -1.0)
    v_pass = np.zeros((days, ncell), np.int8)
    v_seen = np.zeros((days, ncell), np.int8)
    visited = np.full((days, max(kk, 0)), -1, np.int64)
    for t in range(days):
        if kk > 0:
            key = np.where(eligible, last - tiebreak, np.inf)
            idx = np.argpartition(key, kk - 1)[:kk]
            idx = idx[np.argsort(key[idx], kind="stable")]
            det = rng.binomial(count[t, idx], d)
            fa = rng.random(kk) < q[idx]
            v_pass[t, idx] = 1
            v_seen[t, idx] = ((det > 0) | fa).astype(np.int8)
            last[idx] = t
            visited[t] = idx
        last = np.where(n_pass[t] > 0, float(t), last)
    return v_pass, v_seen, visited


def tiebreak_for(order, road_km, cell_score):
    road = np.asarray(road_km, float)
    r = road / road.max()
    if order == "road":
        return 0.9 * r
    if order == "pred":
        s = np.asarray(cell_score, float)
        return 0.9 * s / s.max() + 0.09 * r
    raise ValueError("order must be road or pred")


def open_complaints(cday, repair, cell_idx, days, ncell):
    cday = np.asarray(cday)
    got = cday >= 0
    diff = np.zeros((days + 1, ncell), np.int16)
    np.add.at(diff, (cday[got], np.asarray(cell_idx)[got]), 1)
    np.add.at(diff, (np.minimum(np.asarray(repair)[got], days), np.asarray(cell_idx)[got]), -1)
    return np.cumsum(diff, axis=0)[:days]


def posterior(sensors, d, prior_cell, q_floor, odds_clip, extra=None):
    prior_cell = np.asarray(prior_cell, float)
    if not (0 < d < 1) or not ((prior_cell > 0) & (prior_cell < 1)).all():
        raise ValueError("d and every prior must be between 0 and 1")
    lim = math.log(odds_clip)
    ab = []
    for n_pass, n_seen, q in sensors:
        qq = np.clip(np.asarray(q, float), q_floor, 1.0 - 1e-6)
        ab.append((np.log(d / qq), np.log((1.0 - d) / (1.0 - qq))))
    days, ncell = sensors[0][0].shape
    L = np.log(prior_cell / (1.0 - prior_cell))
    out = np.empty((days, ncell), np.float32)
    for t in range(days):
        for (n_pass, n_seen, _), (a, b) in zip(sensors, ab):
            L = L + n_seen[t] * a + (n_pass[t] - n_seen[t]) * b
        L = np.clip(L, -lim, lim)
        tot = L if extra is None else np.clip(L + extra[t], -lim, lim)
        out[t] = 1.0 / (1.0 + np.exp(-tot))
    return out


def known_delay(flags, appear, repair, cell_idx):
    days = flags.shape[0]
    nf = M.next_true(flags)
    nxt = nf[np.minimum(np.asarray(appear), days - 1), np.asarray(cell_idx)]
    end = np.minimum(np.asarray(repair), days)
    known = nxt < end
    delay = np.where(known, nxt - np.asarray(appear), -1).astype(np.int64)
    return known, delay


def ward_rows(known, delay, ward, on_route, n_wards):
    ward = np.asarray(ward)
    n = np.bincount(ward, minlength=n_wards)
    kn = np.bincount(ward[known], minlength=n_wards)
    nr = np.bincount(ward[on_route], minlength=n_wards)
    kr = np.bincount(ward[known & on_route], minlength=n_wards)
    med = np.full(n_wards, np.nan)
    if known.any():
        s = pd.Series(delay[known]).groupby(ward[known]).median()
        med[s.index.to_numpy()] = s.to_numpy()
    return pd.DataFrame(dict(ward_idx=np.arange(n_wards), potholes=n, known=kn, potholes_on_route=nr, known_on_route=kr, delay_median=med))


def make_context(inp, cov, ward_order, ward_idx, hazard, pred_by_ward, theta, k=None, lr=None, fa_rule=None):
    from irat import sim_complaints as SC
    k = C.RECHECK_CELLS_PER_DAY if k is None else k
    lr = C.COMPLAINT_LR if lr is None else lr
    fa_rule = C.FAIR_VAN_FA_RULE if fa_rule is None else fa_rule
    road_km, cell_ward = cell_tables(inp["pieces"], list(cov["cells"]), ward_idx)
    route_cell = cov["N"].sum(axis=0) > 0
    pred = np.asarray(pred_by_ward, float)
    cell_score = np.where(cell_ward >= 0, pred[np.maximum(cell_ward, 0)], 0.0)
    road_cell = road_km > 0
    return dict(inp=inp, cov=cov, ward_order=ward_order, ward_idx=np.asarray(ward_idx), n_wards=len(ward_order), hazard=hazard, pred=pred,
                theta=float(theta), k=k, lr=lr, road_km=road_km, cell_ward=cell_ward, route_cell=route_cell, road_cell=road_cell,
                cell_score=cell_score, prior_pred=scaled_prior(pred, cell_ward, C.MAP_PRIOR, C.FAIR_PRIOR_MIN, C.FAIR_PRIOR_MAX, road_cell),
                q_van=van_q(cov["Lbar_m"], route_cell, road_km, C.SIM_FA_PER_KM, fa_rule), SC=SC)


def prepare(seed, placement, ctx):
    from irat import sim_passes as P
    SC, cov = ctx["SC"], ctx["cov"]
    truth = SC.truth_for(seed, placement, ctx["inp"])
    pidx = truth["piece_idx"].to_numpy()
    appear, repair = truth["appear_day"].to_numpy(), truth["repair_day"].to_numpy()
    cell_idx = cov["piece_cell"][pidx]
    ward = ctx["ward_idx"][pidx]
    ps = P.simulate_passes(seed, truth, cov)
    ncell = len(cov["cells"])
    count = M.cell_counts(appear, repair, cell_idx, C.SIM_DAYS, ncell)
    cday = SC.complaint_days(seed, appear, repair, ward, ctx["hazard"][placement])
    return dict(seed=seed, placement=placement, appear=appear, repair=repair, cell_idx=cell_idx, ward=ward,
                on_route=cov["f"][pidx].max(axis=1) > 0, ps=ps, count=count, cday=cday, ncell=ncell, piece_idx=pidx)


def evaluate(state, mode, ctx, k=None, lr=None, flat_prior=False):
    spec = SPEC[mode]
    k = ctx["k"] if k is None else k
    lr = ctx["lr"] if lr is None else lr
    cov, ps = ctx["cov"], state["ps"]
    d, fa = C.SIM_DETECT_PER_PASS, C.SIM_FA_PER_KM
    q_map = 1.0 - np.exp(-fa * cov["Lbar_m"] / 1000.0)
    sensors = [(ps["n_pass"], ps["n_seen"], q_map)]
    prior = np.full(state["ncell"], C.MAP_PRIOR) if (spec["prior"] == "flat" or flat_prior) else ctx["prior_pred"]
    visited = None
    if spec["van"] and k > 0:
        tb = tiebreak_for(spec["order"], ctx["road_km"], ctx["cell_score"])
        v_pass, v_seen, visited = van_visits(state["seed"], ps["n_pass"], state["count"], ctx["road_km"], tb, ctx["q_van"], d, k)
        sensors.append((v_pass, v_seen, ctx["q_van"]))
    extra = None
    open_n = None
    if spec["fusion"]:
        open_n = open_complaints(state["cday"], state["repair"], state["cell_idx"], C.SIM_DAYS, state["ncell"])
        extra = (open_n * math.log(lr)).astype(np.float32)
    post = posterior(sensors, d, prior, C.MAP_Q_FLOOR, C.MAP_ODDS_CLIP, extra)
    eligible = ctx["route_cell"].copy()
    if visited is not None:
        eligible |= sensors[1][0].any(axis=0)
    if open_n is not None:
        eligible |= open_n.any(axis=0)
    return dict(flags=(post >= ctx["theta"]) & eligible[None, :], visited=visited, open_n=open_n, eligible=eligible)


def score(state, flags, ctx, mode, visited=None):
    n_w = ctx["n_wards"]
    if mode == "C0":
        known = state["cday"] >= 0
        delay = np.where(known, state["cday"] - state["appear"], -1)
        fa = flagged = 0
    else:
        known, delay = known_delay(flags, state["appear"], state["repair"], state["cell_idx"])
        fa = int((flags & (state["count"] == 0)).sum())
        flagged = int(flags.sum())
    wards = ward_rows(known, delay, state["ward"], state["on_route"], n_w)
    new = state["appear"] >= 1
    city = dict(potholes=int(len(known)), known=int(known.sum()), known_new=int(known[new].sum()), potholes_new=int(new.sum()),
                fa_cell_days=fa, flagged_cell_days=flagged, visits=0 if visited is None else int((visited >= 0).sum()),
                delay_median=float(np.median(delay[known])) if known.any() else float("nan"))
    return wards, city

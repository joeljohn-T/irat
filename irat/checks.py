import math

import numpy as np

from . import config as C
from . import fairness_stats as FS
from . import schedule as S

SUMMARY = "summary_51.json"
FIXED_NOTE = "chosen after the results were seen"


def share(part, whole):
    return float(part / whole) if whole else float("nan")


def seen_counts(rows):
    g = rows.groupby("mode")[["potholes", "known", "potholes_on_route", "known_on_route"]].sum()
    n = int(g.loc["F0", "potholes"])
    if not (g["potholes"] == n).all():
        raise ValueError("every method must be scored on the same potholes")
    complaints_off_route = int(g.loc["C0", "known"] - g.loc["C0", "known_on_route"])
    return dict(potholes=n, on_route=share(int(g.loc["F0", "potholes_on_route"]), n), area_flagged=share(int(g.loc["F0", "known"]), n),
                complaints=share(int(g.loc["C0", "known"]), n), bus_seen=share(int(g.loc["F0", "known_on_route"]), n),
                both=share(int(g.loc["F3", "known_on_route"]) + complaints_off_route, n))


def ward_shares(rows, mode, column):
    g = rows[rows["mode"] == mode].groupby("ward_no")[["potholes", column]].sum()
    g = g[g["potholes"] > 0]
    return g[column] / g["potholes"]


def gap_change(rows, trait, column):
    c0, bus = ward_shares(rows, "C0", "known"), ward_shares(rows, "F0", column)
    x = trait.reindex(c0.index).to_numpy(float)
    a, b = c0.to_numpy(float), bus.reindex(c0.index).to_numpy(float)
    ix = FS.boot_indices(len(x), C.BOOTSTRAP_N, C.FAIR_BOOT_SEED)

    def link(p, q):
        return float(FS.spearman_rows(p[None], q[None])[0])

    def links(p, q):
        return FS.spearman_rows(p[ix], q[ix])

    lo, hi, p_value, _ = FS.interval(links(x, b) - links(x, a), 0.95)
    same_lo, same_hi, _, _ = FS.interval(links(a, b), 0.95)
    return dict(complaints=link(x, a), bus=link(x, b), change=link(x, b) - link(x, a), lo=lo, hi=hi, p=p_value, same_wards=link(a, b), same_lo=same_lo, same_hi=same_hi)


def closing_delay(state, ctx, days_late, recheck):
    ps, cov = state["ps"], ctx["cov"]
    late = state["repair"] + int(days_late)
    still_open = recheck.open_complaints(state["cday"], late, state["cell_idx"], C.SIM_DAYS, state["ncell"])
    q = 1.0 - np.exp(-C.SIM_FA_PER_KM * cov["Lbar_m"] / 1000.0)
    post = recheck.posterior([(ps["n_pass"], ps["n_seen"], q)], C.SIM_DETECT_PER_PASS, np.full(state["ncell"], C.MAP_PRIOR), C.MAP_Q_FLOOR, C.MAP_ODDS_CLIP,
                             (still_open * math.log(C.COMPLAINT_LR)).astype(np.float32))
    flags = (post >= ctx["theta"]) & (ctx["route_cell"] | still_open.any(axis=0))[None, :]
    return int((flags & (state["count"] == 0)).sum())


def ranked_cheapest_first(score, cost, ids, budget, cap):
    order = np.lexsort((np.asarray(ids), np.asarray(cost), -np.asarray(score)))
    return S._walk(order, np.asarray(cost), budget, cap)


def tie_gains(score, cost, ids, budget, cap, solver_total):
    file_order = int(score[S.ranked_list(score, cost, ids, budget, cap)].sum())
    cheapest = int(score[ranked_cheapest_first(score, cost, ids, budget, cap)].sum())
    if min(file_order, cheapest) <= 0:
        raise ValueError("the ranked list repairs nothing")
    return dict(file_order=solver_total / file_order - 1, cheapest_first=solver_total / cheapest - 1, different_scores=int(len(np.unique(score))))


def block_interval(x, y, blocks, n_boot, seed):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, blocks = np.asarray(x, float)[ok], np.asarray(y, float)[ok], np.asarray(blocks)[ok]
    groups = [np.flatnonzero(blocks == b) for b in np.unique(blocks)]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        i = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        out.append(FS.spearman_rows(x[i][None], y[i][None])[0])
    lo, hi, p, _ = FS.interval(out, 0.95)
    return lo, hi, p

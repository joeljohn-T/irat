import numpy as np

from irat import config as C


def to_int_scores(score, scale=None):
    scale = C.SCORE_SCALE if scale is None else scale
    return np.rint(np.asarray(score, dtype=float) * scale).astype(np.int64)


def to_int_costs(cost):
    return np.ceil(np.asarray(cost, dtype=float) - 1e-9).astype(np.int64)


def budget_from_share(total_cost, share):
    return int(np.floor(total_cost * share))


def _walk(order, cost, budget, cap):
    left, taken = int(budget), []
    for i in order:
        if len(taken) >= cap:
            break
        if cost[i] <= left:
            taken.append(int(i))
            left -= int(cost[i])
    sel = np.zeros(len(cost), dtype=bool)
    sel[taken] = True
    return sel


def ranked_list(score, cost, ids, budget, cap):
    order = np.lexsort((np.asarray(ids), -np.asarray(score)))
    return _walk(order, np.asarray(cost), budget, cap)


def greedy_ratio(score, cost, ids, budget, cap):
    cost = np.asarray(cost)
    ratio = np.divide(np.asarray(score, dtype=float), cost, out=np.zeros(len(cost)), where=cost > 0)
    order = np.lexsort((np.asarray(ids), -ratio))
    return _walk(order, cost, budget, cap)


def cpsat_solve(score, cost, budget, cap, hint=None, time_s=None, workers=None):
    from ortools.sat.python import cp_model
    score, cost = np.asarray(score, dtype=np.int64), np.asarray(cost, dtype=np.int64)
    n = len(score)
    if n == 0 or budget <= 0 or cap <= 0:
        return np.zeros(n, dtype=bool), dict(status="EMPTY", objective=0, bound=0, gap=0.0, seconds=0.0)
    m = cp_model.CpModel()
    x = [m.NewBoolVar(f"x{i}") for i in range(n)]
    m.Add(sum(int(cost[i]) * x[i] for i in range(n)) <= int(budget))
    m.Add(sum(x) <= int(cap))
    m.Maximize(sum(int(score[i]) * x[i] for i in range(n)))
    if hint is not None:
        for i in range(n):
            m.AddHint(x[i], int(bool(hint[i])))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = float(C.CPSAT_TIME_S if time_s is None else time_s)
    s.parameters.num_workers = int(workers or 0)
    s.parameters.random_seed = 1
    status = s.Solve(m)
    name = s.StatusName(status)
    if name not in ("OPTIMAL", "FEASIBLE"):
        return np.zeros(n, dtype=bool), dict(status=name, objective=0, bound=0, gap=float("nan"), seconds=s.WallTime())
    sel = np.array([s.Value(v) == 1 for v in x])
    obj, bound = s.ObjectiveValue(), s.BestObjectiveBound()
    gap = 0.0 if obj == bound else (bound - obj) / max(1.0, abs(obj))
    return sel, dict(status=name, objective=int(round(obj)), bound=float(bound), gap=float(gap), seconds=float(s.WallTime()))


def brute_force_best(score, cost, budget, cap):
    n = len(score)
    best, best_set = -1, None
    for mask in range(1 << n):
        idx = [i for i in range(n) if mask >> i & 1]
        if len(idx) > cap or sum(int(cost[i]) for i in idx) > budget:
            continue
        v = sum(int(score[i]) for i in idx)
        if v > best:
            best, best_set = v, idx
    return best, best_set


def binding(sel, cost, budget, cap):
    sel = np.asarray(sel, dtype=bool)
    cost = np.asarray(cost)
    crew = cap > 0 and int(sel.sum()) >= cap
    rest = cost[~sel]
    money = rest.size > 0 and (int(budget) - int(cost[sel].sum())) < int(rest.min())
    names = [n for n, f in (("crew", crew), ("budget", money)) if f]
    return "+".join(names) if names else "all taken"


def outcome(sel, score_int, cost_int, repair_mm, ward, zone, severity):
    sel = np.asarray(sel, dtype=bool)
    n = int(sel.sum())
    deep = np.isin(np.asarray(repair_mm), C.DEEP_REPAIR_MM)
    zones = np.asarray(zone)
    zshare = {}
    for z in np.unique(zones):
        m = zones == z
        zshare[str(z)] = float(sel[m].sum() / m.sum()) if m.sum() else float("nan")
    return dict(
        repaired=n,
        total_score=int(np.asarray(score_int)[sel].sum()),
        spent=int(np.asarray(cost_int)[sel].sum()),
        deep_repaired=int((sel & deep).sum()),
        mean_severity=float(np.asarray(severity)[sel].mean()) if n else float("nan"),
        wards_with_repair=int(len(np.unique(np.asarray(ward)[sel]))) if n else 0,
        zone_share=zshare,
    )


def exit_verdict(or_score, ranked_score, or_deep, ranked_deep, min_gain):
    if ranked_score <= 0:
        return "NOT COMPUTED"
    gain = (or_score - ranked_score) / ranked_score
    if gain >= min_gain:
        return "OR-TOOLS WORTH IT" if or_deep >= ranked_deep else "TRADE-OFF"
    return "RANKED LIST IS ENOUGH"

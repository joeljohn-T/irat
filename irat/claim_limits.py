import numpy as np
import pandas as pd
from scipy.stats import chi2

from . import fairness_run as FR
from . import fairness_stats as FS
from . import ordinary_roads as O
from . import tracking as tk

HALF_LIVES = (3, 6, 9, 12, 18, 24, 36, 48)
WARD_HALF_LIVES = (1, 2, 3, 4, 6, 9, 12, 18, 24)
SHIFT_RUNS = 1000
SHIFT_SEED = 65
SHIFT_MIN_S = 2.0
CLIP_BOOT_RUNS = 10_000
BLOCK_COUNTS = (15, 20, 30, 40)
BLOCK_GROUPINGS = 12
BLOCK_SEED = 65
SEARCH_STEPS = 80


def month_number(ym):
    return int(ym[:4]) * 12 + int(ym[5:7]) - 1


def month_matrix(rows, unit, month, value):
    first, last = rows[month].min(), rows[month].max()
    months = [str(p) for p in pd.period_range(first, last, freq="M")]
    if rows.duplicated([unit, month]).any():
        raise ValueError("a unit has two rows for one month")
    wide = rows.pivot(index=unit, columns=month, values=value).reindex(columns=months)
    present = wide.notna()
    if not (present.all() | ~present.any()).all():
        raise ValueError("a month has counts for some units only")
    return wide


def recency_mean(counts, half_life):
    if half_life <= 0:
        raise ValueError("the half-life must be positive")
    counts = np.asarray(counts, float)
    keep = 0.5 ** (1.0 / half_life)
    top, bottom = np.zeros(counts.shape[0]), 0.0
    out = np.full((counts.shape[0], counts.shape[1] + 1), np.nan)
    for t in range(counts.shape[1]):
        there = np.isfinite(counts[:, t]).all()
        top = keep * top + (counts[:, t] if there else 0.0)
        bottom = keep * bottom + there
        if bottom > 0:
            out[:, t + 1] = top / bottom
    return out


def season_level(counts, months):
    counts = np.asarray(counts, float)
    city = counts.sum(axis=0)
    calendar = np.array([month_number(m) % 12 for m in months] + [(month_number(months[-1]) + 1) % 12])
    out = np.full(len(calendar), np.nan)
    for t in range(1, len(calendar)):
        past = np.isfinite(city[:t])
        same = past & (calendar[:t] == calendar[t])
        if same.any() and city[:t][past].sum() > 0:
            out[t] = city[:t][same].mean() / city[:t][past].mean()
    return out


def last_year_level(counts, months):
    city = np.asarray(counts, float).sum(axis=0)
    out = np.full(len(months) + 1, np.nan)
    for t in range(12, len(months) + 1):
        year = city[t - 12:t]
        if np.isfinite(year).all() and year.sum() > 0:
            out[t] = year[0] / year.mean()
    return out


def rule_scores(wide, half_life, season):
    values = recency_mean(wide.to_numpy(float), half_life)
    if season:
        values = values * season_level(wide.to_numpy(float), list(wide.columns))[None, :]
    return pd.DataFrame(values[:, :-1], index=wide.index, columns=wide.columns)


def look_up(table, units, months):
    row, col = table.index.get_indexer(units), table.columns.get_indexer(months)
    if (row < 0).any() or (col < 0).any():
        raise ValueError("a row has no score")
    out = table.to_numpy(float)[row, col]
    if not np.isfinite(out).all():
        raise ValueError("a score is missing")
    return out


def shift_tracks(tracks, lo, hi, by):
    length = hi - lo
    if length <= 0:
        raise ValueError("the stretch has no length")
    out = []
    for t in tracks:
        start = lo + (t["t0"] - lo + by) % length
        out.append(dict(t, t0=start, t1=start + t["t1"] - t["t0"]))
    return out


def hits(tracks, holes, a, b, tol, rule="any"):
    on = set(tk.assign(tracks, holes, tol=tol, use_place=True, place_rule=rule).values())
    return sum(h["sure"] and O.owns(h, a, b) and h["pothole_id"] in on for h in holes)


def chance_hits(stretches, tol, runs, seed, least=SHIFT_MIN_S):
    rng = np.random.default_rng(seed)
    out = np.zeros(runs, dtype=int)
    for s in stretches:
        length = s["hi"] - s["lo"]
        if length <= 2 * least:
            raise ValueError("the stretch is too short to shift")
        for i, by in enumerate(rng.uniform(least, length - least, runs)):
            out[i] += hits(shift_tracks(s["tracks"], s["lo"], s["hi"], by), s["holes"], s["a"], s["b"], tol)
    return out


def above_chance(found, chance, total):
    return float("nan") if total <= chance else (found - chance) / (total - chance)


def group_ratio(top, bottom, runs, seed, conf):
    d = {i: dict(top=t, bottom=b) for i, (t, b) in enumerate(zip(top, bottom))}
    lo, hi, skipped = O.interval(d, "top", "bottom", runs, seed, conf)
    return dict(top=float(np.sum(top)), bottom=float(np.sum(bottom)), value=tk.ratio(float(np.sum(top)), float(np.sum(bottom))), low=lo, high=hi, groups=len(d), skipped=skipped)


def count_interval(events, exposure, conf):
    if events < 0 or exposure <= 0:
        raise ValueError("bad count or exposure")
    tail = (1 - conf) / 2
    low = 0.0 if events == 0 else chi2.ppf(tail, 2 * events) / 2
    return float(low / exposure), float(chi2.ppf(1 - tail, 2 * events + 2) / 2 / exposure)


def leave_one_out(top, bottom):
    top, bottom = np.asarray(top, float), np.asarray(bottom, float)
    rest = bottom.sum() - bottom
    if (rest <= 0).any():
        raise ValueError("nothing is left when one group is taken out")
    return (top.sum() - top) / rest


def price_choice(score, cost, ids, price, cap):
    net = np.asarray(score, float) - price * np.asarray(cost, float)
    order = np.lexsort((np.asarray(ids), -net))
    order = order[net[order] > 0][:cap]
    sel = np.zeros(len(net), dtype=bool)
    sel[order] = True
    return sel


def price_rule(score, cost, ids, budget, cap, steps=SEARCH_STEPS):
    score, cost = np.asarray(score, float), np.asarray(cost, float)
    if (cost <= 0).any():
        raise ValueError("every cost must be positive")
    sel = price_choice(score, cost, ids, 0.0, cap)
    if cost[sel].sum() <= budget:
        return sel, 0.0
    low, high = 0.0, float((score / cost).max())
    for _ in range(steps):
        mid = (low + high) / 2
        if cost[price_choice(score, cost, ids, mid, cap)].sum() <= budget:
            high = mid
        else:
            low = mid
    return price_choice(score, cost, ids, high, cap), high


def neighbour_blocks(wards, pairs, n_blocks, rng):
    wards = np.asarray(wards)
    if not 1 <= n_blocks <= len(wards):
        raise ValueError("bad number of blocks")
    at = {w: i for i, w in enumerate(wards.tolist())}
    near = [[] for _ in wards]
    for a, b in pairs:
        if a in at and b in at and a != b:
            near[at[a]].append(at[b])
            near[at[b]].append(at[a])
    block = np.full(len(wards), -1)
    block[rng.choice(len(wards), n_blocks, replace=False)] = np.arange(n_blocks)
    size = np.ones(n_blocks)
    while (block < 0).any():
        edge = {}
        for i in np.flatnonzero(block < 0):
            for j in near[i]:
                if block[j] >= 0:
                    edge.setdefault(int(block[j]), set()).add(int(i))
        if not edge:
            left = np.flatnonzero(block < 0)
            block[left] = rng.integers(0, n_blocks, len(left))
            break
        smallest = min(size[k] for k in edge)
        k = int(rng.choice([k for k in sorted(edge) if size[k] == smallest]))
        block[int(rng.choice(sorted(edge[k])))] = k
        size[k] += 1
    return block


def block_draws(block, runs, rng):
    groups = [np.flatnonzero(block == k) for k in np.unique(block)]
    return [np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))]) for _ in range(runs)]


def gap_change(x, before, after, draws):
    def rho(i):
        return float(FS.spearman_rows(x[i][None], after[i][None])[0] - FS.spearman_rows(x[i][None], before[i][None])[0])

    return rho(np.arange(len(x))), np.array([rho(i) for i in draws])


def ward_shares(table, wards, count):
    g = {m: t.set_index("ward_no").reindex(wards) for m, t in table.groupby("mode")}
    pot = g["C0"]["potholes"].to_numpy(float)
    if not np.array_equal(pot, g["F0"]["potholes"].to_numpy(float)):
        raise ValueError("potholes per ward differ between modes")
    return pot, {m: FR.known_share(pot, g[m][count].to_numpy(float)) for m in ("C0", "F0")}

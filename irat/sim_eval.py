"""
IRAT major project | Phase 4 | scoring the test seeds (script 22): the settings taken from the tuning seeds, the
one-at-a-time sweeps, intervals over seeds, the exit rule and the break-even false alarm rate.

Exit rule (fixed before any test seed is read): on route cells, the map is compared with each baseline seed by seed on
config.EVAL_METRICS (all lower is better). A metric is better if the whole interval of (map - baseline) is below 0 and
worse if it is above 0.
  WIN   at least one better, none worse          LOSE  at least one worse, none better
  MIXED some better, some worse                  TIE   neither
  UNDECIDED  an interval could not be computed (fewer than 2 seeds)
"""
import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd

from irat import config as C
from irat import sim_passes as P

FLAG_ALL = 0.0      # a map threshold of 0 flags every route cell every day: the reference "flag everything"
BASELINES = ("B1", "B2")
REPORTED = ("fa_cell_days", "flagged_cell_days", "appear_median", "appear_never", "detect_route_median",
            "detect_route_never", "detect_all_never", "repair_median", "repair_median_cens", "repair_never")


# ---------------- settings chosen on the tuning seeds ----------------
def parse_param(method, text):
    """'0.5' -> 0.5 for the map and B1, '(4.0, 5)' -> (4.0, 5) for B2."""
    value = ast.literal_eval(str(text))
    if method == "B2":
        theta, n = value
        return float(theta), int(n)
    return float(value)


def chosen_settings(chosen, grid_table):
    """chosen: summary_21['chosen']; grid_table: tuning_grid.csv. Returns {method: (param, matched)}. A baseline that
    reached no setting near the target (None) is run at its setting with the fewest false alarm cell-days (ties: the
    stricter one) and marked not matched."""
    out = {}
    for method in ("map",) + BASELINES:
        if chosen.get(method) is not None:
            out[method] = (parse_param(method, chosen[method]), True)
            continue
        if method == "map":
            raise ValueError("the map has no chosen threshold")
        sub = grid_table[grid_table["method"] == method]
        if sub.empty:
            raise ValueError(f"no tuning rows for {method}")
        mean = sub.groupby("param")["fa_cell_days"].mean()
        best = min(mean.index, key=lambda p: (mean[p], _neg(parse_param(method, p))))
        out[method] = (parse_param(method, best), False)
    return out


def _neg(param):
    return tuple(-x for x in param) if isinstance(param, tuple) else (-param,)


def grid_for(settings, map_only=False):
    grid = dict(map=[settings["map"][0], FLAG_ALL])
    if not map_only:
        grid["b1"] = [settings["B1"][0]]
        grid["b2"] = [settings["B2"][0]]
    return grid


def label_methods(table):
    """The map at threshold 0 is renamed 'flag_all'."""
    t = table.copy()
    is_map = t["method"] == "map"
    t.loc[is_map & (pd.to_numeric(t["param"].where(is_map), errors="coerce") == FLAG_ALL), "method"] = "flag_all"
    return t


# ---------------- the sweeps ----------------
def variants():
    """[(name, overrides of sim_run.default_cfg, source)]. source None: all methods are run. source = a variant name: only
    the map differs from that variant (same potholes and passes), so the baseline rows are copied from it."""
    central_fa = C.SIM_FA_PER_KM
    out = [("central", {}, None)]
    out += [(f"res{r}", dict(res=r), None) for r in C.SIM_RESOLUTIONS if r != C.H3_RESOLUTION]
    out += [(f"share{s * 100:g}", dict(share=s), None) for s in C.SIM_EQUIPPED_SWEEP if s != C.SIM_EQUIPPED_SHARE]
    out += [(f"prior{p:g}", dict(prior=p), "central") for p in C.MAP_PRIOR_SWEEP if p != C.MAP_PRIOR]
    for r in C.SIM_FA_BREAKEVEN_GRID:
        if r != central_fa:
            out.append((f"fa{r:g}", dict(fa=r), None))
            out.append((f"fa{r:g}_map_believes{central_fa:g}", dict(fa=r, map_fa=central_fa), f"fa{r:g}"))
    out.append(("d_upper", dict(d=C.SIM_DETECT_UPPER), None))
    out += [(f"gps{g:g}", dict(gps_sd=g), None) for g in C.SIM_GPS_SWEEP if g != C.SIM_GPS_SD_M]
    out += [(f"repair{m:g}", dict(repair_median=m), None) for m in C.SIM_REPAIR_MEDIAN_SWEEP if m != C.SIM_REPAIR_MEDIAN_DAYS]
    out += [(f"arrival{a:g}", dict(arrival_scale=a), None) for a in C.SIM_ARRIVAL_SWEEP if a != C.SIM_ARRIVAL_SCALE]
    out += [(f"monsoon{m:g}", dict(monsoon_mult=m), None) for m in C.SIM_MONSOON_SWEEP if m != C.SIM_MONSOON_MULT]
    out.append(("repeat_lookalikes", dict(repeat_share=C.SIM_REPEAT_SENS_SHARE), None))
    out.append(("P1", dict(mode="P1"), None))
    return out


def ensure_jitter(res, sd, pieces, sim_dir):
    """Make the GPS error table of (res, sd) if script 20 did not (it only makes the central sd). Same method as script 20."""
    sim_dir = Path(sim_dir)
    path = sim_dir / f"jitter_res{res}_sd{sd:g}.csv.gz"
    if path.exists():
        return path
    trips = pd.read_csv(sim_dir / "piece_trips.csv.gz")
    if not (trips["piece_id"].to_numpy() == pieces["piece_id"].to_numpy()).all():
        raise ValueError("piece order differs from piece_trips")
    idx = np.flatnonzero(trips[["T_wd", "T_sat", "T_sun"]].to_numpy(float).sum(axis=1) > 0)
    cells = pieces[f"cell_res{res}"].to_numpy(dtype=object)
    stay, alt = P.jitter_stay(pieces["lat"].to_numpy()[idx], pieces["lon"].to_numpy()[idx], cells[idx], sd, res, C.UTM_BENGALURU)
    tmp = sim_dir / f"tmp_{path.name}"
    pd.DataFrame({"piece_id": pieces["piece_id"].to_numpy()[idx], "stay": stay.round(4), "alt_cell": alt}).to_csv(tmp, index=False)
    tmp.replace(path)
    return path


# ---------------- intervals, verdicts, break-even ----------------
def mean_ci(values, conf=C.EVAL_CONF):
    """(mean, low, high) with a Student t interval over seeds. Missing values are dropped; fewer than 2 gives no interval."""
    from scipy.stats import t
    x = np.asarray(values, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (math.nan, math.nan, math.nan)
    m = float(x.mean())
    if len(x) < 2:
        return (m, math.nan, math.nan)
    half = float(t.ppf(0.5 + conf / 2, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))
    return (m, m - half, m + half)


def paired(table, a, b, metric, conf=C.EVAL_CONF):
    """Interval of metric(a) - metric(b), seed by seed."""
    x = table[table["method"] == a].set_index("seed")[metric].astype(float)
    y = table[table["method"] == b].set_index("seed")[metric].astype(float)
    if set(x.index) != set(y.index):
        raise ValueError(f"{a} and {b} were not scored on the same seeds")
    return mean_ci((x - y.reindex(x.index)).to_numpy(), conf)


def verdict(diffs):
    """diffs: {metric: (mean, low, high)} of map - baseline. See the exit rule at the top."""
    if any(math.isnan(lo) or math.isnan(hi) for _, lo, hi in diffs.values()):
        return "UNDECIDED"
    better = any(hi < 0 for _, _, hi in diffs.values())
    worse = any(lo > 0 for _, lo, _ in diffs.values())
    return {(True, False): "WIN", (False, True): "LOSE", (True, True): "MIXED", (False, False): "TIE"}[(better, worse)]


def breakeven(rates, diffs):
    """The false alarm rate at which the mean of (map - baseline) reaches 0, i.e. the map stops being better.
    Linear in log(rate) between grid points; the first crossing counts. Returns (kind, rate): 'at' a crossing,
    'never_better' (not better already at the lowest rate) or 'still_better' (better up to the highest rate)."""
    rates, diffs = list(map(float, rates)), list(map(float, diffs))
    if len(rates) != len(diffs) or not rates or any(r <= 0 for r in rates) or rates != sorted(set(rates)):
        raise ValueError("rates must be positive, rising and one per difference")
    if any(math.isnan(d) for d in diffs):
        return ("unknown", math.nan)
    if diffs[0] >= 0:
        return ("never_better", rates[0])
    for i in range(1, len(rates)):
        if diffs[i] >= 0:
            d0, d1 = diffs[i - 1], diffs[i]
            x0, x1 = math.log(rates[i - 1]), math.log(rates[i])
            return ("at", math.exp(x0 + (-d0) / (d1 - d0) * (x1 - x0)))
    return ("still_better", rates[-1])


def precision(fa_cell_days, flagged_cell_days):
    """Share of flagged cell-days that really hold a pothole."""
    return math.nan if flagged_cell_days <= 0 else 1.0 - fa_cell_days / flagged_cell_days


# ---------------- tables ----------------
def method_table(table):
    """One row per method and metric: mean and interval over the seeds."""
    rows = []
    for method, g in table.groupby("method", sort=False):
        for metric in REPORTED:
            m, lo, hi = mean_ci(g[metric].to_numpy())
            rows.append(dict(method=method, metric=metric, mean=m, low=lo, high=hi, seeds=len(g)))
    return pd.DataFrame(rows)


def compare_table(table):
    """One row per baseline and exit metric, with the verdict of that baseline."""
    rows = []
    for base in BASELINES:
        diffs = {metric: paired(table, "map", base, metric) for metric in C.EVAL_METRICS}
        v = verdict(diffs)
        rows += [dict(baseline=base, metric=k, diff=d[0], low=d[1], high=d[2], verdict=v) for k, d in diffs.items()]
    return pd.DataFrame(rows)


def breakeven_table(compare_by_variant, map_believes=None):
    """compare_by_variant: {variant name: compare_table}. map_believes None: the map knows the true rate; otherwise the
    map keeps believing that rate. Uses the grid points that have been run."""
    names = {}
    for r in C.SIM_FA_BREAKEVEN_GRID:
        if r == C.SIM_FA_PER_KM:
            name = "central"
        elif map_believes is None:
            name = f"fa{r:g}"
        else:
            name = f"fa{r:g}_map_believes{map_believes:g}"
        if name in compare_by_variant:
            names[r] = name
    rows = []
    if len(names) < len(C.SIM_FA_BREAKEVEN_GRID):
        return pd.DataFrame(rows)
    for base in BASELINES:
        for metric in C.EVAL_METRICS:
            diffs = []
            for r in sorted(names):
                t = compare_by_variant[names[r]]
                diffs.append(float(t[(t["baseline"] == base) & (t["metric"] == metric)]["diff"].iloc[0]))
            kind, rate = breakeven(sorted(names), diffs)
            rows.append(dict(map_belief="true rate" if map_believes is None else f"{map_believes:g}", baseline=base,
                             metric=metric, kind=kind, rate_per_km=rate))
    return pd.DataFrame(rows)

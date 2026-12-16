# ---------------------------------------------------------------------------
# IRAT major project | Phase 4 (simulator and map) | Tier 2 | script 21
#
# WHAT IT DOES
#   Builds the self-updating map and the two baselines and TUNES them on the 5 tuning seeds only (config.SIM_SEEDS_TUNE).
#   No test seed is read here; script 22 scores the test seeds once with the settings chosen here.
#   Map   : per route cell, odds of a pothole; a pass with a detection x d/q, a pass without x (1-d)/(1-q); empty
#           passes count; q floored, odds clipped; cell flagged when the posterior >= threshold.
#   B1    : the minor project's method (decayed detection count, HDBSCAN 3/3 on cell centres, noise dropped); flagged
#           when the score >= threshold. It never clears a cell by itself.
#   B2    : B1 and a cell's detections are cleared after N passes in a row without a detection.
#   Matching: the target is the map's false alarm cell-days at posterior threshold config.MATCH_FA_THRESHOLD (0.5), mean
#   of the tuning seeds. The map keeps that threshold; B1 and B2 take, among their settings with false alarm cell-days
#   at most 10% above the target, the one with the shortest repair detection delay.
#   Metrics (route cells only; one simulated year, daily steps):
#     false alarm cell-days   route cell flagged on a day with no pothole in it
#     cell-appearance delay   a route cell with no visible pothole gets one: days until the cell is flagged
#     detection delay         per new pothole that a bus can cover: days until its cell is flagged (median, P90, never)
#     repair detection delay  the last pothole of a flagged cell is repaired: days until the flag is dropped
#   Writes results/phase4_21_map/: tuning_grid.csv (every setting, every seed), tuning_matched.csv, summary_21.json.
#   The false alarm rate per km is PROVISIONAL (config.SIM_FA_PER_KM) until the 06f eye check is read: these are
#   development numbers, not results.
#
# HOW TO RUN (laptop, D:\irat-major, inside .venv; needs scripts 17 to 20 run first)
#   python scripts\21_sim_map.py            full tuning on 5 seeds, 2 processes; about 30 to 60 minutes
#   python scripts\21_sim_map.py --quick    1 seed, 2 settings for B1 and for B2; about 2 minutes
#
# EXPECTED
#   ALL CHECKS PASSED, a table with one row per method at the matched setting. Read: does B1 reach the map's false
#   alarm level at all, and the repair detection delay of each method.
#
# PASTE BACK
#   Everything from "SUMMARY" to the end.
# ---------------------------------------------------------------------------
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C  # noqa: E402
from irat import sim_map as M  # noqa: E402
from irat import sim_run as R  # noqa: E402

RES_DIR = C.RESULTS / "phase4_21_map"
TOL = 0.10
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def grids(quick):
    if quick:
        return dict(map=list(C.MAP_THRESHOLD_GRID), b1=[1.0, 4.0], b2=[(1.0, 5), (4.0, 5)])
    return dict(map=list(C.MAP_THRESHOLD_GRID), b1=list(C.B1_THRESHOLD_GRID),
                b2=[(th, n) for th in C.B2_THRESHOLD_GRID for n in C.B2_CLEAR_GRID])


def main():
    t_all = time.time()
    quick = "--quick" in sys.argv
    seeds = [C.SIM_SEEDS_TUNE[0]] if quick else list(C.SIM_SEEDS_TUNE)
    check(set(seeds) <= set(C.SIM_SEEDS_TUNE) and not set(seeds) & set(C.SIM_SEEDS_TEST), f"only tuning seeds are used: {seeds}")
    RES_DIR.mkdir(parents=True, exist_ok=True)
    cfg = R.default_cfg()
    print(f"settings: res {cfg['res']}, {cfg['mode']}, {cfg['share'] * 100:g}% equipped, d {cfg['d']:.3f}, r {cfg['fa']} per km (PROVISIONAL), prior {cfg['prior']}, GPS sd {cfg['gps_sd']} m")
    g = grids(quick)
    print(f"{len(seeds)} seed(s); settings per seed: map {len(g['map'])}, B1 {len(g['b1'])}, B2 {len(g['b2'])}" + ("   [QUICK]" if quick else ""))
    t0 = time.time()
    table = R.run_many(seeds, cfg, g, workers=1 if quick else 2)
    print(f"runs done in {(time.time() - t0) / 60:.1f} min")
    table.to_csv(RES_DIR / "tuning_grid.csv", index=False)

    mean = table.groupby(["method", "param"], as_index=False).mean(numeric_only=True)
    mp = mean[mean["method"] == "map"].copy()
    mp["theta"] = mp["param"].astype(float)
    mp = mp.sort_values("theta")
    check((np.diff(mp["fa_cell_days"].to_numpy()) <= 1e-9).all(), "map: false alarm cell-days never rise when the threshold rises")
    b1 = mean[mean["method"] == "B1"].copy()
    b1["theta"] = b1["param"].astype(float)
    b1 = b1.sort_values("theta")
    check((np.diff(b1["fa_cell_days"].to_numpy()) <= 1e-9).all(), "B1: false alarm cell-days never rise when the threshold rises")
    target_row = mp[np.isclose(mp["theta"], C.MATCH_FA_THRESHOLD)]
    check(len(target_row) == 1 and float(target_row["fa_cell_days"].iloc[0]) > 0, "the target (map false alarm cell-days at threshold 0.5) exists and is above 0")
    target = float(target_row["fa_cell_days"].iloc[0])
    check(float(mp["flagged_cell_days"].max()) > 0, "the map flags something")
    pick, _ = R.pick_matched(table, target, TOL)
    print(f"target false alarm cell-days (map at threshold {C.MATCH_FA_THRESHOLD}, mean of {len(seeds)} seed(s)): {target:,.0f}")
    lowest = {m: float(mean[mean['method'] == m]['fa_cell_days'].min()) for m in ("B1", "B2")}
    rows = []
    for meth, p in (("map", str(C.MATCH_FA_THRESHOLD)), ("B1", pick["B1"]), ("B2", pick["B2"])):
        if p is None:
            print(f"   {meth}: no setting reaches the target (lowest false alarm cell-days {lowest[meth]:,.0f}); shown at its lowest")
            sub = mean[mean["method"] == meth].sort_values("fa_cell_days").iloc[[0]]
        else:
            sub = mean[(mean["method"] == meth) & (mean["param"] == str(p))]
        rows.append(sub.assign(matched=p is not None))
    out = pd.concat(rows, ignore_index=True)
    cols = ["method", "param", "matched", "fa_cell_days", "flagged_cell_days", "appear_n", "appear_median", "appear_p90", "appear_never",
            "detect_route_median", "detect_route_p90", "detect_route_never", "detect_all_never", "repair_n", "repair_median", "repair_p90", "repair_never"]
    out[cols].to_csv(RES_DIR / "tuning_matched.csv", index=False)
    check(len(out) == 3 and out["fa_cell_days"].notna().all(), "one matched row per method")

    summary = dict(script="21", seeds=seeds, quick=quick, settings={k: v for k, v in cfg.items()}, target_fa_cell_days=round(target, 1),
                   chosen={k: (None if v is None else str(v)) for k, v in pick.items()}, lowest_fa_baselines={k: round(v, 1) for k, v in lowest.items()},
                   problems=problems, labels="provisional r; development numbers on tuning seeds only; simulated, not measured")
    (RES_DIR / "summary_21.json").write_text(json.dumps(summary, indent=2, default=str))

    pd.set_option("display.width", 220)
    print("\nSUMMARY (21)  map and baselines tuned on the tuning seeds  [SIMULATED; r PROVISIONAL; development numbers]")
    show = out[cols].copy()
    for c in show.columns[3:]:
        show[c] = show[c].astype(float).round(2)
    print(show.to_string(index=False))
    print("map: false alarm cell-days and repair delay by threshold:")
    print(mp[["theta", "fa_cell_days", "flagged_cell_days", "appear_median", "appear_never", "repair_median", "repair_never"]].round(2).to_string(index=False))
    print(f"minutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

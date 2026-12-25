import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import fair_baselines as F
from irat import real_rates as Q
from irat import spot_test as T
from irat import spots as K
from irat import spots_fast as X

OUT = K.RESULTS
CURVES = OUT / "tuning_63.csv"
LOCK = OUT / "lock_63.json"
SEED = 1
SHARES = K.FIXED_SHARES
MAIN = K.MAIN_FIXED
KEEP = ("false_share", "found_share", "flagged_share", "detect_route_never", "repair_never")
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text, flush=True)
    if not ok:
        problems.append(text)
    return ok


def job(share):
    inp, trips = T.load()
    t0 = time.time()
    rows, info = one_share(SEED, share, inp, trips, K.CHECKS, K.CHECK_ERRORS)
    print(f"  share {share:.0%} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return rows, info, problems


def one_share(seed, share, inp, trips, checks, errors):
    cfg = Q.config_of(dict(pair="main", mode="P2"))
    year = Q.RealYear(seed, cfg, inp, share)
    truth, d_each = T.truth_of(seed, cfg, inp, year.cov)
    same = np.array_equal(truth["appear_day"], year.appear) and np.array_equal(truth["repair_day"], year.repair)
    check(same, f"share {share:.0%}: the same potholes as script 61")
    roads = K.Roads(inp, year.cov, trips)
    spot = K.SpotYear(seed, share, cfg, inp, roads, year, truth, d_each)
    expected = float((spot.rate * roads.trips.sum(axis=1)).sum())
    wanted = float(cfg["fa"] * (year.cov["N"].sum(axis=0) * year.cov["Lbar_m"]).sum() / 1000.0)
    check(abs(expected / (wanted * (1 - spot.lost)) - 1) < 1e-6 and spot.lost < 0.05, f"share {share:.0%}: false alarms per bus km kept, {spot.lost:.1%} of bus km has no road piece")
    bus_km = float((spot.n_pass.sum(axis=0) * spot.rate).sum() / cfg["fa"])
    quiet = ~spot.hole
    seen = float(spot.n_seen[quiet].sum() / (np.where(quiet, spot.n_pass, 0).sum(axis=0) * spot.rate).sum() * cfg["fa"])
    check(abs(seen / cfg["fa"] - 1) < 0.15, f"share {share:.0%}: {seen:.2f} false alarms per bus km on spots without a pothole ({cfg['fa']:.2f} asked)")
    stock = inp.standing / roads.km_all
    rows = []
    for theta in C.RATE_MAP_GRID:
        r = year.line("map_fixed", theta)
        rows.append(dict({k: r[k] for k in KEEP}, method="M0 cell map", share=share, theta=theta))
    for clip in K.CLIPS:
        thetas = [x for x in K.GRID if x / (1 - x) <= clip]
        spots = X.Candidates(X.map_score(spot, clip, stock), X.map_level(min(thetas)), spot.hole, roads.cell, roads.ncell)
        for theta in thetas:
            for per_day in checks:
                for error in errors if per_day else (0.0,):
                    shown, proven, log, both = X.scan(spots, X.map_level(theta), per_day, error, seed)
                    kinds = [("M1 spot map" if not per_day else "M2 spots and checks", shown, both[0])] + ([("M3 only checked spots", proven, both[1])] if per_day else [])
                    for name, cells, scores in kinds:
                        r = year.score_flags(cells)
                        rows.append(dict({k: r[k] for k in KEEP}, method=name, share=share, theta=theta, clip=clip, checks=per_day, error=error, **T.late(cells, year), **scores, **log))
    info = dict(share=share, spots=roads.n, look_alikes=spot.fixed_total, passes_per_spot_day=float(spot.n_pass.mean()), bus_km=bus_km, false_per_km=seen, new_pothole_spots_per_day=float((spot.hole[1:] & ~spot.hole[:-1]).sum() / (C.SIM_DAYS - 1)), median_rate=float(np.median(spot.rate)), pothole_spot_days=float(spot.hole.mean()), cells=int(year.route_cell.sum()),
                cells_with_look_alike=float(np.isin(np.flatnonzero(year.route_cell), np.unique(roads.cell[spot.fixed_here])).mean()), empty_cell_days=float(1 - year.info["full_share"]))
    return pd.DataFrame(rows), info


def trial(quick):
    if SEED not in C.SIM_SEEDS_TUNE:
        sys.exit("STOP: the trial may only use a tuning seed")
    shares = [MAIN] if quick else list(SHARES)
    with mp.get_context("spawn").Pool(min(2, len(shares))) as pool:
        done = pool.map(job, shares, chunksize=1)
    tables, infos = [d[0] for d in done], [d[1] for d in done]
    problems.extend(x for d in done for x in d[2])
    table = pd.concat(tables, ignore_index=True).assign(seed=SEED, label="Simulated, tuning seed 1 only")
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "trial_63.csv", index=False)
    table[["checks", "error"]] = table[["checks", "error"]].fillna(0)
    best = [dict(K.pick(g.to_dict("records"))) for _, g in table.groupby(["share", "method", "checks", "error"], sort=True)]
    pd.DataFrame(best).to_csv(OUT / "trial_best_63.csv", index=False)
    gate = next((r for r in best if r["share"] == MAIN and r["method"].startswith("M2") and r["checks"] == 100 and r["error"] == 0), None)
    found = gate["found_share"] if gate["reached"] else 0.0
    verdict = "USEFUL: go on" if found >= C.RATE_USEFUL_FOUND else "CLOSE: tune on seeds 1 to 5" if found >= 0.40 else "STOP AND TALK"
    (OUT / "trial_63.json").write_text(json.dumps(dict(script="63", stage="trial", seed=SEED, label="Simulated, not a result", worlds=infos, gate=gate, verdict=verdict, problems=problems), indent=2, default=float), encoding="utf-8")
    print("\nSUMMARY (63 trial)  [Simulated, tuning seed 1 only, not a result]")
    for i in infos:
        print(f"share {i['share']:.0%}: {i['spots']:,} spots, {i['look_alikes']:,} look-alikes, in {i['cells_with_look_alike']:.0%} of {i['cells']:,} cells; {i['passes_per_spot_day']:.1f} passes per spot and day, {i['new_pothole_spots_per_day']:.0f} spots a day gain a pothole")
    print(f"best setting inside a {C.RATE_BUDGET_MAIN:.0%} false alarm budget; found = pothole cell-days flagged")
    for r in best:
        text = f"found {r['found_share']:5.1%}, false {r['false_share']:5.1%}" if r["reached"] else f"cannot reach (lowest false {r['false_share']:5.1%})"
        late = "" if r["method"].startswith("M0") else f" | last 90 days: found {r['found_late']:.0%}, false {r['false_late']:.0%}"
        print(f"  {r['share']:4.0%} fixed | {r['method']:<22} | {int(r['checks']):3d} checks, {r['error']:.0%} wrong | {text}{late}")
    print(f"GATE (M2, 100 checks, 0% wrong, {MAIN:.0%} fixed): {verdict}")


def tune(stop_at):
    left = T.run("tune", list(C.SIM_SEEDS_TUNE), T.WORLDS, OUT, stop_at=stop_at)
    if left:
        print(f"{left} tuning runs left: run the same command again")
        return
    table = T.read_runs(OUT, "tune", C.SIM_SEEDS_TUNE, T.WORLDS)
    check(len(table) == len(T.WORLDS) * len(C.SIM_SEEDS_TUNE) * sum(len(T.grid_of(v[0])) for v in T.VARIANTS), f"{len(table):,} tuning rows, none missing")
    check(table.groupby("world")["false_per_km"].mean().sub(C.RATE_PAIRS["main"][1]).abs().max() < 0.15 * C.RATE_PAIRS["main"][1], "false alarms per km close to 6.7 at every fixed share")
    curves = T.curve_table(table)
    F.save_table(curves, CURVES)
    for world, picks in T.pick_all(curves).items():
        print(f"\n{world}  [Simulated, tuning seeds only, NOT a result]")
        for k, p in picks.items():
            print(f"  {k:<12} " + (f"found {p['found_share']:.1%}, false {p['false_share']:.1%}, setting {p['param']}" if p["param"] is not None else f"cannot reach the budget (lowest false {p['lowest_false_share']:.1%})"))


def lock():
    made = T.write_or_check_lock(LOCK, T.make_lock(CURVES), OUT)
    print(f"lock {'written' if made else 'is unchanged'}: {LOCK.name}")


def test(stop_at):
    if not LOCK.exists():
        sys.exit("STOP: no lock. Run: python scripts/63_spot_map.py lock")
    T.write_or_check_lock(LOCK, T.make_lock(CURVES), OUT)
    settings = json.loads(LOCK.read_text(encoding="utf-8"))["settings"]
    left = T.run("test", list(K.TEST_SEEDS), T.test_worlds(), OUT, settings, stop_at=stop_at)
    print(f"{left} test runs left: run the same command again" if left else "test runs complete: now run the step report")


def report():
    settings = json.loads(LOCK.read_text(encoding="utf-8"))["settings"]
    table = T.read_runs(OUT, "test", K.TEST_SEEDS, T.test_worlds())
    check(set(table["seed"]) == set(K.TEST_SEEDS) and not set(table["seed"]) & set(C.SIM_SEEDS_TUNE), "scored on seeds 261 to 280 only")
    check(not table.duplicated(["case", "method", "checks", "error", "seed"]).any(), "every method scored once per seed")
    methods, compare = T.method_table(table, settings), T.compare_table(table, settings)
    check((methods.loc[methods["status"] == "scored", "seeds"] == len(K.TEST_SEEDS)).all(), "20 seeds behind every number")
    F.save_table(table.assign(label="Simulated"), OUT / "test_rows_63.csv")
    F.save_table(methods, OUT / "methods_63.csv")
    F.save_table(compare, OUT / "compare_63.csv")
    main_rows = methods[((methods["checks"] == K.MAIN_CHECKS) & np.isclose(methods["error"], K.MAIN_ERROR)) | (methods["checks"] == 0)]
    print(f"\nSUMMARY (63)  [Simulated, 20 test seeds]  {K.MAIN_CHECKS} checks a day, {K.MAIN_ERROR:.0%} wrong; found / false = share of pothole / pothole-free cell-days flagged")
    for case, g in main_rows.groupby("case", sort=False):
        print(case)
        for r in g.to_dict("records"):
            print(f"  {r['method']:<4} {r['name']:<34} " + (f"found {r['found_share']:.1%} ({r['found_share_low']:.1%} to {r['found_share_high']:.1%}), false {r['false_share']:.1%} ({r['false_share_low']:.1%} to {r['false_share_high']:.1%}){'  USEFUL' if r['useful'] else ''}" if r["status"] == "scored" else r["status"]))
    print("M3 against the others, same checks:")
    part = compare[(compare["checks"] == K.MAIN_CHECKS) & np.isclose(compare["error"], K.MAIN_ERROR)].drop_duplicates(["case", "other"])
    for case, g in part.groupby("case", sort=False):
        print(f"  {case}: " + ", ".join(f"{o} {v}" for o, v in zip(g["other"], g["verdict"])))
    head = main_rows[(main_rows["case"] == T.MAIN) & (main_rows["method"] == "M3")].iloc[0]
    print(f"HEADLINE: M3 at {K.MAIN_FIXED:.0%} fixed finds {head['found_share']:.1%} at {head['false_share']:.1%} false: {'USEFUL' if head['useful'] else 'NOT USEFUL'}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["trial", "tune", "lock", "test", "report"])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--minutes", type=float)
    a = ap.parse_args()
    stop_at = None if a.minutes is None else time.time() + 60 * a.minutes
    OUT.mkdir(parents=True, exist_ok=True)
    dict(trial=lambda: trial(a.quick), tune=lambda: tune(stop_at), lock=lock, test=lambda: test(stop_at), report=report)[a.stage]()
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

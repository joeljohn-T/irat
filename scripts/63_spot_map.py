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
from irat import hard_misses as H
from irat import real_rates as Q
from irat import sim_run as R
from irat import sim_truth as S
from irat import spots as K

OUT = C.RESULTS / "phase9_63_spot_map"
SEED = 1
SHARES = (0.0, 0.36, 0.5, 0.97)
MAIN = 0.5
KEEP = ("false_share", "found_share", "flagged_share", "detect_route_never", "repair_never")
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text, flush=True)
    if not ok:
        problems.append(text)
    return ok


def truth_of(seed, cfg, inp, cov):
    mean = S.mean_from_median(cfg["repair_median"])
    rates = S.arrival_rates(inp.standing, mean, cfg["arrival_scale"], S.day_months(C.SIM_START_DATE, C.SIM_DAYS), C.SIM_MONSOON_MONTHS, cfg["monsoon_mult"])
    truth = S.make_truth(seed, inp.probs(cfg["mode"]), inp.standing, mean, rates, cfg["arrival_scale"])
    return truth, H.HiddenPotholes(C.RATE_HIDDEN)(seed, truth, cov, cfg)["d_each"]


def quarter(flags, year, last=90):
    rc = year.route_cell
    f, empty, full = flags[-last:, rc], year.count[-last:, rc] == 0, year.count_cov[-last:, rc] > 0
    return dict(false_late=float((f & empty).sum() / max(empty.sum(), 1)), found_late=float((f & full).sum() / max(full.sum(), 1)))


def load():
    inp = H.load_inputs()[0]
    t = pd.read_csv(C.PROCESSED / "sim" / "piece_trips.csv.gz")
    if not (t["piece_id"].to_numpy() == inp.pieces["piece_id"].to_numpy()).all():
        sys.exit("STOP: the road pieces and the trips are in a different order")
    return inp, t[["T_wd", "T_sat", "T_sun"]].to_numpy(float)


def job(share):
    inp, trips = load()
    t0 = time.time()
    rows, info = one_share(SEED, share, inp, trips, K.CHECKS, K.CHECK_ERRORS)
    print(f"  share {share:.0%} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return rows, info, problems


def one_share(seed, share, inp, trips, checks, errors):
    cfg = Q.config_of(dict(pair="main", mode="P2"))
    year = Q.RealYear(seed, cfg, inp, share)
    truth, d_each = truth_of(seed, cfg, inp, year.cov)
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
        odds = spot.posterior(clip, stock)
        for theta in [x for x in K.GRID if x / (1 - x) <= clip]:
            for per_day in checks:
                for error in errors if per_day else (0.0,):
                    shown, proven, log = K.run_checks(odds, theta, spot.hole, per_day, error, seed)
                    kinds = [("M1 spot map" if not per_day else "M2 spots and checks", shown)] + ([("M3 only checked spots", proven)] if per_day else [])
                    for name, flags in kinds:
                        cells = spot.cells(flags)
                        r = year.score_flags(cells)
                        rows.append(dict({k: r[k] for k in KEEP}, method=name, share=share, theta=theta, clip=clip, checks=per_day, error=error, **quarter(cells, year), **K.spot_scores(flags, spot.hole), **log))
    info = dict(share=share, spots=roads.n, look_alikes=spot.fixed_total, passes_per_spot_day=float(spot.n_pass.mean()), bus_km=bus_km, false_per_km=seen, new_pothole_spots_per_day=float((spot.hole[1:] & ~spot.hole[:-1]).sum() / (C.SIM_DAYS - 1)), median_rate=float(np.median(spot.rate)), pothole_spot_days=float(spot.hole.mean()), cells=int(year.route_cell.sum()),
                cells_with_look_alike=float(np.isin(np.flatnonzero(year.route_cell), np.unique(roads.cell[spot.fixed_here])).mean()), empty_cell_days=float(1 - year.info["full_share"]))
    return pd.DataFrame(rows), info


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["trial"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if SEED not in C.SIM_SEEDS_TUNE:
        sys.exit("STOP: the trial may only use a tuning seed")
    shares = [MAIN] if a.quick else list(SHARES)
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
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

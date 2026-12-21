import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import sim_complaints as SC
from irat import sim_passes as P
from irat import sim_recheck as RC
from irat import sim_run as R

WARDS = C.FAIR_DIR / "wards_35.csv"
HAZARD = C.FAIR_DIR / "hazard_37.csv"
TUNE21 = C.RESULTS / "phase4_21_map" / "summary_21.json"
KNOWN = C.FAIR_DIR / "known_38.csv.gz"
RES_DIR = C.RESULTS / "phase7_38_tune"
N_WARDS = 198
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    t_all = time.time()
    quick = "--quick" in sys.argv
    for p in (WARDS, HAZARD, TUNE21):
        if not Path(p).exists():
            sys.exit(f"Missing {p}: run scripts 35, 37 and the Phase 4 script 21 first")
    seeds = [C.SIM_SEEDS_TUNE[0]] if quick else list(C.SIM_SEEDS_TUNE)
    placements = [C.FAIR_PLACEMENTS[0]] if quick else list(C.FAIR_PLACEMENTS)
    s21 = json.loads(TUNE21.read_text())
    theta = float(s21["chosen"]["map"])
    cfg = R.default_cfg()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    tab = pd.read_csv(WARDS)
    hz = pd.read_csv(HAZARD)
    inp = SC.load_inputs()
    order, idx = SC.ward_index(tab["ward_no"], inp["pieces"])
    tab = tab.set_index("ward_no").loc[order.to_numpy()].rename_axis("ward_no").reset_index()
    hz = hz.set_index("ward_no").loc[order.to_numpy()]
    cov = P.load_coverage(cfg["res"], cfg["gps_sd"], inp["pieces"], C.PROCESSED / "sim")
    hazard = {m: hz[f"h_{m}"].to_numpy() for m in C.FAIR_PLACEMENTS}
    ctx = RC.make_context(inp, cov, order, idx, hazard, tab[C.FAIR_PRED_COLUMN].to_numpy(), theta)
    lock = dict(script="38", tuning_seeds=seeds, test_seeds_not_used=list(C.SIM_SEEDS_TEST), placements=placements, modes=list(C.FAIR_MODES),
                map_threshold=theta, map_settings=s21["settings"], van_cells_per_day=C.RECHECK_CELLS_PER_DAY, complaint_lr=C.COMPLAINT_LR,
                prior_min=C.FAIR_PRIOR_MIN, prior_max=C.FAIR_PRIOR_MAX, pred_column=C.FAIR_PRED_COLUMN, van_fa_rule=C.FAIR_VAN_FA_RULE,
                sha256=dict(wards_35=sha256(WARDS), hazard_37=sha256(HAZARD)))
    (RES_DIR / ("lock_38_quick.json" if quick else "lock_38.json")).write_text(json.dumps(lock, indent=2))

    print("\nCHECKS")
    check(set(seeds) <= set(C.SIM_SEEDS_TUNE) and set(seeds).isdisjoint(C.SIM_SEEDS_TEST), f"tuning seeds only: {seeds}; no test seed")
    check(not s21["problems"] and not s21["quick"], "script 21 finished without problems and was not a quick run")
    check({k: v for k, v in cfg.items()} == {k: v for k, v in s21["settings"].items()}, "Phase 4 settings equal the ones script 21 tuned on")
    check(len(order) == N_WARDS and len(hz) == N_WARDS, f"{len(order)} wards in the ward table and the hazard file")
    check(abs(float(ctx["prior_pred"][ctx["road_cell"]].mean()) - C.MAP_PRIOR) < 1e-4, f"prediction prior keeps the city mean at {C.MAP_PRIOR} ({ctx['prior_pred'][ctx['road_cell']].mean():.4f})")
    check(float(ctx["prior_pred"].max()) <= C.FAIR_PRIOR_MAX < theta and float(ctx["prior_pred"].min()) >= C.FAIR_PRIOR_MIN,
          f"prediction prior between {ctx['prior_pred'].min():.3f} and {ctx['prior_pred'].max():.3f}, below the flag threshold {theta}")
    check(int(ctx["road_cell"].sum()) >= C.RECHECK_CELLS_PER_DAY * 100 and int(ctx["route_cell"].sum()) < int(ctx["road_cell"].sum()),
          f"{int(ctx['road_cell'].sum())} road cells, {int(ctx['route_cell'].sum())} on a bus route")

    ward_tables, city_rows = [], []
    t_run = time.time()
    first = True
    for placement in placements:
        for seed in seeds:
            t0 = time.time()
            st = RC.prepare(seed, placement, ctx)
            base = None
            flags = {}
            for mode in C.FAIR_MODES:
                if mode == "C0":
                    w, c = RC.score(st, None, ctx, mode)
                    vis = None
                else:
                    e = RC.evaluate(st, mode, ctx)
                    flags[mode] = e["flags"]
                    vis = e["visited"]
                    w, c = RC.score(st, e["flags"], ctx, mode, vis)
                    if mode in ("F1", "F2", "F4"):
                        full = int(vis.shape[0] * vis.shape[1])
                        check(c["visits"] == full and int((vis >= 0).all()) == 1, f"{placement} seed {seed} {mode}: the van makes {C.RECHECK_CELLS_PER_DAY} visits every day ({c['visits']} of {full})") if first else None
                w = w.assign(placement=placement, seed=seed, mode=mode, ward_no=order.to_numpy()[w["ward_idx"].to_numpy()])
                ward_tables.append(w.drop(columns="ward_idx"))
                city_rows.append(dict(placement=placement, seed=seed, mode=mode, **c))
                if base is None:
                    base = w["potholes"].to_numpy()
                elif not (w["potholes"].to_numpy() == base).all():
                    check(False, f"{placement} seed {seed} {mode}: potholes per ward differ between modes")
            check(bool((flags["F3"] >= flags["F0"]).all()), f"{placement} seed {seed}: complaint fusion only adds flags to F0")
            check(bool((flags["F4"] >= flags["F2"]).all()), f"{placement} seed {seed}: complaint fusion only adds flags to F2")
            cc = SC.counts_by_ward(st["cday"], st["ward"], len(order))
            c0 = [t for t in ward_tables if t["mode"].iloc[0] == "C0" and t["placement"].iloc[0] == placement and t["seed"].iloc[0] == seed][0]
            check(bool((c0["known"].to_numpy() == cc).all()), f"{placement} seed {seed}: C0 known potholes equal the complaints of script 37 in every ward ({int(cc.sum())})")
            first = False
            print(f"           {placement} seed {seed}: done in {time.time() - t0:.1f} s")
            if placement == placements[0] and seed == seeds[0]:
                st0, fl0 = st, flags["F0"]
                e1 = RC.evaluate(st, "F1", ctx, k=0)
                e3 = RC.evaluate(st, "F3", ctx, lr=1.0)
                e2 = RC.evaluate(st, "F2", ctx, k=0, flat_prior=True)
                check(bool((e1["flags"] == fl0).all()), "van of 0 cells gives exactly the F0 flags")
                check(bool(((e3["flags"] & ctx["route_cell"][None, :]) == fl0).all()), "complaint odds ratio 1 gives exactly the F0 flags on bus-route cells")
                outside = e3["flags"] & ~ctx["route_cell"][None, :]
                check(bool((outside.any(axis=0) <= RC.open_complaints(st["cday"], st["repair"], st["cell_idx"], C.SIM_DAYS, st["ncell"]).any(axis=0)).all()), "with odds ratio 1 a cell off the bus routes is flagged only if a complaint came from it")
                check(bool((e2["flags"] == fl0).all()), "flat prior and no van give exactly the F0 flags (F2 switched off)")
                q = 1.0 - np.exp(-cfg["fa"] * cov["Lbar_m"] / 1000.0)
                from irat import sim_map as M
                ref = M.map_posterior(st["ps"]["n_pass"], st["ps"]["n_seen"], q, cfg["d"], cfg["prior"], C.MAP_Q_FLOOR, C.MAP_ODDS_CLIP)
                check(bool((((ref >= theta) & ctx["route_cell"][None, :]) == fl0).all()), "F0 flags equal the Phase 4 map posterior at the chosen threshold on bus-route cells")
                route = ctx["route_cell"]
                row = R.run_seed(seed, dict(cfg, mode=placement), R.Inputs(), dict(map=[theta]))[0]
                f0c = [r for r in city_rows if r["mode"] == "F0"][0]
                check(row["fa_cell_days"] == f0c["fa_cell_days"] and row["flagged_cell_days"] == f0c["flagged_cell_days"],
                      f"F0 false alarm cell-days {f0c['fa_cell_days']:,} and flagged cell-days {f0c['flagged_cell_days']:,} equal Phase 4 run_seed ({row['fa_cell_days']:,}, {row['flagged_cell_days']:,})")
                newk = f0c["known_new"] / f0c["potholes_new"]
                gap = abs((1.0 - newk) - row["detect_all_never"])
                check(gap < 1e-9, f"F0 never-known share of new potholes {1 - newk:.4f} equals Phase 4 detect_all never {row['detect_all_never']:.4f}")

    known = pd.concat(ward_tables, ignore_index=True)
    city = pd.DataFrame(city_rows)
    check(bool(known.groupby(["placement", "seed", "mode"]).size().eq(N_WARDS).all()), f"every run has {N_WARDS} ward rows")
    check(bool((known["known"] <= known["potholes"]).all() and (known["known_on_route"] <= known["potholes_on_route"]).all()), "known never exceeds potholes in any ward")
    check(bool(city["fa_cell_days"].ge(0).all() and np.isfinite(city["known"]).all()), "false alarm cell-days and known counts are finite")
    check("name" not in " ".join(known.columns).lower() and "phone" not in " ".join(known.columns).lower(), "no name or phone column in the output")
    if not quick:
        known.to_csv(KNOWN, index=False)
    city.to_csv(RES_DIR / ("city_38_quick.csv" if quick else "city_38.csv"), index=False)

    g = city.groupby(["placement", "mode"]).agg(potholes=("potholes", "mean"), known=("known", "mean"), fa=("fa_cell_days", "mean"), flagged=("flagged_cell_days", "mean"),
                                                visits=("visits", "mean"), delay=("delay_median", "mean")).reset_index()
    g["known_share"] = g["known"] / g["potholes"]
    summary = dict(script="38", seeds=seeds, placements=placements, problems=problems,
                   city={f"{r.placement}_{r.mode}": dict(known_share=round(r.known_share, 4), fa_cell_days=round(r.fa, 1), flagged_cell_days=round(r.flagged, 1), visits=r.visits) for r in g.itertuples()},
                   labels="Simulated on tuning seeds only; van, complaint odds ratio and prior bounds Assumed; no trait or gap is read here")
    (RES_DIR / ("summary_38_quick.json" if quick else "summary_38.json")).write_text(json.dumps(summary, indent=2))

    print(f"\nSUMMARY (38)  Phase 7 sensing modes on tuning seeds {seeds[0]} to {seeds[-1]}{' (quick: one seed)' if quick else ''}  [Simulated; van K, complaint odds ratio, prior bounds Assumed]")
    print("no trait, no gap and no fix verdict is read here; the table is the city-wide smoke check")
    print(f"map threshold {theta} (script 21), van {C.RECHECK_CELLS_PER_DAY} cells a day, complaint odds ratio {C.COMPLAINT_LR:g}, prediction prior {C.FAIR_PRIOR_MIN} to {C.FAIR_PRIOR_MAX} around {C.MAP_PRIOR}")
    for placement in placements:
        sub = g[g["placement"] == placement].set_index("mode")
        f0 = sub.loc["F0"]
        print(f"\n{placement}   seed-mean per simulated year")
        print(f"{'mode':<6}{'known share':>13}{'vs F0 (points)':>16}{'false alarm cell-days':>23}{'vs F0':>9}{'flagged cell-days':>19}{'van visits':>12}{'median days to known':>22}")
        for mode in C.FAIR_MODES:
            r = sub.loc[mode]
            if mode == "C0":
                print(f"{mode:<6}{r.known_share:>13.3f}{(r.known_share - f0.known_share) * 100:>+16.1f}{'-':>23}{'-':>9}{'-':>19}{'-':>12}{r.delay:>22.1f}")
            else:
                print(f"{mode:<6}{r.known_share:>13.3f}{(r.known_share - f0.known_share) * 100:>+16.1f}{r.fa:>23,.0f}{(r.fa / f0.fa - 1) * 100:>+8.0f}%{r.flagged:>19,.0f}{r.visits:>12,.0f}{r.delay:>22.1f}")
    print(f"\nminutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

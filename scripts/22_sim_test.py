# ---------------------------------------------------------------------------
# IRAT major project | Phase 4 (simulator and map) | Tier 2 | script 22
#
# WHAT IT DOES
#   Scores the 20 TEST seeds (config.SIM_SEEDS_TEST) once, with the settings script 21 chose on the tuning seeds.
#   Nothing is tuned here.
#     central run      map, B1, B2 and "flag every route cell" at the central settings
#     sweeps           one setting changed at a time: resolution, equipped share, map prior, false alarm rate, detection
#                      rate, GPS error, repair time, new pothole rate, monsoon, repeat look-alikes, placement P1
#     intervals        95% t intervals over seeds; map minus baseline is paired by seed
#     exit rule        WIN / LOSE / MIXED / TIE per baseline on route cells (rule written at the top of irat/sim_eval.py)
#     break-even r     the false alarm rate where the map stops being better, with the map knowing the true rate and
#                      with the map still believing 0.52
#   Every finished variant is saved, so the script can be stopped and started again. It refuses to go on if the
#   chosen settings changed after test seeds were scored.
#   Writes results/phase4_22_test/: lock_22.json, runs/*.csv, methods_22.csv, compare_22.csv, breakeven_22.csv,
#   summary_22.json.
#
# HOW TO RUN (laptop, D:\irat-major, inside .venv; needs the FULL script 21 first)
#   python scripts\22_sim_test.py --central   central run only; about 10 to 15 minutes [Assumed]
#   python scripts\22_sim_test.py             central run and all sweeps; several hours [Assumed], can be resumed
#   python scripts\22_sim_test.py --trial     rehearsal on tuning seed 1, no test seed read; writes phase4_22_trial/
#
# EXPECTED
#   ALL CHECKS PASSED, the central table, one verdict per baseline, then the sweep and break-even tables.
#   All numbers are Simulated.
#
# PASTE BACK
#   Everything from "SUMMARY" to the end.
# ---------------------------------------------------------------------------
import json
import math
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C  # noqa: E402
from irat import sim_eval as E  # noqa: E402
from irat import sim_run as R  # noqa: E402

TUNE_DIR = C.RESULTS / "phase4_21_map"
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def stop(text):
    print("PROBLEM  " + text)
    print("STOP: nothing more was scored")
    sys.exit(1)


def as_json(obj):
    """The object as it reads back from JSON (tuples become lists), so saved and new settings compare equal."""
    return json.loads(json.dumps(obj, sort_keys=True))


def same_or_stop(path, new, what):
    if path.exists():
        if json.loads(path.read_text()) != as_json(new):
            stop(f"{what} differ from the ones already used in {path.name}. Test seeds are scored once: do not rerun with new settings")
    else:
        path.write_text(json.dumps(as_json(new), indent=2))


def load_tuning(trial):
    for name in ("summary_21.json", "tuning_grid.csv"):
        if not (TUNE_DIR / name).exists():
            stop(f"{name} is missing: run script 21 first")
    summary = json.loads((TUNE_DIR / "summary_21.json").read_text())
    if not check(not summary["problems"], "script 21 finished without problems"):
        stop("fix script 21 first")
    if not trial and summary["quick"]:
        stop("summary_21.json comes from a --quick run: run the full python scripts\\21_sim_map.py first")
    cfg = R.default_cfg()
    changed = [k for k, v in as_json(cfg).items() if summary["settings"].get(k) != v]
    if changed:
        stop(f"settings changed since script 21 ran ({', '.join(changed)}): run script 21 again")
    grid = pd.read_csv(TUNE_DIR / "tuning_grid.csv", dtype={"param": str})
    tuned_on = set(grid["seed"])
    check(tuned_on <= set(C.SIM_SEEDS_TUNE), f"script 21 used tuning seeds only: {sorted(tuned_on)}")
    return E.chosen_settings(summary["chosen"], grid), tuned_on


def run_variant(name, over, source, seeds, settings, out_dir, workers):
    """Score one variant, or load it when it is already saved."""
    runs = out_dir / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    cfg = R.default_cfg(**over)
    grid = E.grid_for(settings, map_only=source is not None)
    meta = dict(cfg=cfg, grid=grid, seeds=list(seeds), source=source)
    path, meta_path = runs / f"{name}.csv", runs / f"{name}.json"
    if path.exists() and meta_path.exists():
        same_or_stop(meta_path, meta, f"settings of variant {name}")
        return pd.read_csv(path, dtype={"param": str}), False
    inp_pieces = pd.read_csv(C.PROCESSED / "osm" / "road_pieces.csv.gz")
    E.ensure_jitter(cfg["res"], cfg["gps_sd"], inp_pieces, C.PROCESSED / "sim")
    del inp_pieces
    table = E.label_methods(R.run_many(seeds, cfg, grid, workers=workers))
    if source is not None:
        base = pd.read_csv(runs / f"{source}.csv", dtype={"param": str})
        table = pd.concat([table, base[base["method"].isin(E.BASELINES)]], ignore_index=True)
    meta_path.write_text(json.dumps(as_json(meta), indent=2))
    tmp = runs / f"{name}.tmp"
    table.to_csv(tmp, index=False)
    tmp.replace(path)
    return pd.read_csv(path, dtype={"param": str}), True


def fmt(x):
    if isinstance(x, float) and math.isnan(x):
        return "-"
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.3f}"


def main():
    t_all = time.time()
    trial, central_only = "--trial" in sys.argv, "--central" in sys.argv
    out_dir = C.RESULTS / ("phase4_22_trial" if trial else "phase4_22_test")
    out_dir.mkdir(parents=True, exist_ok=True)
    settings, tuned_on = load_tuning(trial)
    seeds = [C.SIM_SEEDS_TUNE[0]] if trial else list(C.SIM_SEEDS_TEST)
    if not trial:
        if not check(not set(seeds) & (tuned_on | set(C.SIM_SEEDS_TUNE)), f"{len(seeds)} test seeds, none used for tuning"):
            stop("test seeds overlap the tuning seeds")
    for m, (p, matched) in settings.items():
        print(f"setting {m}: {p}" + ("" if matched else "   (never reached the target in tuning: run at its fewest false alarms, NOT matched)"))
    same_or_stop(out_dir / "lock_22.json", dict(settings={k: [v[0], v[1]] for k, v in settings.items()}, base=R.default_cfg(), seeds=seeds), "chosen settings")

    todo = E.variants()[:1] if central_only else E.variants()
    tables = {}
    for i, (name, over, source) in enumerate(todo, 1):
        t0 = time.time()
        tables[name], ran = run_variant(name, over, source, seeds, settings, out_dir, workers=1 if trial else 2)
        print(f"[{i}/{len(todo)}] {name}: " + (f"scored in {(time.time() - t0) / 60:.1f} min" if ran else "already saved"), flush=True)

    methods = pd.concat([E.method_table(t).assign(variant=n) for n, t in tables.items()], ignore_index=True)
    compare = {n: E.compare_table(t) for n, t in tables.items()}
    parts = [E.breakeven_table(compare), E.breakeven_table(compare, C.SIM_FA_PER_KM)]
    be = pd.concat(parts, ignore_index=True)
    methods.to_csv(out_dir / "methods_22.csv", index=False)
    pd.concat([t.assign(variant=n) for n, t in compare.items()], ignore_index=True).to_csv(out_dir / "compare_22.csv", index=False)
    be.to_csv(out_dir / "breakeven_22.csv", index=False)

    central = tables["central"]
    wrong = [n for n, t in tables.items() if len(t) != len(seeds) * 4 or set(t["seed"]) != set(seeds)]
    check(not wrong, f"every variant has 4 methods on {len(seeds)} seed(s)" + (f"; wrong: {wrong}" if wrong else ""))
    mean = central.groupby("method").mean(numeric_only=True)
    prec = {m: E.precision(mean.loc[m, "fa_cell_days"], mean.loc[m, "flagged_cell_days"]) for m in mean.index}
    check(mean.loc["flag_all", "flagged_cell_days"] >= mean["flagged_cell_days"].max(), "no method flags more than flag_all")

    verdicts = {n: dict(zip(t["baseline"], t["verdict"])) for n, t in compare.items()}
    (out_dir / "summary_22.json").write_text(json.dumps(as_json(dict(
        script="22", trial=trial, seeds=seeds, settings={k: [v[0], v[1]] for k, v in settings.items()},
        verdicts=verdicts, share_of_flags_right=prec, variants=list(tables), problems=problems,
        labels="Simulated; detection rate and false alarm rate Measured on small samples; other settings Assumed")), indent=2))

    print("\nSUMMARY (22)  " + ("TRIAL on a tuning seed, not a result" if trial else "test seeds") + "  [SIMULATED]")
    print(f"central run, {len(seeds)} seed(s), route cells unless said: mean [95% interval]")
    mt = E.method_table(central)
    for method in ("map", "B1", "B2", "flag_all"):
        matched = "" if method == "flag_all" or settings[method][1] else "  (NOT matched)"
        print(f"  {method}{matched}")
        for r in mt[mt["method"] == method].itertuples():
            print(f"     {r.metric:<20} {fmt(r.mean):>10}  [{fmt(r.low)}, {fmt(r.high)}]")
    print("share of flagged cell-days that really hold a pothole (flag_all = how common potholes are):")
    print("  " + ", ".join(f"{m} {prec[m] * 100:.1f}%" for m in ("map", "B1", "B2", "flag_all")))
    print("map minus baseline, central (below 0 = map better):")
    for r in compare["central"].itertuples():
        print(f"  vs {r.baseline}  {r.metric:<20} {fmt(r.diff):>10}  [{fmt(r.low)}, {fmt(r.high)}]")
    print(f"EXIT RULE, central: against B1 (old method) {verdicts['central']['B1']}; against B2 {verdicts['central']['B2']}")
    if len(tables) > 1:
        print("sweeps: verdict against B1 / B2")
        for name in tables:
            print(f"  {name:<28} {verdicts[name]['B1']:<10} {verdicts[name]['B2']}")
    if len(be):
        print("break-even false alarm rate per km (where the map stops being better):")
        for r in be.itertuples():
            text = {"at": f"{r.rate_per_km:.2f}", "still_better": f"above {r.rate_per_km:g}",
                    "never_better": f"not better even at {r.rate_per_km:g}", "unknown": "unknown"}[r.kind]
            print(f"  map believes {r.map_belief:<9} vs {r.baseline}  {r.metric:<20} {text}")
    print(f"minutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

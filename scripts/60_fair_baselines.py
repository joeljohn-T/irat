import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import fair_baselines as F
from irat import hard_misses as H

KNOWN_SEED_1 = {("map", "0.5"): (13299, 0.096, 0.154, 0.247), ("share", "(7, 0.3, 2)"): (10410, 0.118, 0.080, 0.320)}
SHORT = dict(fa_cell_days="false alarms", detect_route_never="never found", repair_never="never cleared", unflagged_share="not flagged")
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text, flush=True)
    if not ok:
        problems.append(text)
    return bool(ok)


def stop_if_problems():
    if problems:
        raise SystemExit("STOP: " + "; ".join(problems))


def show(metric, x):
    return f"{x:,.0f}" if metric in F.RELATIVE else H.show(float(x))


def scores_line(row):
    return "  ".join(f"{SHORT[k]} {show(k, row[k])}" for k in F.SCORES)


def tuning_checks(table, target):
    known = table[table["seed"] == 1].set_index(["method", "param"])
    for key, want in KNOWN_SEED_1.items():
        got = [float(known.loc[key, k]) for k in F.SCORES]
        check(got[0] == want[0] and all(abs(g - w) <= 0.0005 + F.TIE for g, w in zip(got[1:], want[1:])), f"seed 1, {key[0]} {key[1]}: " + scores_line(known.loc[key]))
    same = F.same_as_script_21(table, C.SIM_SEEDS_TUNE)
    check(same["ok"] and same["rows"] == same["of"], f"{same['rows']} of {same['of']} saved rows of script 21 found again: map differs by at most {same['map_gap']:.1e}, false alarms of B1 and B2 by at most {100 * same['base_gap']:.2f}%")
    old = json.loads((H.TUNE_DIR / "summary_21.json").read_text(encoding="utf-8"))["target_fa_cell_days"]
    check(abs(target - old) <= 0.05 + F.TIE, f"target {target:,.1f} false alarm cell-days, script 21 had {old:,.1f}")


def monotone_checks(curves):
    fa = curves.set_index(["method", "param"])["fa_cell_days"]
    grid = F.tuning_grid()
    check((np.diff([fa["map", str(p)] for p in grid["map"]]) <= 0).all(), "map: a higher threshold never gives more false alarms")
    cube = np.array([fa["share", str(p)] for p in grid["share"]]).reshape(len(C.FAIR_FINE_DAYS), len(C.FAIR_FINE_SHARES), len(C.FAIR_FINE_LEAST))
    check((np.diff(cube, axis=1) <= 0).all() and (np.diff(cube, axis=2) <= 0).all(), "share rule: a higher share or more reports never give more false alarms")


def tune(args, stop_at):
    out = C.FAIR_RESULTS
    if (out / "lock_60.json").exists() and (out / "curves_60.csv").exists():
        print("tuning is closed: the lock is written", flush=True)
        return True
    seeds = list(C.SIM_SEEDS_TUNE)
    print(f"tuning on seeds {seeds}: " + ", ".join(f"{m} {len(p)} settings" for m, p in F.tuning_grid().items()), flush=True)
    left = F.run_tuning(out, seeds, args.workers, stop_at)
    if left:
        print(f"NOT FINISHED: {left} runs left. Run the same command again")
        return False
    table = F.read_tuning(out, seeds)
    curves = F.curve_table(table, F.target_of(table, F.map_threshold()))
    settings, target = F.pick_all(curves, F.map_threshold())
    tuning_checks(table, target)
    monotone_checks(curves)
    stop_if_problems()
    band = F.band_table(curves, settings)
    curves.to_csv(out / "curves_60.csv", index=False)
    band.to_csv(out / "band_60.csv", index=False)
    table.to_csv(out / "tuning_60.csv.gz", index=False)
    print(f"\nSUMMARY (60, tuning)  settings chosen on seeds {seeds[0]} to {seeds[-1]}, target {target:,.0f} false alarm cell-days  [Simulated]")
    show_settings(curves, settings)
    print(f"{len(band)} of {len(F.fine_grid())} share rules lie within {C.FAIR_TOL:.0%} of the target, {(band['grid'] == F.APPROVED).sum()} of them in the approved grid of {len(F.share_grid())}. Range among them: " + "  ".join(f"{SHORT[k]} {show(k, band[k].min())} to {show(k, band[k].max())}" for k in F.SCORES))
    return True


def show_settings(curves, settings):
    means = curves.set_index(["method", "param"])
    for name in F.METHODS:
        s = settings[name]
        print(f"  {name:<10} {s['param']:<14} {s['status']:<19} " + scores_line(means.loc[(F.rule_of(name), s["param"])]))
    for a, b in F.same_picks(settings):
        print(f"  {b} is the same setting as {a}")


def need_curves():
    path = C.FAIR_RESULTS / "curves_60.csv"
    if not path.exists():
        raise SystemExit("REFUSED: there is no tuning table, run --step tune first")
    return path


def warn_versions(path, content):
    for line in F.other_versions(path, content):
        print("WARNING  other library version, the numbers may differ in the last digits: " + line, flush=True)


def lock():
    path = C.FAIR_RESULTS / "lock_60.json"
    F.check_seeds(C.FAIR_SEEDS, "test")
    content = F.make_lock(need_curves(), F.map_threshold(), C.FAIR_SEEDS)
    try:
        new = F.write_lock(path, content)
    except ValueError as e:
        raise SystemExit(f"REFUSED: {e}")
    print("lock written before the first test run" if new else "the lock is the same as before", flush=True)
    warn_versions(path, content)
    show_settings(F.read_table(need_curves()), content["settings"])
    return True


def realised_checks(table):
    out = {}
    for case in F.cases():
        one = table[table["case"] == case["name"]].drop_duplicates("seed")
        if case["kind"] == "hidden":
            got, detect = float(one["hidden_share_real"].mean()), float(one["mean_detect_real"].mean())
            check(abs(got - C.FAIR_HIDDEN) < 0.01 and abs(detect - C.SIM_DETECT_PER_PASS) < 0.01, f"{case['name']}: hidden share {got:.3f}, mean detection chance {detect:.3f}")
            out[case["name"]] = dict(hidden=got, detect=detect)
        if case["kind"] == "rough":
            got = float(one["rough_share_real"].mean())
            check(abs(got - case["params"][0]) < 0.001, f"{case['name']}: {got:.3f} of route cell-days are rough")
            out[case["name"]] = dict(rough=got)
        if case["source"]:
            source = table[table["case"] == case["source"]].drop_duplicates("seed").set_index("seed")["year_sha"]
            check(one.set_index("seed")["year_sha"].equals(source), f"{case['name']}: same potholes and passes as {case['source']}")
    return out


def trial_checks(table, seeds):
    central = table[table["case"] == "central_P2"]
    same = F.same_as_script_21(central, seeds)
    check(same["ok"], f"central_P2: the map equals script 21 ({same['map_rows']} rows, largest difference {same['map_gap']:.1e})")
    path = C.FAIR_RESULTS / "tuning_60.csv.gz"
    if path.exists():
        old = F.read_table(path)
        new = central.assign(method=central["method"].map(F.rule_of)).drop_duplicates(["seed", "method", "param"])
        both = new.merge(old, on=["seed", "method", "param"], suffixes=("", "_old"))
        exact = both["method"].isin(["map", "share"])
        gap = max(float((both[k] - both[f"{k}_old"])[exact].abs().max()) for k in F.SCORES)
        loose = float((both["fa_cell_days"] - both["fa_cell_days_old"])[~exact].abs().div(both["fa_cell_days_old"][~exact].clip(lower=1)).max())
        check(len(both) == len(new) and gap <= F.TIE and loose <= 0.005, f"central_P2: {len(both)} of {len(new)} rows found in the tuning runs, map and share rule differ by at most {gap:.1e}, false alarms of B1 and B2 by at most {100 * loose:.2f}%")


def test(args, stop_at):
    trial = args.trial
    out = Path(str(C.FAIR_RESULTS) + "_trial") if trial else C.FAIR_RESULTS
    seeds = list(C.SIM_SEEDS_TUNE[:3] if trial else C.FAIR_SEEDS)
    stage = "trial" if trial else "test"
    F.check_seeds(seeds, stage)
    content = F.make_lock(need_curves(), F.map_threshold(), seeds, trial)
    try:
        if trial:
            F.write_lock(out / "lock_60.json", content)
        F.check_lock(out / "lock_60.json", content)
    except ValueError as e:
        raise SystemExit(f"REFUSED: {e}")
    print("settings, rule, margins, seeds, inputs and code are those in the lock", flush=True)
    warn_versions(out / "lock_60.json", content)
    settings = json.loads(json.dumps(content["settings"]))
    left = F.run_cases(out, seeds, settings, stage, args.workers, stop_at)
    if left:
        print(f"NOT FINISHED: {left} runs left. Run the same command again")
        return False
    table = F.read_cases(out, seeds, settings)
    names = [c["name"] for c in F.cases()]
    check(True, f"{len(names)} cases with {len(F.METHODS)} methods on {len(seeds)} seeds")
    real = realised_checks(table)
    if trial:
        trial_checks(table, seeds)
    parts = {n: table[table["case"] == n] for n in names}
    labels = dict(label="Simulated", input_label="Assumed", trial=trial)
    methods = pd.concat([F.method_case(t, settings).assign(case=n, **labels) for n, t in parts.items()], ignore_index=True)
    compare = pd.concat([F.compare_case(t, settings).assign(case=n, **labels) for n, t in parts.items()], ignore_index=True)
    check(compare[["diff", "low", "high"]].notna().all().all() and (compare["pairs"] == len(seeds)).all(), "every difference has an interval over all seeds")
    methods.to_csv(out / "methods_60.csv", index=False)
    compare.to_csv(out / "compare_60.csv", index=False)
    table.to_csv(out / "runs_60.csv.gz", index=False)
    one = compare.drop_duplicates(["case", "baseline"])
    table_of = lambda column: {n: dict(zip(g["baseline"], g[column].tolist())) for n, g in one.groupby("case", sort=False)}
    summary = dict(script="60", trial=trial, seeds=seeds, settings=settings, target_fa_cell_days=content["target_fa_cell_days"], same_share_picks=F.same_picks(settings), margins=C.FAIR_MARGINS,
                   verdict_rule=F.VERDICT_RULE, claim_rule=F.CLAIM_RULE, map_beats_share_rule={n: bool(v) for n, v in one.drop_duplicates("case").set_index("case")["may_claim_share"].items()}, verdicts=table_of("verdict"), verdicts_strict=table_of("verdict_strict"), false_alarms_within_tolerance=table_of("fa_within_tol"), realised=real, problems=problems,
                   beside_rule=F.BESIDE_RULE, versions=F.versions(),
                   labels=("TRIAL on tuning seeds, not a result; " if trial else "") + "Simulated; the hidden share, the rough share and the wrong beliefs are Assumed; the detection chance and the false alarm rates are Measured on small samples")
    (out / "summary_60.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    show_result(methods, compare, settings, seeds, trial)
    return True


def show_result(methods, compare, settings, seeds, trial):
    print("\nSUMMARY (60)  the map against baselines tuned to its false alarms  " + ("TRIAL on tuning seeds, not a result" if trial else f"seeds {seeds[0]} to {seeds[-1]}") + "  [Simulated]")
    print("settings: " + "  ".join(f"{n} {settings[n]['param']} ({settings[n]['status']})" for n in F.METHODS))
    value = methods.set_index(["case", "method", "metric"])["mean"]
    for name in compare["case"].unique():
        print(name)
        for m in F.METHODS:
            print(f"  {m:<10} " + "  ".join(f"{SHORT[k]} {show(k, value[name, m, k])}" for k in F.SCORES) + f"  changes {value[name, m, 'changes_per_cell_year']:.1f}")
        for base in F.BASELINES:
            c = compare[(compare["case"] == name) & (compare["baseline"] == base)]
            r = c.iloc[0]
            print(f"  map against {base:<10} {r['verdict']:<9} strict {r['verdict_strict']:<9} " + ("false alarms matched" if r["fa_within_tol"] else "FALSE ALARMS NOT MATCHED"))
            print("    " + "  ".join(f"{SHORT[x.metric]} {show(x.metric, x.diff)} [{show(x.metric, x.low)}, {show(x.metric, x.high)}] {x.call}" for x in c.itertuples()))
    print(f"\n{'verdict of the map':<20}" + "".join(f"{b:<22}" for b in F.BASELINES))
    for name, g in compare.drop_duplicates(["case", "baseline"]).groupby("case", sort=False):
        print(f"{name:<20}" + "".join(f"{r.verdict + ('' if r.fa_within_tol else ' (not matched)'):<22}" for r in g.itertuples()))
    print("main verdict on the share rule: the column share")
    print("claim rule: " + F.CLAIM_RULE)
    for name, g in compare.drop_duplicates(["case", "baseline"]).groupby("case", sort=False):
        v = dict(zip(g["baseline"], g["verdict"]))
        print(f"  {name:<14} " + ("the map beats the share rule" if F.may_claim(v) else "claim not made: " + ", ".join(f"{n} {v[n]}" for n in F.SHARE_PICKS)))
    show_repairs(compare)


def show_repairs(compare):
    print("\nBESIDE THE VERDICT, in no verdict, margin, tuning pick or claim: never cleared shares on the same repairs for both methods")
    for name, g in compare.drop_duplicates(["case", "baseline"]).groupby("case", sort=False):
        print(f"{name}  {g['repair_all_n'].iloc[0]:,.0f} repairs per year")
        for r in g.itertuples():
            print(f"  map against {r.baseline:<10} all repairs {H.show(r.uncleared_all_map)} and {H.show(r.uncleared_all_baseline)}, difference {H.show(r.uncleared_all_diff)} [{H.show(r.uncleared_all_low)}, {H.show(r.uncleared_all_high)}]"
                  f"  flagged by both ({r.repair_both_n:,.0f}) {H.show(r.both_map)} and {H.show(r.both_baseline)}, difference {H.show(r.both_diff)} [{H.show(r.both_low)}, {H.show(r.both_high)}]")


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--step", choices=("tune", "lock", "test"))
    a.add_argument("--trial", action="store_true")
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--minutes", type=float)
    args = a.parse_args(argv)
    if args.trial and args.step not in (None, "test"):
        a.error("--trial only goes with the test step")
    if args.step is None and not args.trial:
        a.print_help()
        return 0
    problems.clear()
    t0 = time.time()
    stop_at = None if args.minutes is None else t0 + 60 * args.minutes
    gone = [str(p) for p in H.input_files() if not p.exists()]
    if gone:
        raise SystemExit("Missing files:\n  " + "\n  ".join(gone))
    inp, source, same = H.load_inputs()
    check(inp.standing == 8523, f"{inp.standing:,} standing potholes, read from the {source}")
    if same is not None:
        check(same, "the complaint file and the ward table give the same counts per ward")
    del inp
    stop_if_problems()
    step = "test" if args.trial else args.step
    if not (lock() if step == "lock" else dict(tune=tune, test=test)[step](args, stop_at)):
        return 0
    print(f"minutes {(time.time() - t0) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

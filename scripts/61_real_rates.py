import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import fair_baselines as F
from irat import hard_misses as H
from irat import real_rates as Q

problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text, flush=True)
    if not ok:
        problems.append(text)


def stop_if_problems():
    if problems:
        raise SystemExit("STOP: " + "; ".join(problems))


def road_checks(table):
    for w, g in table.groupby("world", sort=False):
        one = g.drop_duplicates("seed")
        pair = next(x for x in Q.test_worlds() + Q.limit_worlds() if x["name"] == w)["pair"]
        d, fa = C.RATE_PAIRS[pair]
        got = one[["alarms_per_km_real", "hidden_share_real", "mean_detect_real"]].mean()
        check(abs(got.iloc[0] / fa - 1) < 0.03 and abs(got.iloc[1] - C.RATE_HIDDEN) < 0.01 and abs(got.iloc[2] - d) < 0.01,
              f"{w}: {got.iloc[0]:.2f} false alarms per km (wanted {fa:.2f}), {got.iloc[1]:.1%} of potholes never seen, {got.iloc[2]:.1%} caught per pass (wanted {d:.1%})")


def tune(args, stop_at):
    out = C.RATE_RESULTS
    if (out / "lock_61.json").exists() and (out / "curves_61.csv").exists():
        print("tuning is closed: the lock is written")
        return True
    left = Q.run_tuning(out, args.workers, stop_at)
    if left:
        print(f"NOT FINISHED: {left} runs left. Run the same command again")
        return False
    table = Q.read_tuning(out)
    road_checks(table)
    curves = Q.curve_table(table)
    for w, g in curves[curves["method"].isin(Q.OLD)].groupby("world"):
        check(g["false_share"].max() > max(C.RATE_BUDGETS), f"{w}: the B1 and B2 grid starts above the largest budget")
    stop_if_problems()
    table.to_csv(out / "tuning_61.csv.gz", index=False)
    curves.to_csv(out / "curves_61.csv", index=False)
    show_settings(Q.pick_all(curves))
    return True


def show_settings(settings):
    print("\nSETTINGS (61) tuned on seeds 1 to 5 [Simulated]: pothole-free cell-days flagged / pothole cell-days flagged")
    for w, budgets in settings.items():
        for b, picks in budgets.items():
            print(f"  {w:<16} budget {float(b):.0%}  " + "  ".join(f"{m} " + ("CANNOT REACH, lowest " + f"{p['lowest_false_share']:.1%}" if p["param"] is None else f"{p['param']} {p['false_share']:.1%}/{p['found_share']:.1%}") for m, p in picks.items()))


def limits(args, stop_at):
    out = C.RATE_RESULTS
    left = Q.run_limits(out, args.workers, stop_at)
    if left:
        print(f"NOT FINISHED: {left} runs left. Run the same command again")
        return False
    names = [w["name"] for w in Q.limit_worlds()]
    table = pd.concat([F.read_table(Q.tune_file(out, w, "fast", s)) for w in names for s in C.SIM_SEEDS_TUNE], ignore_index=True)
    road_checks(table)
    extra = Q.curve_table(table)
    t = Q.limit_table(pd.concat([F.read_table(curves_file()), extra], ignore_index=True))
    extra.to_csv(out / "limit_curves_61.csv", index=False)
    t.to_csv(out / "limits_61.csv", index=False)
    print("\nLIMITS (61) tuned and scored on the same seeds 1 to 5, not a test result [Simulated]")
    print(t[["pair", "fixed_share", "budget", "method", "param", "false_share", "found_share", "lowest_false_share", "reaches_bar"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return True


def curves_file():
    path = C.RATE_RESULTS / "curves_61.csv"
    if not path.exists():
        raise SystemExit("REFUSED: run --step tune first")
    return path


def lock():
    Q.check_seeds(C.RATE_SEEDS, "test")
    content = Q.make_lock(curves_file(), C.RATE_SEEDS)
    try:
        new = F.write_lock(C.RATE_RESULTS / "lock_61.json", content)
    except ValueError as e:
        raise SystemExit(f"REFUSED: {e}")
    print("lock written before the first test run" if new else "the lock is the same as before")
    return True


def test(args, stop_at):
    trial = args.trial
    out = Path(str(C.RATE_RESULTS) + "_trial") if trial else C.RATE_RESULTS
    seeds = list(C.SIM_SEEDS_TUNE[:2] if trial else C.RATE_SEEDS)
    stage = "trial" if trial else "test"
    Q.check_seeds(seeds, stage)
    content = Q.make_lock(curves_file(), seeds, trial)
    try:
        if trial:
            F.write_lock(out / "lock_61.json", content)
        F.check_lock(out / "lock_61.json", content)
    except ValueError as e:
        raise SystemExit(f"REFUSED: {e}")
    settings = json.loads(json.dumps(content["settings"]))
    left = Q.run_test(out, seeds, settings, stage, args.workers, stop_at)
    if left:
        print(f"NOT FINISHED: {left} runs left. Run the same command again")
        return False
    table = Q.read_test(out, seeds, settings)
    road_checks(table)
    methods, compare = Q.method_table(table, settings), Q.compare_table(table, settings)
    check(compare.loc[compare["metric"].notna(), ["diff", "low", "high"]].notna().all().all(), "every difference has an interval")
    if trial:
        old = F.read_table(C.RATE_RESULTS / "tuning_61.csv.gz")
        new = table[~table["case"].str.contains("believes|tuned_at|P1") & (table["method"] != "flag_all")].replace({"method": {"share": "share_fine"}}).drop_duplicates(["world", "seed", "method", "param"])
        both = new.merge(old, on=["world", "seed", "method", "param"], suffixes=("", "_old"))
        gap = max(float((both[k] - both[k + "_old"]).abs().max()) for k in Q.SCORES)
        check(len(both) == len(new) and gap <= F.TIE, f"{len(both)} of {len(new)} rows equal the tuning runs, largest difference {gap:.1e}")
    table.to_csv(out / "runs_61.csv.gz", index=False)
    methods.to_csv(out / "methods_61.csv", index=False)
    compare.to_csv(out / "compare_61.csv", index=False)
    everything = table[table["method"] == "flag_all"].groupby("world")[["fa_cell_days", "full_share", "repair_never"]].mean()
    v = compare.drop_duplicates(["case", "budget", "baseline"])
    main = methods[methods["budget"] == C.RATE_BUDGET_MAIN]
    summary = dict(script="61", trial=trial, seeds=seeds, settings=settings, useful={c: dict(zip(g["method"], g["useful"].astype(bool).tolist())) for c, g in main.groupby("case", sort=False)}, map_beats_share_rule=Q.claims(compare),
                   verdicts={f"{c} at {b:g}": dict(zip(g["baseline"], g["verdict"])) for (c, b), g in v.groupby(["case", "budget"], sort=False)}, flag_all=everything.to_dict("index"),
                   useful_rule=Q.USEFUL_RULE, verdict_rule=Q.VERDICT_RULE, claim_rule=Q.CLAIM_RULE, versions=F.versions(), problems=problems,
                   labels=("TRIAL on tuning seeds, not a result; " if trial else "") + "Simulated; hit rates, false alarm rates and never-seen share Measured on 24 windows; fixed-spot shares, fixed-spot chance, budgets, useful bar and margins Assumed")
    (out / "summary_61.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    show(methods, compare, trial)
    return True


def show(methods, compare, trial):
    print("\nSUMMARY (61) " + ("TRIAL, not a result" if trial else "seeds 241 to 260") + " [Simulated]")
    for (case, b), g in methods.groupby(["case", "budget"], sort=False):
        print(f"{case}, budget {b:.0%}")
        for r in g.itertuples():
            if not isinstance(r.param, str):
                print(f"  {r.method:<10} CANNOT REACH, lowest on tuning seeds {r.lowest_false_share_tuning:.1%}")
            else:
                print(f"  {r.method:<10} {r.param:<14} free flagged {r.false_share:.1%}  potholes flagged {r.found_share:.1%}  never found {r.detect_route_never:.1%}  never cleared {r.repair_never:.1%}" + ("  USEFUL" if r.useful is True else ""))
        v = compare[(compare["case"] == case) & (compare["budget"] == b)].drop_duplicates("baseline")
        if len(v):
            print("  corrected map: " + "  ".join(f"{r.baseline} {r.verdict}" for r in v.itertuples()))


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--step", choices=("tune", "lock", "test", "limits"), default="test")
    a.add_argument("--trial", action="store_true")
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--minutes", type=float)
    args = a.parse_args(argv)
    problems.clear()
    t0 = time.time()
    stop_at = None if args.minutes is None else t0 + 60 * args.minutes
    gone = [str(p) for p in H.input_files() if not p.exists()]
    if gone:
        raise SystemExit("Missing files:\n  " + "\n  ".join(gone))
    done = lock() if args.step == "lock" else dict(tune=tune, test=test, limits=limits)[args.step](args, stop_at)
    if not done:
        return 0
    print(f"minutes {(time.time() - t0) / 60:.1f}")
    print("ALL CHECKS PASSED" if not problems else "PROBLEMS: " + "; ".join(problems))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

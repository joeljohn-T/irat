import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import fair_baselines as F
from irat import spot_test as T
from irat import worn_roads as W

OUT = W.RESULTS
CURVES = OUT / "tuning_67.csv"
LOCK = OUT / "lock_67.json"
MAIN_CASE = next(c for c in W.CASES if c["name"] == W.MAIN)
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text, flush=True)
    if not ok:
        problems.append(text)
    return ok


def check_worlds(table, cases):
    seen = table.drop_duplicates(["case", "seed"])
    for c in cases:
        g = seen[seen["case"] == c["name"]]
        off = g["worn_km_share"].sub(c["worn"]).abs().max()
        check(off < 0.01, f"{c['name']}: worn share of bus road within {off:.2%} of {c['worn']:.0%}")
        for name, rate in (("good_per_km", c["good"]), ("worn_per_km", c["bad"])):
            mean = g[name].mean()
            print(f"         {c['name']}: {mean:.2f} false alarms per km on spots without a pothole, {rate:.2f} asked ({name[:4]} roads)")


def tune(stop_at):
    cases = (W.SAME, MAIN_CASE)
    left = W.run("tune", list(C.SIM_SEEDS_TUNE), cases, OUT, stop_at=stop_at)
    if left:
        print(f"{left} tuning runs left: run the same command again")
        return
    table = W.read_runs(OUT, "tune", C.SIM_SEEDS_TUNE, cases)
    check(len(table) == 2 * len(C.SIM_SEEDS_TUNE) * len(T.map_grid()), f"{len(table):,} tuning rows, none missing")
    check_worlds(table, cases)
    curves = W.curves(table)
    off = W.same_as_63(curves)
    check(off < 1e-9, f"with one rate everywhere every setting repeats script 63 (largest difference {off:.1e})")
    F.save_table(curves, CURVES)
    pick = T.pick(curves[curves["case"] == W.MAIN])
    print(f"locked setting {W.locked_setting()}; strict setting {pick['param']}: " + (f"found {pick['found_share']:.1%}, false {pick['false_share']:.1%} [Simulated, tuning seeds, NOT a result]" if pick["param"] else "none inside the budget"))


def lock():
    made = T.write_or_check_lock(LOCK, W.make_lock(CURVES), OUT)
    print(f"lock {'written' if made else 'is unchanged'}: {LOCK.name}")


def test(stop_at):
    if not LOCK.exists():
        sys.exit("STOP: no lock. Run: python scripts/67_worn_roads.py lock")
    T.write_or_check_lock(LOCK, W.make_lock(CURVES), OUT)
    settings = json.loads(LOCK.read_text(encoding="utf-8"))["settings"]
    left = W.run("test", list(W.TEST_SEEDS), W.CASES, OUT, settings, stop_at=stop_at)
    print(f"{left} test runs left: run the same command again" if left else "test runs complete: now run the step report")


def report():
    lock_now = json.loads(LOCK.read_text(encoding="utf-8"))
    rows = OUT / "test_rows_67.csv"
    table = F.read_table(rows) if rows.exists() else W.read_runs(OUT, "test", W.TEST_SEEDS, W.CASES)
    check(set(table["seed"]) == set(W.TEST_SEEDS) and not set(table["seed"]) & set(C.SIM_SEEDS_TUNE), "scored on seeds 321 to 340 only")
    check(not table.duplicated(["case", "setting", "mistakes", "mistake_share", "seed"]).any(), "every case scored once per seed")
    check(all(set(table.loc[table["setting"] == k, "param"]) == {v} for k, v in lock_now["settings"].items()), "the settings are the ones in the lock")
    check_worlds(table, W.CASES)
    results = W.result_table(table)
    check((results["seeds"] == len(W.TEST_SEEDS)).all(), "20 seeds behind every number")
    check(np.isfinite(results[[k for k in W.SHOWN]].to_numpy(float)).all(), "no empty number")
    answer = W.answer(results)
    if not rows.exists():
        F.save_table(table.assign(label="Simulated"), rows)
    F.save_table(results, OUT / "results_67.csv")
    (OUT / "summary_67.json").write_text(json.dumps(dict(script="67", label="Simulated, 20 test seeds", settings=lock_now["settings"], answer=answer, problems=problems), indent=2, default=bool), encoding="utf-8")
    print(f"\nSUMMARY (67)  [Simulated, 20 test seeds]  M3, {W.CHECKS} checks a day; found / false = share of pothole / empty cell-days flagged; rule = found by the road-length rule at the same false share")
    for r in results.to_dict("records"):
        print(f"{r['case']:<4} {r['setting']:<6} {r['mistakes']:<6} {r['mistake_share']:.0%} | found {r['found_share']:.1%} | false {r['false_share']:.1%} ({r['false_share_low']:.1%} to {r['false_share_high']:.1%}) | rule {r['rule_found']:.1%}, gain {100 * r['gain']:.1f} ({100 * r['gain_low']:.1f} to {100 * r['gain_high']:.1f}) | shown spots right {r['spot_right']:.1%} | " + ("USEFUL" if r["useful"] else "NOT USEFUL: " + r["fails"]))
    print("ANSWER: " + ", ".join(f"{k} = {v}" for k, v in answer.items()))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tune", "lock", "test", "report"])
    ap.add_argument("--minutes", type=float)
    a = ap.parse_args()
    stop_at = None if a.minutes is None else time.time() + 60 * a.minutes
    OUT.mkdir(parents=True, exist_ok=True)
    dict(tune=lambda: tune(stop_at), lock=lock, test=lambda: test(stop_at), report=report)[a.stage]()
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

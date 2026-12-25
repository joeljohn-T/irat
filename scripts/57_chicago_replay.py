import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from irat import chicago_replay as G
from irat import fair_baselines as F
from irat import spot_test as T

OUT = G.RESULTS
CURVES = OUT / "tuning_57.csv"
LOCK = OUT / "lock_57.json"
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)


def tune(stop_at):
    left = G.run("tune", OUT, stop_at=stop_at)
    if left:
        print(f"{left} tuning runs left: run the same command again")
        return
    table = G.read_runs(OUT, "tune")
    want = len(G.C.SIM_SEEDS_TUNE) * sum(len(T.grid_of(v[0])) for w in G.TUNE_WORLDS for v in G.variants_of(w))
    check(len(table) == want, f"{len(table):,} tuning rows, none missing")
    check(set(table["year"]) == {G.TUNE_YEAR}, "tuned on 2021 only")
    rate = table.groupby("world")["false_per_km"].mean()
    check(rate.sub(G.C.RATE_PAIRS["main"][1]).abs().max() < 0.15 * G.C.RATE_PAIRS["main"][1], f"false alarms per km close to 6.7 in every case ({rate.min():.1f} to {rate.max():.1f})")
    curves = T.curve_table(table)
    F.save_table(curves, CURVES)
    for name, picks in G.pick_all(curves).items():
        print(f"\n{name}  [Simulated on Chicago records of 2021, tuning seeds only, NOT a result]")
        for k, p in picks.items():
            print(f"  {k:<12} " + (f"found {p['found_share']:.1%}, false {p['false_share']:.1%}, setting {p['param']}" if p["param"] is not None else f"cannot reach the budget (lowest false {p['lowest_false_share']:.1%})"))


def truth():
    city = G.City()
    for r in G.same_as_script_56(city):
        check(r["same"], f"{r['year']} {r['case']}: {r['here']:.1%} of route cell-days hold a pothole, as in script 56")
    shares = G.truth_table(city)
    F.save_table(shares, OUT / "truth_57.csv")
    print(shares.to_string(index=False))


def lock():
    made = T.write_or_check_lock(LOCK, G.make_lock(CURVES), OUT)
    print(f"lock {'written' if made else 'is unchanged'}: {LOCK.name}")


def test(stop_at):
    if not LOCK.exists():
        sys.exit("STOP: no lock. Run: python scripts/57_chicago_replay.py lock")
    T.write_or_check_lock(LOCK, G.make_lock(CURVES), OUT)
    left = G.run("test", OUT, json.loads(LOCK.read_text(encoding="utf-8"))["settings"], stop_at=stop_at)
    print(f"{left} test runs left: run the same command again" if left else "test runs complete: now run the step report")


def report():
    settings = json.loads(LOCK.read_text(encoding="utf-8"))["settings"]
    table = G.read_runs(OUT, "test")
    keys = ["world", "year", "source", "method", "checks", "error"]
    check(set(table["seed"]) == set(G.TEST_SEEDS) and set(table["year"]) == set(G.TEST_YEARS), "scored on seeds 281 to 300 and the years 2022 to 2024 only")
    check((table.groupby(keys)["seed"].agg(["size", "nunique"]) == len(G.TEST_SEEDS)).all().all(), "20 different seeds behind every number")
    boot = G.boot_table(OUT)
    check(boot["skipped"].max() == 0, "no bootstrap draw had an empty denominator")
    methods, compare = G.method_table(table, settings, boot), G.compare_table(table, boot)
    F.save_table(table.assign(label="Simulated on measured complaint records"), OUT / "test_rows_57.csv")
    for t, name in ((methods, "methods_57.csv"), (compare, "compare_57.csv"), (boot, "bootstrap_57.csv")):
        F.save_table(t, OUT / name)
    print(f"\nSUMMARY (57)  [Simulated passes on measured Chicago records, 20 seeds]  {G.MAIN_CHECKS} checks a day, {G.MAIN_ERROR:.0%} wrong; found / false")
    part = methods[((methods["checks"] == G.MAIN_CHECKS) & np.isclose(methods["error"], G.MAIN_ERROR)) | (methods["checks"] == 0)]
    for (name, source), g in part.groupby(["world", "source"], sort=False):
        print(f"{name}  settings: {source}")
        for m, h in g.groupby("method", sort=False):
            print(f"  {m:<9}" + "   ".join(f"{r['year']}: {r['found_share']:.1%} / {r['false_share']:.1%}{' useful' if r['useful'] else ''}" if r["status"] == "scored" else f"{r['year']}: cannot reach" for r in h.to_dict("records")))
    print("M3 against S2, same checks:")
    for (name, source), g in compare.drop_duplicates(["world", "source", "year"]).groupby(["world", "source"], sort=False):
        print(f"  {name}, {source}: " + ", ".join(f"{y} {v}" for y, v in zip(g["year"], g["verdict"])))
    out = G.claims(methods, compare)
    for k, v in out.items():
        print(f"{k}: {v}")
    (OUT / "claims_57.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["truth", "tune", "lock", "test", "report"])
    ap.add_argument("--minutes", type=float)
    a = ap.parse_args()
    stop_at = None if a.minutes is None else time.time() + 60 * a.minutes
    OUT.mkdir(parents=True, exist_ok=True)
    dict(truth=truth, tune=lambda: tune(stop_at), lock=lock, test=lambda: test(stop_at), report=report)[a.stage]()
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

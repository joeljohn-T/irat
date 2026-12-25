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
from irat import fairness_run as FR
from irat import fairness_spots as A
from irat import spot_test as T

OUT = A.RESULTS
LOCK = OUT / "lock_64.json"
KNOWN38 = C.FAIR_DIR / "known_38.csv.gz"
TESTS39 = C.RESULTS / "phase7_39_test" / "tests_39.csv"
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def common_checks(wards, city, seeds):
    runs = len(seeds) * len(C.FAIR_PLACEMENTS) * len(A.SHARES)
    parts = 1 + len(A.METHODS) * (len(A.MODES) - 1)
    check(len(city) == runs * parts and len(wards) == runs * parts * A.N_WARDS, f"{runs} runs with {parts} results each and {A.N_WARDS} wards, none missing")
    check(set(city["seed"]) == set(seeds), f"seeds {min(seeds)} to {max(seeds)} only")
    keys = ["placement", "seed", "share", "method", "mode"]
    g = wards.groupby(keys)[["potholes", *A.COUNTS]].sum()
    check(bool((g == city.set_index(keys)[["potholes", *A.COUNTS]].reindex(g.index)).all().all()), "ward rows add up to the city rows")
    f0 = city[city["mode"] == "F0"]
    check(bool((f0["known_spot"] <= f0["potholes"]).all() and (f0["known_strict"] <= f0["known"]).all()), "the strict count never exceeds the planned count without complaints")
    done = wards[wards["mode"] == "F0"].groupby(keys)["checks"].sum()
    check(bool((done == f0.set_index(keys)["checks_done"].reindex(done.index)).all() and (done <= A.CHECKS * C.SIM_DAYS).all()), "photo checks per ward add up to the city and stay inside 200 a day")
    c0 = city[city["mode"] == "C0"].groupby(["placement", "seed"])[["potholes", "known"]].nunique()
    check(bool((c0 == 1).all().all()), "complaints do not depend on the fixed share")
    check(not any(x in " ".join(wards.columns) for x in ("name", "phone")), "no name or phone column")


def trial():
    seeds = [int(s) for s in C.SIM_SEEDS_TUNE]
    settings = A.settings_from(json.loads(A.LOCK63.read_text(encoding="utf-8")))
    print(f"settings from script 63: {settings}")
    took = A.run("trial", seeds, settings, OUT)
    if took:
        n = len(A.TEST_SEEDS) * len(C.FAIR_PLACEMENTS) * len(A.SHARES)
        print(f"{np.mean(took):.0f} s per run; the test has {n} runs, about {n * np.mean(took) / 2 / 60:.0f} minutes with 2 processes")
    wards, city = A.read_runs(OUT, "trial", seeds)
    common_checks(wards, city, seeds)
    old = pd.read_csv(KNOWN38)
    old = old[old["mode"] == "C0"].set_index(["placement", "seed", "ward_no"])[["potholes", "known"]].sort_index()
    mine = wards[(wards["mode"] == "C0") & np.isclose(wards["share"], A.MAIN_SHARE)].set_index(["placement", "seed", "ward_no"])[["potholes", "known"]].sort_index()
    check(len(old) == len(mine) and bool((old == mine.reindex(old.index)).all().all()), "complaints only (C0) equals script 38 in every ward, seed and layout")
    curves = F.read_table(A.TUNING63)
    for share in A.SHARES:
        for m in A.METHODS:
            ref = curves[(curves["world"] == f"fixed{100 * share:.0f}") & (curves["method"] == m) & (curves["checks"] == A.CHECKS) & np.isclose(curves["error"], A.ERROR) & (curves["param"] == settings[m])].iloc[0]
            g = city[(city["placement"] == "P2") & np.isclose(city["share"], share) & (city["method"] == m) & (city["mode"] == "F0")][["found_share", "false_share", "checks_done"]].mean()
            check(all(abs(g[k] - ref[k]) < 1e-9 * max(1, abs(ref[k])) for k in g.index), f"fleet (F0), {m} at {share:.0%} fixed equals script 63: found {g['found_share']:.1%}, false {g['false_share']:.1%}")
    print("\nSUMMARY (64 trial)  [Simulated, tuning seeds 1 to 5, a code check, not a result; no link with any ward trait is computed]")
    show_city(A.city_table(city))


def show_city(table):
    for r in table[(table["mode"] != "C0") | np.isclose(table["share"], A.MAIN_SHARE)].sort_values(["placement", "share", "method", "mode"], ascending=[False, True, True, True]).to_dict("records"):
        text = "" if r["mode"] == "C0" else f" | found {r['found_share']:.1%}, false {r['false_share']:.1%} | false alarm cell-days {r['fa_cell_days']:,.0f} | {r['checks_done'] / C.SIM_DAYS:.0f} checks a day"
        print(f"  {r['placement']} {r['share']:4.0%} fixed {r['method']:<4} {r['mode']:<8} known {r['known']:.1%}, strict {r['known_strict']:.1%}, own spot {r['known_spot']:.1%}{text}")


def lock():
    made = T.write_or_check_lock(LOCK, A.make_lock(), OUT)
    print(f"lock {'written' if made else 'is unchanged'}: {LOCK.name}")


def test():
    if not LOCK.exists():
        sys.exit("STOP: no lock. Run: python scripts/64_fairness_rerun.py lock")
    T.write_or_check_lock(LOCK, A.make_lock(), OUT)
    A.run("test", list(A.TEST_SEEDS), json.loads(LOCK.read_text(encoding="utf-8"))["settings"], OUT)
    print("test runs complete: now run the step report")


def iv(d):
    return f"{d['est']:+.2f} ({d['lo']:+.2f} to {d['hi']:+.2f})"


def report():
    T.write_or_check_lock(LOCK, A.make_lock(), OUT)
    group = json.loads(LOCK.read_text(encoding="utf-8"))["bottom_fifth_wards"]
    wards, city = A.read_runs(OUT, "test", A.TEST_SEEDS)
    common_checks(wards, city, list(A.TEST_SEEDS))
    tab = pd.read_csv(A.WARDS).sort_values("ward_no").reset_index(drop=True)
    results = {}
    for p, s, m, k in A.cases():
        results[p, s, m, k] = A.analyse(A.select(wards, p, s, m), A.select(city, p, s, m), tab["ward_no"], tab[C.FAIR_PRIMARY_TRAIT], group, k)
    tests, cities = A.test_table(results), A.city_table(city)
    old = pd.read_csv(TESTS39).set_index(["placement", "test"])
    firm, links = {}, {}
    for s in A.SHARES:
        for m in A.METHODS:
            for k in A.COUNTS:
                r = {p: results[p, s, m, k] for p in C.FAIR_PLACEMENTS}
                f3 = {p: A.both_closings(f["verdict"] for f in r[p]["fixes"].values()) for p in r}
                firm[f"{s:g}|{m}|{k}"] = dict(T1=FR.firm({p: r[p]["t1"]["verdict"] for p in r}), T2=FR.firm({p: r[p]["t2"]["verdict"] for p in r}), F3=FR.firm(f3), F3_by_layout=f3)
            for p in C.FAIR_PLACEMENTS:
                links[f"{p}|{s:g}|{m}"] = {c: A.checks_link(A.select(wards, p, s, m), tab, c) for c in ("road_km", "bus_covered_km")}
    for p in C.FAIR_PLACEMENTS:
        r = results[p, A.MAIN_SHARE, A.MAIN_METHOD, A.MAIN_COUNT]["t1"]["c0"]
        was = old.loc[(p, "T1 rho C0")]
        check(was["lo"] <= r["est"] <= was["hi"], f"{p}: complaints alone moved only a little, {r['est']:+.3f} against {was['est']:+.3f} in script 39")
    F.save_table(tests, OUT / "tests_64.csv")
    F.save_table(cities, OUT / "city_64.csv")
    F.save_table(wards.groupby(["placement", "share", "method", "mode", "ward_no"], as_index=False)[["potholes", *A.COUNTS, "checks"]].sum().assign(label="Simulated, sum over 20 seeds"), OUT / "wards_64.csv")
    (OUT / "summary_64.json").write_text(json.dumps(dict(script="64", label="Simulated", verdicts=firm, checks_against_sc_st_share=links, problems=problems), indent=2, default=float), encoding="utf-8")

    print("\nSUMMARY (64)  [Simulated, seeds 301 to 320, scored once]")
    print(f"HEADLINE: {A.MAIN_METHOD}, {A.MAIN_SHARE:.0%} fixed, {A.CHECKS} checks a day, {A.ERROR:.0%} wrong, planned count")
    for p in C.FAIR_PLACEMENTS:
        r, o = results[p, A.MAIN_SHARE, A.MAIN_METHOD, A.MAIN_COUNT], old.loc[(p, "T1 F0 minus C0")]
        t1, t2 = r["t1"], r["t2"]
        print(f"  {p}: T1 C0 {iv(t1['c0'])}, F0 {iv(t1['f0'])}, F0 minus C0 {iv(t1['diff'])}, Holm p {t1['holm_p']:.3f}: {t1['verdict']}   [script 39: {iv(o)}, {o['verdict']}]")
        print(f"      T2 {iv(t2)}, Holm p {t2['holm_p']:.3f}: {t2['verdict']}   [script 39: {iv(old.loc[(p, 'T2 rho C0 vs F0')])}]")
        for mode, f in r["fixes"].items():
            print(f"      {mode:<8} bottom fifth {f['coverage']['est'] * 100:+.1f} points ({f['coverage']['lo'] * 100:+.1f} to {f['coverage']['hi'] * 100:+.1f}), city {f['known_diff'] * 100:+.1f}, false alarm cell-days {f['fa_change']:+.1%}: {f['verdict']}" + (f" ({', '.join(f['why'])})" if f["why"] else ""))
    print("  over both layouts: " + ", ".join(f"{k} {v}" for k, v in firm[f"{A.MAIN_SHARE:g}|{A.MAIN_METHOD}|{A.MAIN_COUNT}"].items() if k != "F3_by_layout"))
    print("T1 F0 minus C0 in every case")
    for (p, s, m, k), r in results.items():
        print(f"  {p} {s:4.0%} {m} {k:<12} {iv(r['t1']['diff'])} {r['t1']['verdict']:<13} F0 {iv(r['t1']['f0'])} | T2 {iv(r['t2'])} {r['t2']['verdict']}")
    print("over both layouts")
    for k, v in firm.items():
        print(f"  {k:<22} T1 {v['T1']} | T2 {v['T2']} | F3 {v['F3']}")
    print("photo checks against SC/ST share (negative = fewer checks in wards with a higher share), descriptive")
    for k, v in links.items():
        print(f"  {k:<12} per road km {iv(v['road_km'])}, per bus road km {iv(v['bus_covered_km'])}")
    print("city")
    show_city(cities)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["trial", "lock", "test", "report"])
    a = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    dict(trial=trial, lock=lock, test=test, report=report)[a.stage]()
    print(f"minutes {(time.time() - t0) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

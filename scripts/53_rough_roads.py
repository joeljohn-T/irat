import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import hard_misses as H
from irat import sim_eval as E


def variants():
    out = [dict(name="no_rough_roads", cfg=dict(mode="P2"), kind="rough", params=[0.0, C.ROUGH_VERSIONS[0], C.ROUGH_FA_PER_KM])]
    return out + [dict(name=f"{version}_{100 * s:.0f}", cfg=dict(mode="P2"), kind="rough", params=[s, version, C.ROUGH_FA_PER_KM]) for version in C.ROUGH_VERSIONS for s in C.ROUGH_SHARES if s > 0]


def by_version(table):
    zero = table[table["variant"] == "no_rough_roads"]
    return pd.concat([p for v in C.ROUGH_VERSIONS for p in (zero.assign(version=v), table[(table["variant"] != "no_rough_roads") & (table["version"] == v)])], ignore_index=True)


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--trial", action="store_true")
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--minutes", type=float)
    args = a.parse_args(argv)
    t0 = time.time()
    todo = variants()
    extra = "rough share at which each exit metric of map minus baseline reaches 0, straight line between the shares tried, and the first share tried without a WIN"
    study = H.Study("53", C.ROUGH_RESULTS, todo, extra, args.trial, args.workers, args.minutes)
    tables = study.run()
    if tables is None:
        return 0
    keys = {v["name"]: dict(version=v["params"][1], rough_share=v["params"][0], input_label="Assumed") for v in todo}
    methods, compare = (by_version(t) for t in H.collect(tables, keys))
    cross = H.crossing_table(compare, "version", "rough_share")
    study.finish(compare)
    real = {}
    for name, t in tables.items():
        one = t.drop_duplicates("seed")
        real[name] = dict(rough_cell_days=float(one["rough_share_real"].mean()), rough_and_empty_cell_days=float(one["rough_empty_share_real"].mean()))
        want, got = keys[name]["rough_share"], real[name]["rough_cell_days"]
        patched = keys[name]["version"] == "patched_smooth"
        ok = got <= want + 0.001 and real[name]["rough_and_empty_cell_days"] == 0 if patched else abs(got - want) < 0.001
        study.check(ok, f"{name}: {got:.3f} of route cell-days are rough, {real[name]['rough_and_empty_cell_days']:.3f} rough and without a pothole")
    if args.trial:
        study.check(H.same_as_tuning(tables["no_rough_roads"], study.seeds), "with no rough roads the map equals script 21 and the baselines are within 0.5% of it")
    other = C.MISS_RESULTS / "runs"
    pairs = [(H.run_file(study.out, "no_rough_roads", s), other / f"P2_hidden0_{s}.csv") for s in study.seeds]
    if not args.trial and all(b.exists() for _, b in pairs):
        same = all(pd.read_csv(a)[list(E.REPORTED)].equals(pd.read_csv(b)[list(E.REPORTED)]) for a, b in pairs)
        study.check(same, "with no rough roads the numbers equal script 52 with no hidden potholes")
    methods.to_csv(study.out / "methods_53.csv", index=False)
    compare.to_csv(study.out / "compare_53.csv", index=False)
    cross.to_csv(study.out / "crossing_53.csv", index=False)
    verdicts = {n: dict(zip(g["baseline"], g["verdict"])) for n, g in compare.groupby("variant", sort=False)}
    lost = H.first_not_win(compare, "version", "rough_share")
    summary = dict(script="53", trial=args.trial, seeds=study.seeds, settings=study.settings, rough_fa_per_km=C.ROUGH_FA_PER_KM, good_fa_per_km=C.SIM_FA_PER_KM, map_believes_fa_per_km=C.SIM_FA_PER_KM,
                   rough_shares=C.ROUGH_SHARES, inputs_from=study.source, verdicts=verdicts, first_share_without_a_win=lost, realised=real, problems=study.problems,
                   labels="Simulated; the rough share is Assumed; 0.52 and 14.3 false alarms per km are Measured on small samples and 14.3 is an upper value")
    (study.out / "summary_53.json").write_text(json.dumps(summary, indent=2))

    print("\nSUMMARY (53)  more false alarms on rough roads  " + ("TRIAL on tuning seeds, not a result" if args.trial else f"seeds {study.seeds[0]} to {study.seeds[-1]}") + "  [Simulated; rough share Assumed]")
    for v in todo:
        n = v["name"]
        print(f"{n}: against B1 {verdicts[n]['B1']}, against B2 {verdicts[n]['B2']}")
        for m in H.METHODS:
            print(f"  {m:<4}" + "  ".join(f"{k} {H.cell(methods, n, m, k)}" for k in C.EVAL_METRICS))
        for b in E.BASELINES:
            c = compare[(compare["variant"] == n) & (compare["baseline"] == b)].drop_duplicates("metric")
            print(f"  map minus {b}: " + "  ".join(f"{r.metric} {H.show(r.diff)} [{H.show(r.low)}, {H.show(r.high)}]" for r in c.itertuples()))
    print("rough share where the map stops being better, per number:")
    for r in cross.itertuples():
        print(f"  {r.version} against {r.baseline}  {r.metric:<20} {r.kind} {H.show(r.rough_share)}")
    print("first share tried without a WIN:")
    for r in lost:
        print(f"  {r['version']} against {r['baseline']}: " + ("none, WIN at every share tried" if r["verdict"] is None else f"{r['rough_share']:g} ({r['verdict']})"))
    return study.end(t0)


if __name__ == "__main__":
    sys.exit(main())

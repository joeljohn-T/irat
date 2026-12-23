import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import hard_misses as H
from irat import sim_eval as E


def variants():
    return [dict(name=f"{layout}_hidden{100 * u:.0f}", cfg=dict(mode=layout), kind="hidden", params=[u]) for layout in C.MISS_LAYOUTS for u in C.MISS_SHARES]


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--trial", action="store_true")
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--minutes", type=float)
    args = a.parse_args(argv)
    t0 = time.time()
    todo = variants()
    extra = "hidden share where the mean of map minus baseline on detect_route_never reaches 0, straight line between the shares tried"
    study = H.Study("52", C.MISS_RESULTS, todo, extra, args.trial, args.workers, args.minutes)
    tables = study.run()
    if tables is None:
        return 0
    keys = {v["name"]: dict(layout=v["cfg"]["mode"], hidden_share=v["params"][0], input_label="Assumed") for v in todo}
    methods, compare = H.collect(tables, keys)
    cross = H.crossing_table(compare, "layout", "hidden_share")
    study.finish(compare)
    real = {}
    for name, t in tables.items():
        one = t.drop_duplicates("seed")
        real[name] = dict(hidden=float(one["hidden_share_real"].mean()), detect=float(one["mean_detect_real"].mean()))
        want = keys[name]["hidden_share"]
        study.check(abs(real[name]["hidden"] - want) < 0.01 and abs(real[name]["detect"] - C.SIM_DETECT_PER_PASS) < 0.01, f"{name}: hidden share {real[name]['hidden']:.3f}, mean detection chance {real[name]['detect']:.3f}")
    if args.trial:
        study.check(H.same_as_tuning(tables["P2_hidden0"], study.seeds), "with no hidden potholes the map equals script 21 and the baselines are within 0.5% of it")
    methods.to_csv(study.out / "methods_52.csv", index=False)
    compare.to_csv(study.out / "compare_52.csv", index=False)
    cross.to_csv(study.out / "crossing_52.csv", index=False)
    verdicts = {n: dict(zip(g["baseline"], g["verdict"])) for n, g in compare.groupby("variant", sort=False)}
    lost = H.first_not_win(compare, "layout", "hidden_share")
    never = cross[cross["metric"] == "detect_route_never"]
    never_rows = [dict(layout=r.layout, baseline=r.baseline, kind=r.kind, hidden_share=None if math.isnan(r.hidden_share) else r.hidden_share) for r in never.itertuples()]
    summary = dict(script="52", trial=args.trial, seeds=study.seeds, settings=study.settings, detect_per_pass=C.SIM_DETECT_PER_PASS, hidden_shares=C.MISS_SHARES, inputs_from=study.source,
                   verdicts=verdicts, never_flagged_crossing=never_rows, first_share_without_a_win=lost, realised=real, problems=study.problems,
                   labels="Simulated; the hidden share is Assumed; the average detection chance per pass is Measured on a small sample")
    (study.out / "summary_52.json").write_text(json.dumps(summary, indent=2))

    print("\nSUMMARY (52)  potholes the detector can never see  " + ("TRIAL on tuning seeds, not a result" if args.trial else f"seeds {study.seeds[0]} to {study.seeds[-1]}") + "  [Simulated; hidden share Assumed]")
    for v in todo:
        n = v["name"]
        print(f"layout {keys[n]['layout']}, hidden share {keys[n]['hidden_share']:.3f}: against B1 {verdicts[n]['B1']}, against B2 {verdicts[n]['B2']}")
        for m in H.METHODS:
            print(f"  {m:<4}" + "  ".join(f"{k} {H.cell(methods, n, m, k)}" for k in C.EVAL_METRICS))
        for b in E.BASELINES:
            c = compare[(compare["variant"] == n) & (compare["baseline"] == b)]
            print(f"  map minus {b}: " + "  ".join(f"{r.metric} {H.show(r.diff)} [{H.show(r.low)}, {H.show(r.high)}]" for r in c.itertuples()))
    print("hidden share where the map stops missing fewer potholes than the baseline (detect_route_never):")
    for r in never.itertuples():
        print(f"  layout {r.layout} against {r.baseline}: {r.kind} {H.show(r.hidden_share)}")
    return study.end(t0)


if __name__ == "__main__":
    sys.exit(main())

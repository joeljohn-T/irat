import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import bundle as B
from irat import compare as V
from irat import config as C
from irat import sim_map as M
from irat import sim_passes as P
from irat import sim_run as R
from irat import sim_truth as S

SAVED = C.RESULTS / "phase4_22_test"
CLOSE = 0.001
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def events_per_day(cfg, inp):
    cov, centres = inp.cov(cfg["res"], cfg["gps_sd"])
    mean = S.mean_from_median(cfg["repair_median"])
    rates = S.arrival_rates(inp.standing, mean, cfg["arrival_scale"], S.day_months(C.SIM_START_DATE, C.SIM_DAYS), C.SIM_MONSOON_MONTHS, cfg["monsoon_mult"])
    truth = S.make_truth(C.DASH_SEED, inp.probs(cfg["mode"]), inp.standing, mean, rates, cfg["arrival_scale"])
    ps = P.simulate_passes(C.DASH_SEED, truth, cov, share=cfg["share"], d=cfg["d"], fa_per_km=cfg["fa"], repeat_share=cfg["repeat_share"], repeat_p=cfg["repeat_p"])
    return ps, centres


def main():
    t0 = time.time()
    need = [SAVED / "lock_22.json", SAVED / "runs" / "central.json", SAVED / "runs" / "central.csv", C.DASH_DIR / "city" / "map_cells_101_P2.csv"]
    gone = [str(p) for p in need if not p.exists()]
    if gone:
        sys.exit("Missing files:\n  " + "\n  ".join(gone))
    lock = json.loads((SAVED / "lock_22.json").read_text())
    theta = float(lock["settings"]["B1"][0])
    cfg = R.default_cfg(mode=C.DASH_PLACEMENT)
    same = json.loads(json.dumps(cfg, sort_keys=True, default=float)) == json.loads((SAVED / "runs" / "central.json").read_text())["cfg"]
    check(same, "settings equal the central run of script 22")
    check(C.DASH_SEED in lock["seeds"] and C.DASH_SEED not in C.SIM_SEEDS_TUNE, f"simulated year {C.DASH_SEED} is a test year; nothing is tuned here")
    inp = R.Inputs()
    arr = B.seed_arrays(C.DASH_SEED, cfg, inp)
    ps, centres = events_per_day(cfg, inp)
    check(np.array_equal(ps["n_pass"], arr["n_pass"]) and np.array_equal(ps["n_seen"], arr["n_seen"]), "both maps get exactly the same bus passes and detections")
    print("running the minor project's method for 365 days ...")
    score = M.decayed_score(ps["n_events"], C.BASELINE_DECAY_PER_DAY)
    flags = M.baseline_flags(score, theta, centres, arr["route"], C.BASELINE_HDBSCAN)

    keep = np.flatnonzero(arr["route"])
    cells = np.asarray(arr["cells"], dtype=object)[keep]
    old, new, count, post, n_pass = flags[:, keep], arr["flags"][:, keep], arr["count"][:, keep], arr["post"][:, keep], ps["n_pass"][:, keep]
    check(pd.read_csv(need[3])["cell"].tolist() == cells.tolist(), f"{len(cells):,} map cells, the same as in the dashboard bundle")
    saved = pd.read_csv(SAVED / "runs" / "central.csv", dtype={"param": str})
    saved = saved[saved["seed"] == C.DASH_SEED].set_index("method")
    table = V.daily(old, new, count)
    off = {}
    for name, method in (("new", "map"), ("old", "B1")):
        for col, metric in ((f"{name}_flagged", "flagged_cell_days"), (f"{name}_false", "fa_cell_days")):
            got, want = int(table[col].sum()), int(saved.loc[method, metric])
            off[f"{name} {metric}"] = got - want
            limit = 0 if name == "new" else CLOSE * want
            check(abs(got - want) <= limit, f"{name} map, {metric}: {got:,} here, {want:,} in script 22" + ("" if got == want else " (within 0.1%: ties in the clustering step)"))

    events = V.repair_events(old, new, count)
    sh = V.shares(events)
    check(sum(sh["counts"].values()) == sh["repairs"] > 0, f"{sh['repairs']:,} repaired spots that both maps had flagged, each in one of four groups")
    picked = V.typical(events, C.SIM_DAYS)
    check(set(picked["outcome"]) == {k for k, n in sh["counts"].items() if n}, f"one typical example for each of {len(picked)} groups")
    runs = V.to_runs(old, cells)
    check(np.array_equal(V.from_runs(runs, cells, C.SIM_DAYS), old), f"{len(runs):,} flag periods of the old map read back exactly")

    out = C.CMP_RESULTS
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / "old_flags.csv.gz", index=False)
    table.to_csv(out / "daily.csv", index=False)
    events.assign(cell=cells[events["cell"]]).to_csv(out / "repairs.csv", index=False)
    V.example_days(picked, old, new, count, post, n_pass).to_csv(out / "examples.csv", index=False)
    summary = dict(script="50", label="Simulated", seed=C.DASH_SEED, placement=C.DASH_PLACEMENT, old_threshold=theta, map_threshold=C.MATCH_FA_THRESHOLD, **sh,
                   old_missed_share=V.missed_share(table, "old"), new_missed_share=V.missed_share(table, "new"), old_false=int(table["old_false"].sum()), new_false=int(table["new_false"].sum()),
                   difference_from_script_22=off, scikit_learn=version("scikit-learn"), problems=problems)
    (out / "summary_50.json").write_text(json.dumps(summary, indent=2))

    print("\nSUMMARY (50)  minor and major map on the same simulated year  [Simulated]")
    print(f"repaired spots both maps had flagged: {sh['repairs']:,}")
    print(f"  flag removed before a new pothole came: new map {sh['new_cleared']:,} ({100 * sh['new_share']:.1f}%), old map {sh['old_cleared']:,} ({100 * sh['old_share']:.1f}%)")
    print("  " + ", ".join(f"{V.OUTCOME_NAMES[k].lower()} {n:,}" for k, n in sh["counts"].items()))
    print(f"false alarm cell-days: new {summary['new_false']:,}, old {summary['old_false']:,}")
    print(f"cells with a pothole but no flag, average day: new {100 * summary['new_missed_share']:.1f}%, old {100 * summary['old_missed_share']:.1f}%")
    print(f"minutes {(time.time() - t0) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

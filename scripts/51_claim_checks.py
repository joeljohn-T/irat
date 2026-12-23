import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import bundle as B
from irat import checks as K
from irat import compare as V
from irat import config as C
from irat import dash as D
from irat import sim_complaints as SC
from irat import sim_map as M
from irat import sim_passes as P
from irat import sim_recheck as RC
from irat import sim_run as R
from irat import schedule as S

problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def fairness_counts():
    folder = C.FAIR_DIR / "test_39"
    wards = pd.read_csv(C.FAIR_DIR / "wards_35.csv").set_index("ward_no")[C.FAIR_PRIMARY_TRAIT]
    saved = pd.read_csv(C.RESULTS / "phase7_39_test" / "modes_39.csv").set_index(["placement", "mode"])["city_known"]
    tests = pd.read_csv(C.RESULTS / "phase7_39_test" / "tests_39.csv")
    out = {}
    for placement in C.FAIR_PLACEMENTS:
        rows = pd.concat([pd.read_csv(folder / f"ward_{placement}_{s}.csv.gz") for s in C.SIM_SEEDS_TEST], ignore_index=True)
        seen = K.seen_counts(rows)
        check(abs(seen["area_flagged"] - saved[(placement, "F0")]) < 1e-3 and abs(seen["complaints"] - saved[(placement, "C0")]) < 1e-3, f"layout {placement}: shares equal script 39 ({seen['area_flagged']:.3f} and {seen['complaints']:.3f})")
        old, new = (K.gap_change(rows, wards, c) for c in ("known", "known_on_route"))
        t = D.test_rows(tests, placement).set_index("test").loc["T1 F0 minus C0"]
        check(abs(old["change"] - t["est"]) < 1e-3 and abs(old["lo"] - t["lo"]) < 1e-3 and abs(old["hi"] - t["hi"]) < 1e-3, f"layout {placement}: the gap test equals script 39 ({old['change']:+.3f}, {old['lo']:+.3f} to {old['hi']:+.3f})")
        out[placement] = dict(seen=seen, gap_area=old, gap_seen=new)
    return out


def complaint_closing():
    inp = SC.load_inputs()
    wards = pd.read_csv(C.FAIR_DIR / "wards_35.csv").sort_values("ward_no").reset_index(drop=True)
    haz = pd.read_csv(C.FAIR_DIR / "hazard_37.csv").sort_values("ward_no").reset_index(drop=True)
    order, idx = SC.ward_index(wards["ward_no"], inp["pieces"])
    check(haz["ward_no"].tolist() == wards["ward_no"].tolist(), "complaint rates and wards are in the same order")
    cov = R.Inputs().cov(9, C.SIM_GPS_SD_M)[0]
    hazard = {p: haz[f"h_{p}"].to_numpy(float) for p in C.FAIR_PLACEMENTS}
    ctx = RC.make_context(inp, cov, order, idx, hazard, wards[C.FAIR_PRED_COLUMN].to_numpy(float), C.MATCH_FA_THRESHOLD)
    out = {}
    for placement in C.FAIR_PLACEMENTS:
        base, late = 0, {d: 0 for d in C.CHK_CLOSE_DAYS}
        same = True
        for seed in C.SIM_SEEDS_TUNE:
            st = RC.prepare(seed, placement, ctx)
            empty = st["count"] == 0
            base += int((RC.evaluate(st, "F0", ctx)["flags"] & empty).sum())
            for d in C.CHK_CLOSE_DAYS:
                late[d] += K.closing_delay(st, ctx, d, RC)
            same &= K.closing_delay(st, ctx, 0, RC) == int((RC.evaluate(st, "F3", ctx)["flags"] & empty).sum())
        check(same, f"layout {placement}: closing on the repair day equals the method of script 39")
        out[placement] = {str(d): late[d] / base - 1 for d in C.CHK_CLOSE_DAYS}
    return out


def improved_old_map():
    lock = json.loads((C.RESULTS / "phase4_22_test" / "lock_22.json").read_text())
    theta, empty_passes = lock["settings"]["B2"][0]
    inp = R.Inputs()
    cfg = R.default_cfg(mode=C.DASH_PLACEMENT)
    arr = B.seed_arrays(C.DASH_SEED, cfg, inp)
    cov, centres = inp.cov(cfg["res"], cfg["gps_sd"])
    truth = SC.truth_for(C.DASH_SEED, C.DASH_PLACEMENT, SC.load_inputs())
    ps = P.simulate_passes(C.DASH_SEED, truth, cov, share=cfg["share"], d=cfg["d"], fa_per_km=cfg["fa"], repeat_share=cfg["repeat_share"], repeat_p=cfg["repeat_p"])
    check(np.array_equal(ps["n_pass"], arr["n_pass"]) and np.array_equal(ps["n_seen"], arr["n_seen"]), "the improved old map gets the same bus passes")
    score = M.decayed_score(ps["n_events"], C.BASELINE_DECAY_PER_DAY, int(empty_passes), ps["n_pass"], ps["n_seen"])
    flags = M.baseline_flags(score, float(theta), centres, arr["route"], C.BASELINE_HDBSCAN)[:, np.flatnonzero(arr["route"])]
    count = arr["count"][:, np.flatnonzero(arr["route"])]
    saved = pd.read_csv(C.RESULTS / "phase4_22_test" / "runs" / "central.csv", dtype={"param": str})
    want = int(saved[(saved["seed"] == C.DASH_SEED) & (saved["method"] == "B2")]["fa_cell_days"].iloc[0])
    got = int((flags & (count == 0)).sum())
    check(abs(got - want) <= 0.001 * want, f"improved old map, false alarm cell-days: {got:,} here, {want:,} in script 22")
    events = pd.read_csv(C.CMP_RESULTS / "repairs.csv")
    cells = pd.Index(np.asarray(arr["cells"], dtype=object)[np.flatnonzero(arr["route"])])
    c, d = cells.get_indexer(events["cell"]), events["day"].to_numpy()
    check(bool((c >= 0).all()) and bool((count[d, c] == 0).all()), f"{len(events):,} repaired spots read from script 50")
    off, refill = V.next_true(~flags)[d, c], V.next_true(count > 0)[d, c]
    clears = off < np.minimum(refill, V.NEVER)
    return dict(repairs=len(events), cleared=int(clears.sum()), share=float(clears.mean()), empty_passes=int(empty_passes), false_alarms=got)


def repair_plan():
    p = pd.read_csv(C.TIER4_DIR / "potholes_31b.csv.gz", low_memory=False)
    p = p[~p["cost_outlier"].astype(bool)].reset_index(drop=True)
    cost, ids = S.to_int_costs(p["cost_rs"]), p["fms_row"].to_numpy()
    budget, cap = S.budget_from_share(int(cost.sum()), C.BUDGET_CENTRAL), C.CREW_CENTRAL
    s, t = p["repair_mm"].map(C.TIER4_SEVERITY_VALUE).to_numpy(float), p["road_class"].map(C.TIER4_ROAD_VALUE).to_numpy(float)
    w = np.asarray(C.AHP_WEIGHTS, float)
    grid = pd.read_csv(C.RESULTS / "phase6_33_schedule" / "grid_33.csv")
    drop = pd.read_csv(C.RESULTS / "phase6_34_sensitivity" / "schedule_34.csv")
    central = grid[grid["central"]].set_index("scheduler")["total_score"]
    no_c = drop[drop["variant"] == "drop C"].set_index("scheduler")["total_score"]
    out = {}
    for name, score, totals in (("central", s * w[0] + t * w[1] + p[f"conf_s{C.CONF_SEEDS[0]:02d}"].to_numpy(float) * w[2], central), ("certainty_left_out", (s * w[0] + t * w[1]) / (w[0] + w[1]), no_c)):
        si = S.to_int_scores(np.round(score, 6))
        g = K.tie_gains(si, cost, ids, budget, cap, totals["OR-Tools CP-SAT"] * C.SCORE_SCALE)
        want = totals["OR-Tools CP-SAT"] / totals["ranked list"] - 1
        check(abs(g["file_order"] - want) < 1e-3, f"repair plan, {name.replace('_', ' ')}: gain {g['file_order']:.3f} equals the saved {want:.3f}")
        out[name] = g
    done = p["fms_status"].isin(C.FMS_DONE_STATUS)
    return dict(**out, potholes=len(p), already_done=int(done.sum()))


def neighbour_blocks():
    import geopandas as gpd
    from sklearn.cluster import KMeans
    w = pd.read_csv(C.FAIR_DIR / "wards_35.csv").sort_values("ward_no").reset_index(drop=True)
    g = gpd.read_file(C.DASH_DIR / "geo" / "wards.geojson").to_crs(32643).set_index("ward_no").geometry.centroid
    xy = np.column_stack([g.x.reindex(w["ward_no"]), g.y.reindex(w["ward_no"])])
    check(bool(np.isfinite(xy).all()), "every ward has a place on the map")
    out = {}
    for m in C.FAIR_MEASURES_MAIN:
        rows = []
        for k in C.CHK_BLOCKS:
            blocks = KMeans(k, n_init=10, random_state=0).fit_predict(xy)
            lo, hi, p = K.block_interval(w[C.FAIR_PRIMARY_TRAIT].to_numpy(float), w[m].to_numpy(float), blocks, C.BOOTSTRAP_N, C.FAIR_BOOT_SEED)
            rows.append(dict(blocks=k, lo=lo, hi=hi, p=p, clear=bool(lo > 0 or hi < 0)))
        out[m] = rows
    return out


def main():
    t0 = time.time()
    need = [C.FAIR_DIR / "wards_35.csv", C.FAIR_DIR / "hazard_37.csv", C.TIER4_DIR / "potholes_31b.csv.gz", C.CMP_RESULTS / "repairs.csv", C.DASH_DIR / "geo" / "wards.geojson"]
    need += [C.FAIR_DIR / "test_39" / f"ward_{p}_{s}.csv.gz" for p in C.FAIR_PLACEMENTS for s in C.SIM_SEEDS_TEST]
    gone = [str(p) for p in need if not p.exists()]
    if gone:
        sys.exit("Missing files:\n  " + "\n  ".join(gone))
    print("1 of 5: which potholes a bus can really see (saved test runs, nothing rerun)")
    fair = fairness_counts()
    print("2 of 5: late closing of complaints (tuning years only)")
    late = complaint_closing()
    print("3 of 5: an improved version of the old map")
    old = improved_old_map()
    print("4 of 5: ties in the repair plan")
    plan = repair_plan()
    print("5 of 5: neighbouring wards treated as blocks")
    blocks = neighbour_blocks()
    out = C.CHK_RESULTS
    out.mkdir(parents=True, exist_ok=True)
    (out / K.SUMMARY).write_text(json.dumps(dict(script="51", note=K.FIXED_NOTE, fairness=fair, closing=late, improved_old_map=old, repair_plan=plan, blocks=blocks, problems=problems), indent=2))

    print("\nSUMMARY (51)  checks of the main claims, " + K.FIXED_NOTE)
    for p in C.FAIR_PLACEMENTS:
        s, g = fair[p]["seen"], fair[p]["gap_seen"]
        print(f"layout {p} [Simulated]: area flagged {s['area_flagged']:.1%}, on a bus route and flagged {s['bus_seen']:.1%}, complaints {s['complaints']:.1%}, both {s['both']:.1%}")
        print(f"  SC/ST gap, buses minus complaints, strict count: {g['change']:+.2f} ({g['lo']:+.2f} to {g['hi']:+.2f}); same wards missed: {g['same_wards']:+.2f} ({g['same_lo']:+.2f} to {g['same_hi']:+.2f})")
        print("  false alarms added by complaints: " + ", ".join(f"closed after {d} days {v:+.1%}" for d, v in late[p].items()))
    print(f"improved old map clears {old['cleared']:,} of {old['repairs']:,} ({old['share']:.1%}) [Simulated]")
    for k in ("central", "certainty_left_out"):
        print(f"repair plan, {k.replace('_', ' ')}: gain {plan[k]['file_order']:.1%}, cheapest first among ties {plan[k]['cheapest_first']:.1%} [Simulated]")
    print(f"potholes already marked as done: {plan['already_done']:,} of {plan['potholes']:,} [Measured]")
    for m, rows in blocks.items():
        print(f"{m}: " + ", ".join(f"{r['blocks']} blocks {r['lo']:+.2f} to {r['hi']:+.2f}" for r in rows) + " [Measured]")
    print(f"minutes {(time.time() - t0) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

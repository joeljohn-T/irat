import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import fuzzy as F
from irat import schedule as S

IN_POTHOLES = C.TIER4_DIR / "potholes_31b.csv.gz"
LOCK = C.RESULTS / "phase6_32_rankings" / "lock_32.json"
RES_DIR = C.RESULTS / "phase6_33_schedule"
OUT_SELECTED = C.TIER4_DIR / "selected_33.csv.gz"
SCHEDULERS = ("ranked list", "greedy per rupee", "OR-Tools CP-SAT")
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def as_json(v):
    return json.loads(json.dumps(v, default=str))


def lock_matches(lock, in_hash):
    now = dict(severity=C.TIER4_SEVERITY_VALUE, road=C.TIER4_ROAD_VALUE, ahp_pairwise=C.AHP_PAIRWISE, ahp_weights=C.AHP_WEIGHTS,
               fuzzy_spread=C.FUZZY_SPREAD, top_k=C.TOP_K, seeds=list(C.CONF_SEEDS), potholes_31b_sha256=in_hash)
    return [k for k, v in now.items() if as_json(v) != lock.get(k)]


def scores_for(p, seed):
    s, t, r = p["S"].to_numpy(float), p["T"].to_numpy(float), p["R"].to_numpy(float)
    x = np.column_stack([s, t, p[f"conf_s{seed:02d}"].to_numpy(float)])
    wc = np.array(C.AHP_WEIGHTS)
    out = {
        "crisp": F.weighted_score(x, wc),
        "chang": F.weighted_score(x, F.chang_weights(C.AHP_PAIRWISE, C.FUZZY_SPREAD)),
        "buckley": F.weighted_score(x, F.buckley_weights(C.AHP_PAIRWISE, C.FUZZY_SPREAD)),
        "topsis": F.topsis_score(x, wc),
        "harm": F.harm_score(s, t, r),
    }
    return {k: np.round(v, F.SCORE_DECIMALS) for k, v in out.items()}


def run_all(p, score_int, cost, budget, cap, time_s=None):
    ids = p["fms_row"].to_numpy()
    sels = {}
    sels["ranked list"] = S.ranked_list(score_int, cost, ids, budget, cap)
    sels["greedy per rupee"] = S.greedy_ratio(score_int, cost, ids, budget, cap)
    hint = sels["ranked list"] if score_int[sels["ranked list"]].sum() >= score_int[sels["greedy per rupee"]].sum() else sels["greedy per rupee"]
    sel, info = S.cpsat_solve(score_int, cost, budget, cap, hint=hint, time_s=time_s)
    sels["OR-Tools CP-SAT"] = sel
    return sels, info


def describe(p, sel, score_int, cost, budget, cap):
    o = S.outcome(sel, score_int, cost, p["repair_mm"].to_numpy(), p["ward_no"].to_numpy(), p["zone"].to_numpy(), p["S"].to_numpy(float))
    o["binding"] = S.binding(sel, cost, budget, cap)
    return o


def flat(o):
    return {k: v for k, v in o.items() if k != "zone_share"}


def main():
    t0 = time.time()
    for f in (IN_POTHOLES, LOCK):
        if not check(f.exists(), f"found {f.name}"):
            print("RESULT: run scripts 31b and 32 first")
            return
    RES_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(IN_POTHOLES)
    p = raw[~raw["cost_outlier"].astype(bool)].reset_index(drop=True)
    lock = json.loads(LOCK.read_text())
    diff = lock_matches(lock, sha256(IN_POTHOLES))
    check(not diff, f"inputs and constants equal the lock written by script 32 ({'no differences' if not diff else ', '.join(diff)})")
    check(len(p) == lock["n_potholes_kept"], f"{len(p):,} potholes kept, as in the lock")
    cost = S.to_int_costs(p["cost_rs"])
    check(bool((p["cost_rs"].to_numpy(float) > 0).all()) and bool((cost >= p["cost_rs"].to_numpy(float) - 1e-6).all()), "every cost is positive and rounded up to whole rupees, never down")
    total = int(cost.sum())
    seeds = list(C.CONF_SEEDS)
    ids = p["fms_row"].to_numpy()
    check(len(np.unique(ids)) == len(ids), "one row per pothole")
    print(f"         info: total estimated cost of the kept potholes Rs {total:,}")

    sc1 = scores_for(p, seeds[0])
    crisp1 = S.to_int_scores(sc1["crisp"])
    rows, zone_rows, solver_rows = [], [], []
    for share in C.BUDGET_SHARES:
        for cap in C.CREW_CAPACITY:
            budget = S.budget_from_share(total, share)
            sels, info = run_all(p, crisp1, cost, budget, cap)
            solver_rows.append(dict(budget_share=share, crew=cap, **{k: info[k] for k in ("status", "gap", "seconds")}))
            ok_limits = all(int(cost[s].sum()) <= budget and int(s.sum()) <= cap for s in sels.values())
            check(ok_limits, f"budget {share:.0%}, crew {cap:,}: every schedule keeps within both limits")
            best = crisp1[sels["OR-Tools CP-SAT"]].sum()
            check(best >= max(crisp1[sels["ranked list"]].sum(), crisp1[sels["greedy per rupee"]].sum()), f"budget {share:.0%}, crew {cap:,}: OR-Tools total is at least the other two ({info['status']}, gap {info['gap']:.4f})")
            for name, sel in sels.items():
                o = describe(p, sel, crisp1, cost, budget, cap)
                rows.append(dict(budget_share=share, crew=cap, scheduler=name, central=(share == C.BUDGET_CENTRAL and cap == C.CREW_CENTRAL), **flat(o)))
                if share == C.BUDGET_CENTRAL and cap == C.CREW_CENTRAL:
                    for z, v in o["zone_share"].items():
                        zone_rows.append(dict(scheduler=name, zone=z, share_repaired=v))
    grid = pd.DataFrame(rows)
    grid["total_score"] = grid["total_score"] / C.SCORE_SCALE
    grid.round(4).to_csv(RES_DIR / "grid_33.csv", index=False)
    pd.DataFrame(solver_rows).round(4).to_csv(RES_DIR / "solver_33.csv", index=False)
    pd.DataFrame(zone_rows).round(4).to_csv(RES_DIR / "zone_share_33.csv", index=False)

    budget_c = S.budget_from_share(total, C.BUDGET_CENTRAL)
    cap_c = C.CREW_CENTRAL
    central = grid[grid["central"]].set_index("scheduler")
    rl, gr, orr = central.loc["ranked list"], central.loc["greedy per rupee"], central.loc["OR-Tools CP-SAT"]
    verdict = S.exit_verdict(orr["total_score"], rl["total_score"], orr["deep_repaired"], rl["deep_repaired"], C.OR_MIN_GAIN)
    gain = (orr["total_score"] - rl["total_score"]) / rl["total_score"]
    gain_g = (orr["total_score"] - gr["total_score"]) / gr["total_score"]
    solver_note = "SOLVER ADDS LITTLE OVER GREEDY" if gain_g < C.OR_GREEDY_GAIN else "solver adds more than 1% over greedy"

    seed_rows = []
    for sd in seeds:
        sc = scores_for(p, sd)
        si = S.to_int_scores(sc["crisp"])
        sels, info = run_all(p, si, cost, budget_c, cap_c)
        tot = {k: int(si[v].sum()) for k, v in sels.items()}
        deep = {k: int((v & np.isin(p["repair_mm"].to_numpy(), C.DEEP_REPAIR_MM)).sum()) for k, v in sels.items()}
        seed_rows.append(dict(seed=sd, ranked=tot["ranked list"] / C.SCORE_SCALE, greedy=tot["greedy per rupee"] / C.SCORE_SCALE, cpsat=tot["OR-Tools CP-SAT"] / C.SCORE_SCALE,
                              deep_ranked=deep["ranked list"], deep_greedy=deep["greedy per rupee"], deep_cpsat=deep["OR-Tools CP-SAT"], status=info["status"], gap=info["gap"],
                              gain_vs_ranked=(tot["OR-Tools CP-SAT"] - tot["ranked list"]) / tot["ranked list"],
                              verdict=S.exit_verdict(tot["OR-Tools CP-SAT"], tot["ranked list"], deep["OR-Tools CP-SAT"], deep["ranked list"], C.OR_MIN_GAIN)))
    sd_df = pd.DataFrame(seed_rows)
    sd_df.round(4).to_csv(RES_DIR / "seeds_33.csv", index=False)
    verdict_counts = sd_df["verdict"].value_counts().to_dict()
    check(bool((sd_df["gap"] <= 1e-6).all()), f"CP-SAT proved the best total for all {len(sd_df)} confidence draws (largest gap {sd_df['gap'].max():.5f})")

    side_rows = []
    base_sel = None
    for key in ("crisp", "chang", "buckley", "topsis", "harm"):
        sc = sc1[key]
        elig = np.isfinite(sc)
        si = np.where(elig, S.to_int_scores(np.where(elig, sc, 0.0)), 0)
        cst = np.where(elig, cost, budget_c + 1)
        sel, info = S.cpsat_solve(si, cst, budget_c, cap_c, hint=S.greedy_ratio(si, cst, ids, budget_c, cap_c))
        sel = sel & elig
        if key == "crisp":
            base_sel = sel.copy()
        o = describe(p, sel, crisp1, cost, budget_c, cap_c)
        side_rows.append(dict(objective=key, eligible=int(elig.sum()), status=info["status"], gap=info["gap"], own_total=int(si[sel].sum()) / C.SCORE_SCALE,
                              crisp_total=o["total_score"] / C.SCORE_SCALE, repaired=o["repaired"], spent=o["spent"], deep_repaired=o["deep_repaired"],
                              mean_severity=o["mean_severity"], wards_with_repair=o["wards_with_repair"],
                              share_of_crisp_choice_also_chosen=float((sel & base_sel).sum() / base_sel.sum())))
    side = pd.DataFrame(side_rows)
    side.round(4).to_csv(RES_DIR / "side_33.csv", index=False)
    check(all(r["status"] in ("OPTIMAL", "FEASIBLE") for r in side_rows), "all five objective runs found a schedule")

    sel_out = pd.DataFrame({"fms_row": ids, "ward_no": p["ward_no"], "zone": p["zone"], "repair_mm": p["repair_mm"], "road_class": p["road_class"], "cost_int": cost})
    sels_c, _ = run_all(p, crisp1, cost, budget_c, cap_c)
    for name, sel in sels_c.items():
        sel_out[name.replace(" ", "_").replace("-", "_")] = sel.astype(int)
    sel_out.to_csv(OUT_SELECTED, index=False)

    summary = dict(script="33", potholes=len(p), total_cost_rs=total, budget_central_rs=budget_c, crew_central=cap_c,
                   central={k: flat(dict(v)) for k, v in central.to_dict(orient="index").items()},
                   gain_cpsat_vs_ranked=float(gain), gain_cpsat_vs_greedy=float(gain_g), verdict=verdict, solver_note=solver_note,
                   verdicts_over_20_draws=verdict_counts, gain_range_over_draws=[float(sd_df["gain_vs_ranked"].min()), float(sd_df["gain_vs_ranked"].max())],
                   problems=problems, labels="Schedules Simulated (real potholes, classes and costs; assumed budgets, crews and values; drawn confidence)")
    (RES_DIR / "summary_33.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\nSUMMARY (33)  scheduling [Simulated: real potholes and costs, assumed budget and crews]")
    print(f"central setting: budget {C.BUDGET_CENTRAL:.0%} = Rs {budget_c:,}, crew {cap_c:,} repairs; {len(p):,} potholes")
    for name in SCHEDULERS:
        r = central.loc[name]
        print(f"{name:<18} score {r['total_score']:>9,.1f}  repaired {int(r['repaired']):>5,}  spent Rs {int(r['spent']):>10,}  deep {int(r['deep_repaired']):>4,}  mean S {r['mean_severity']:.3f}  wards {int(r['wards_with_repair'])}  binds: {r['binding']}")
    print(f"OR-Tools gain over ranked list {gain * 100:+.1f}%, over greedy {gain_g * 100:+.1f}%")
    print(f"VERDICT: {verdict}   ({solver_note})")
    print(f"over 20 confidence draws: gain {sd_df['gain_vs_ranked'].min() * 100:+.1f}% to {sd_df['gain_vs_ranked'].max() * 100:+.1f}%; verdicts {verdict_counts}")
    pivot = grid[grid["scheduler"] == "ranked list"].set_index(["budget_share", "crew"])["total_score"]
    g2 = grid[grid["scheduler"] == "OR-Tools CP-SAT"].set_index(["budget_share", "crew"])["total_score"]
    for (sh, cp), v in ((g2 - pivot) / pivot).items():
        print(f"  budget {sh:.0%} crew {cp:>5,}: OR-Tools gain over ranked list {v * 100:+.1f}%")
    print("other objectives at the central setting (own total, crisp total, deep repairs, share of crisp choice kept):")
    for r in side.itertuples():
        print(f"  {r.objective:<8} eligible {r.eligible:,}  crisp {r.crisp_total:,.1f}  deep {r.deep_repaired}  same as crisp choice {r.share_of_crisp_choice_also_chosen * 100:.0f}%")
    print(f"minutes {(time.time() - t0) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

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
RES_DIR = C.RESULTS / "phase6_34_sensitivity"
DEPTH_RATIO = {40: 40 / 150, 75: 75 / 150, 100: 100 / 150, 150: 1.0}
MINOR_THREE_STEP = {40: 0.33, 75: 0.67, 100: 1.00, 150: 1.00}
ROAD_HALVES = {"arterial": 1.0, "sub_arterial": 0.5, "other": 0.25}
METHODS = ("chang", "buckley", "topsis", "harm")
SCHEDULERS = ("ranked list", "greedy per rupee", "OR-Tools CP-SAT")
VARIANTS = [
    dict(name="central", note="design values"),
    dict(name="severity by depth ratio", severity=DEPTH_RATIO, schedule=True, note="S = 40/150, 75/150, 100/150, 1"),
    dict(name="severity three steps", severity=MINOR_THREE_STEP, schedule=True, note="minor project's 0.33 / 0.67 / 1.00; 100 and 150 mm both 1.00 [Assumed mapping]"),
    dict(name="road values 1 / 0.5 / 0.25", road=ROAD_HALVES, schedule=True, note="T = 1, 0.5, 0.25"),
    dict(name="fuzzy spread 0.5", spread=0.5, note="Chang and Buckley with spread 0.5; the schedule uses crisp AHP so it does not change"),
    dict(name="fuzzy spread 2", spread=2.0, note="Chang and Buckley with spread 2; the schedule uses crisp AHP so it does not change"),
    dict(name="C fixed at median", conf="median", schedule=True, note="same C for every pothole"),
    dict(name="drop C", drop_c=True, schedule=True, note="weights renormalised over S and T"),
    dict(name="harm without R (S x T)", harm="ST", note="no crash term"),
    dict(name="harm without T (S x R)", harm="SR", note="no road term"),
    dict(name="harm with R from deaths", harm="SxTxRk", note="R ranks killed per road km"),
    dict(name="cost outliers kept", keep_outliers=True, schedule=True, note="86 more potholes; budget is 25% of the larger total"),
]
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


def drop_third(w):
    w = np.asarray(w, dtype=float).copy()
    w[2] = 0.0
    total = w.sum()
    return w / total if total > 0 else w


def variant_weights(v):
    spread = v.get("spread", C.FUZZY_SPREAD)
    w = {"crisp": np.array(C.AHP_WEIGHTS), "chang": F.chang_weights(C.AHP_PAIRWISE, spread), "buckley": F.buckley_weights(C.AHP_PAIRWISE, spread)}
    if v.get("drop_c"):
        w = {k: drop_third(x) for k, x in w.items()}
    return w


def variant_inputs(p, v, seed, conf_median):
    sev = v.get("severity", C.TIER4_SEVERITY_VALUE)
    road = v.get("road", C.TIER4_ROAD_VALUE)
    s = p["repair_mm"].map(sev).to_numpy(float)
    t = p["road_class"].map(road).to_numpy(float)
    if v.get("conf") == "median":
        c = np.full(len(p), conf_median)
    elif v.get("drop_c"):
        c = np.zeros(len(p))
    else:
        c = p[f"conf_s{seed:02d}"].to_numpy(float)
    return s, t, c


def variant_scores(p, v, seed, conf_median):
    s, t, c = variant_inputs(p, v, seed, conf_median)
    w = variant_weights(v)
    x = np.column_stack([s, t, c])
    kind = v.get("harm", "SxTxR")
    r = p["R"].to_numpy(float)
    if kind == "ST":
        harm = F.harm_score(s, t, np.where(np.isfinite(r), 1.0, np.nan))
    elif kind == "SR":
        harm = F.harm_score(s, np.ones(len(p)), r)
    elif kind == "SxTxRk":
        harm = F.harm_score(s, t, p["R_killed"].to_numpy(float))
    else:
        harm = F.harm_score(s, t, r)
    out = {
        "crisp": F.weighted_score(x, w["crisp"]),
        "chang": F.weighted_score(x, w["chang"]),
        "buckley": F.weighted_score(x, w["buckley"]),
        "topsis": F.topsis_score(x, w["crisp"]),
        "harm": harm,
    }
    return {k: np.round(a, F.SCORE_DECIMALS) for k, a in out.items()}


def pair(a, b, idx):
    k = F.top_count(len(idx))
    return F.overlap(F.topk_weights(a[idx], k), F.topk_weights(b[idx], k)), F.tau_b(a[idx], b[idx])


def ranking_rows(p, v, central_cache, conf_median, seeds):
    full = np.arange(len(p))
    sub = np.where(p["R"].notna().to_numpy())[0]
    acc = {m: [] for m in METHODS}
    shift, harm_shift = [], []
    for sd in seeds:
        sc = variant_scores(p, v, sd, conf_median)
        for m in ("chang", "buckley", "topsis"):
            acc[m].append(pair(sc["crisp"], sc[m], full))
        acc["harm"].append(pair(sc["crisp"], sc["harm"], sub))
        if central_cache is not None and len(p) == len(central_cache[sd]["crisp"]):
            shift.append(pair(central_cache[sd]["crisp"], sc["crisp"], full))
            ch = central_cache[sd]["harm"]
            harm_shift.append(pair(ch, sc["harm"], sub))
    rows = []
    for m in METHODS:
        a = np.array(acc[m], dtype=float)
        rows.append(dict(variant=v["name"], method=m, overlap_with_crisp=float(np.nanmean(a[:, 0])), tau_b_with_crisp=float(np.nanmean(a[:, 1])),
                         compared_on=len(sub) if m == "harm" else len(p)))
    extra = dict(variant=v["name"],
                 crisp_overlap_with_central=float(np.nanmean(np.array(shift)[:, 0])) if shift else float("nan"),
                 crisp_tau_with_central=float(np.nanmean(np.array(shift)[:, 1])) if shift else float("nan"),
                 harm_overlap_with_central_harm=float(np.nanmean(np.array(harm_shift)[:, 0])) if harm_shift else float("nan"))
    return rows, extra


def schedule_rows(p, v, conf_median, solve_seconds=None):
    sc = variant_scores(p, v, C.CONF_SEEDS[0], conf_median)
    si = S.to_int_scores(sc["crisp"])
    cost = S.to_int_costs(p["cost_rs"])
    budget = S.budget_from_share(int(cost.sum()), C.BUDGET_CENTRAL)
    cap = C.CREW_CENTRAL
    ids = p["fms_row"].to_numpy()
    sels = {"ranked list": S.ranked_list(si, cost, ids, budget, cap), "greedy per rupee": S.greedy_ratio(si, cost, ids, budget, cap)}
    hint = sels["ranked list"] if si[sels["ranked list"]].sum() >= si[sels["greedy per rupee"]].sum() else sels["greedy per rupee"]
    sel, info = S.cpsat_solve(si, cost, budget, cap, hint=hint, time_s=solve_seconds)
    sels["OR-Tools CP-SAT"] = sel
    rows = []
    for name, sl in sels.items():
        o = S.outcome(sl, si, cost, p["repair_mm"].to_numpy(), p["ward_no"].to_numpy(), p["zone"].to_numpy(), variant_inputs(p, v, C.CONF_SEEDS[0], conf_median)[0])
        rows.append(dict(variant=v["name"], scheduler=name, total_score=o["total_score"] / C.SCORE_SCALE, repaired=o["repaired"], spent=o["spent"],
                         deep_repaired=o["deep_repaired"], wards_with_repair=o["wards_with_repair"], budget=budget,
                         within_limits=bool(cost[sl].sum() <= budget and sl.sum() <= cap)))
    r, g, o = rows
    gain = (o["total_score"] - r["total_score"]) / r["total_score"] if r["total_score"] > 0 else float("nan")
    verdict = S.exit_verdict(o["total_score"], r["total_score"], o["deep_repaired"], r["deep_repaired"], C.OR_MIN_GAIN)
    return rows, dict(variant=v["name"], gain_over_ranked=float(gain), verdict=verdict, solver_status=info["status"], solver_gap=float(info["gap"]))


def main():
    t0 = time.time()
    for f in (IN_POTHOLES, LOCK):
        if not check(f.exists(), f"found {f.name}"):
            print("RESULT: run scripts 31b, 32 and 33 first")
            return
    RES_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(IN_POTHOLES)
    kept = raw[~raw["cost_outlier"].astype(bool)].reset_index(drop=True)
    lock = json.loads(LOCK.read_text())
    diff = lock_matches(lock, sha256(IN_POTHOLES))
    check(not diff, f"inputs and constants equal the lock written by script 32 ({'no differences' if not diff else ', '.join(diff)})")
    seeds = list(C.CONF_SEEDS)
    pool = raw[[f"conf_s{s:02d}" for s in seeds]].to_numpy(float).ravel()
    conf_median = float(np.median(pool))
    print(f"         info: median confidence over all draws {conf_median:.3f}")

    s0, t0v, _ = variant_inputs(kept, VARIANTS[0], seeds[0], conf_median)
    check(bool(np.allclose(s0, kept["S"]) and np.allclose(t0v, kept["T"])), "central S and T rebuilt from the config values equal the input file")
    check(all(np.all(np.isfinite(variant_inputs(kept, v, seeds[0], conf_median)[0])) and np.all(np.isfinite(variant_inputs(kept, v, seeds[0], conf_median)[1])) for v in VARIANTS),
          "every variant gives a value of S and T for every pothole")
    check(bool(np.allclose(variant_weights(VARIANTS[7])["crisp"], np.array([0.571, 0.286, 0]) / 0.857, atol=1e-9)), "drop-C weights are 0.667 / 0.333 / 0")

    central_cache = {sd: variant_scores(kept, VARIANTS[0], sd, conf_median) for sd in seeds}
    rank_rows, extras, sched_rows, sched_sum = [], [], [], []
    for v in VARIANTS:
        p = raw if v.get("keep_outliers") else kept
        rr, ex = ranking_rows(p, v, central_cache, conf_median, seeds)
        rank_rows += rr
        extras.append(ex)
        if v.get("schedule") or v["name"] == "central":
            sr, ss = schedule_rows(p, v, conf_median)
            sched_rows += sr
            sched_sum.append(ss)
            check(all(r["within_limits"] for r in sr), f"{v['name']}: every schedule keeps within both limits")
            check(sr[2]["total_score"] >= max(sr[0]["total_score"], sr[1]["total_score"]) - 1e-9, f"{v['name']}: OR-Tools total is at least the other two ({ss['solver_status']}, gap {ss['solver_gap']:.4f})")
    rank = pd.DataFrame(rank_rows)
    extra = pd.DataFrame(extras)
    sched = pd.DataFrame(sched_rows)
    ssum = pd.DataFrame(sched_sum)
    rank.round(4).to_csv(RES_DIR / "ranking_34.csv", index=False)
    extra.round(4).to_csv(RES_DIR / "list_shift_34.csv", index=False)
    sched.round(4).to_csv(RES_DIR / "schedule_34.csv", index=False)
    ssum.round(4).to_csv(RES_DIR / "schedule_summary_34.csv", index=False)

    c = rank[rank["variant"] == "central"].set_index("method")["overlap_with_crisp"]
    check(bool(np.isfinite(c).all()), "central run gives all four overlaps")
    cen_sched = ssum[ssum["variant"] == "central"].iloc[0]
    check(abs(cen_sched["gain_over_ranked"] - 0.233) < 0.002, f"central schedule gain over ranked list {cen_sched['gain_over_ranked'] * 100:+.1f}% equals script 33 (+23.3%)")
    check(abs(c["buckley"] - 0.9666) < 0.001 and abs(c["topsis"] - 0.9437) < 0.001 and abs(c["chang"] - 0.9128) < 0.001, "central overlaps equal script 32 (Chang 0.913, Buckley 0.967, TOPSIS 0.944)")

    summary = dict(script="34", variants=[v["name"] for v in VARIANTS], median_conf=conf_median,
                   ranking=rank.round(4).to_dict(orient="records"), list_shift=extra.round(4).to_dict(orient="records"),
                   schedule=ssum.round(4).to_dict(orient="records"), problems=problems,
                   labels="Sensitivity runs Simulated (real potholes, classes and costs; alternative assumed values); never used to change the central setting")
    (RES_DIR / "summary_34.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\nSUMMARY (34)  sensitivity [Simulated; reported only, the central setting is not changed]")
    print(f"{'variant':<28}{'Chang':>7}{'Buckley':>9}{'TOPSIS':>8}{'Harm':>7}{'crisp list vs central':>23}{'OR gain':>9}  verdict")
    for v in VARIANTS:
        n = v["name"]
        r = rank[rank["variant"] == n].set_index("method")["overlap_with_crisp"]
        e = extra[extra["variant"] == n].iloc[0]
        sm = ssum[ssum["variant"] == n]
        g = f"{sm.iloc[0]['gain_over_ranked'] * 100:+.1f}%" if len(sm) else "n/a"
        vd = sm.iloc[0]["verdict"] if len(sm) else "n/a"
        sh = f"{e['crisp_overlap_with_central']:.3f}" if np.isfinite(e["crisp_overlap_with_central"]) else "n/a"
        print(f"{n:<28}{r['chang']:>7.3f}{r['buckley']:>9.3f}{r['topsis']:>8.3f}{r['harm']:>7.3f}{sh:>23}{g:>9}  {vd}")
    flips = ssum[ssum["verdict"] != cen_sched["verdict"]]["variant"].tolist()
    print("schedule verdict differs from central in: " + (", ".join(flips) if flips else "no variant"))
    print(f"minutes {(time.time() - t0) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

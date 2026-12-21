import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import sim_complaints as SC

WARDS = C.FAIR_DIR / "wards_35.csv"
HAZARD = C.FAIR_DIR / "hazard_37.csv"
RES_DIR = C.RESULTS / "phase7_37_complaints"
N_WARDS = 198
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


def tuning_truth(inp, idx, mode, seeds):
    parts = []
    for s in seeds:
        tr = SC.truth_for(s, mode, inp)
        parts.append(dict(seed=s, appear=tr["appear_day"].to_numpy(), repair=tr["repair_day"].to_numpy(), ward=idx[tr["piece_idx"].to_numpy()]))
    return parts


def main():
    t_all = time.time()
    if not WARDS.exists():
        sys.exit(f"Missing {WARDS}: run script 35 first")
    seeds = tuple(C.SIM_SEEDS_TUNE)
    tab = pd.read_csv(WARDS)
    inp = SC.load_inputs()
    order, idx = SC.ward_index(tab["ward_no"], inp["pieces"])
    tab = tab.set_index("ward_no").loc[order.to_numpy()].rename_axis("ward_no").reset_index()
    nw = len(order)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    C.FAIR_DIR.mkdir(parents=True, exist_ok=True)

    lock = dict(script="37", tuning_seeds=list(seeds), test_seeds_not_used=list(C.SIM_SEEDS_TEST), placements=list(C.FAIR_PLACEMENTS),
                complaint_years=list(C.FAIR_COMPLAINT_YEARS), dup_share=C.COMPLAINT_DUP_SHARE, dup_sweep=list(C.COMPLAINT_DUP_SWEEP),
                calib_tol=C.COMPLAINT_CALIB_TOL, calib_share=C.COMPLAINT_CALIB_SHARE, calib_spearman=C.COMPLAINT_CALIB_SPEARMAN,
                noise_z=C.COMPLAINT_NOISE_Z, sim_days=C.SIM_DAYS, repair_median=C.SIM_REPAIR_MEDIAN_DAYS, arrival_scale=C.SIM_ARRIVAL_SCALE,
                monsoon_mult=C.SIM_MONSOON_MULT, equipped_share_not_used=C.SIM_EQUIPPED_SHARE, sha256=dict(wards_35=sha256(WARDS)))
    (RES_DIR / "lock_37.json").write_text(json.dumps(lock, indent=2))

    print("\nCHECKS")
    check(nw == N_WARDS and tab["ward_no"].is_unique, f"{nw} different wards")
    cit = [f"citizen_{y}" for y in C.FAIR_COMPLAINT_YEARS]
    target = SC.target_per_year(tab)
    check(bool(np.isfinite(target).all() and (target >= 0).all()), "no blank or negative target")
    check(abs(target.sum() - tab[cit].to_numpy().sum() / len(cit)) < 1e-6, f"targets add up to the citizen complaints per year ({target.sum():,.1f})")
    check(set(seeds) == set(C.SIM_SEEDS_TUNE) and set(seeds).isdisjoint(C.SIM_SEEDS_TEST), f"only tuning seeds {seeds[0]} to {seeds[-1]} are used; no test seed")
    check(sha256(WARDS) == json.loads((RES_DIR / "lock_37.json").read_text())["sha256"]["wards_35"], "lock file written before any hazard and matches the input")

    out = pd.DataFrame(dict(ward_no=order.to_numpy(), target_per_year=target))
    summary = dict(script="37", placements={})
    sim_rows = {}
    all_sizes = {}
    for mode in C.FAIR_PLACEMENTS:
        parts = tuning_truth(inp, idx, mode, seeds)
        sizes = [len(p["appear"]) for p in parts]
        wi = np.concatenate([p["ward"] for p in parts])
        m = np.concatenate([SC.days_standing(p["appear"], p["repair"], C.SIM_DAYS) for p in parts])
        potholes = np.bincount(wi, minlength=nw) / len(seeds)
        res = {}
        for label, dup in [("", C.COMPLAINT_DUP_SHARE)] + [(f"_dup{int(round(d * 100))}", d) for d in C.COMPLAINT_DUP_SWEEP]:
            tg = SC.target_per_year(tab, dup_share=dup)
            h, exp, cap, matched = SC.solve_hazard(wi, m, tg, nw, len(seeds))
            res[label] = dict(h=h, exp=exp, cap=cap, matched=matched, target=tg)
        base = res[""]
        reach = base["cap"] > 0
        out[f"potholes_{mode}"] = potholes
        out[f"h_{mode}"] = base["h"]
        out[f"expected_{mode}"] = base["exp"]
        out[f"matched_{mode}"] = base["matched"]
        for label in res:
            if label:
                out[f"h_{mode}{label}"] = res[label]["h"]

        cday = [SC.complaint_days(p["seed"], p["appear"], p["repair"], p["ward"], base["h"]) for p in parts]
        per_seed = np.stack([SC.counts_by_ward(c, p["ward"], nw) for c, p in zip(cday, parts)])
        sim_mean = per_seed.mean(axis=0)
        out[f"sim_mean_{mode}"] = sim_mean
        se = np.sqrt(np.maximum(base["exp"], 1e-12) / len(seeds))
        band = np.maximum(C.COMPLAINT_CALIB_TOL * base["exp"], C.COMPLAINT_NOISE_Z * se)
        inside = np.abs(sim_mean - base["exp"]) <= band
        share_match = float(base["matched"][reach].mean())
        share_inside = float(inside[reach].mean())
        rho = float(spearmanr(sim_mean[reach], target[reach])[0])
        known_all = np.concatenate([(c >= 0) for c in cday])
        known, npot = SC.known_share_by_ward(np.concatenate(cday), wi, nw)

        all_sizes[mode] = sizes
        check(bool(((base["h"] >= 0) & (base["h"] <= 1)).all()) and bool((base["h"][target == 0] == 0).all()), f"{mode}: hazards lie in [0, 1] and are 0 where no complaint was filed")
        check(share_match >= C.COMPLAINT_CALIB_SHARE, f"{mode}: expected complaints within {C.COMPLAINT_CALIB_TOL:.0%} of the target in {share_match:.1%} of the {int(reach.sum())} wards that hold potholes (needs {C.COMPLAINT_CALIB_SHARE:.0%})")
        check(share_inside >= C.COMPLAINT_CALIB_SHARE, f"{mode}: simulated 5-seed mean inside {C.COMPLAINT_CALIB_TOL:.0%} or {C.COMPLAINT_NOISE_Z:g} standard errors of its expectation in {share_inside:.1%} of wards")
        check(rho >= C.COMPLAINT_CALIB_SPEARMAN, f"{mode}: Spearman of simulated complaints and Sahaaya across wards {rho:.3f} (needs {C.COMPLAINT_CALIB_SPEARMAN})")
        ok_days = all(bool(((c < 0) | ((c >= p["appear"]) & (c < np.minimum(p["repair"], C.SIM_DAYS)))).all()) for c, p in zip(cday, parts))
        check(ok_days, f"{mode}: every complaint falls on a day the pothole stands, one at most per pothole")
        check(bool((sim_mean[base["h"] == 0] == 0).all()), f"{mode}: no complaint in a ward with hazard 0")
        again = SC.complaint_days(parts[0]["seed"], parts[0]["appear"], parts[0]["repair"], parts[0]["ward"], base["h"])
        other = SC.complaint_days(parts[0]["seed"] + 1000, parts[0]["appear"], parts[0]["repair"], parts[0]["ward"], base["h"])
        check(bool((again == cday[0]).all()) and not bool((other == cday[0]).all()), f"{mode}: same seed gives the same complaints, another seed does not")
        h50 = res[f"_dup{int(round(C.COMPLAINT_DUP_SWEEP[0] * 100))}"]
        check(bool((h50["h"] <= base["h"] + 1e-12).all()) and abs(h50["exp"].sum() - base["exp"].sum() * C.COMPLAINT_DUP_SWEEP[0]) / max(base["exp"].sum(), 1) < 0.02,
              f"{mode}: with {C.COMPLAINT_DUP_SWEEP[0]:.0%} distinct complaints every hazard is lower and the expected total is {C.COMPLAINT_DUP_SWEEP[0]:.0%} of the base")
        check(bool(np.nanmax(known) <= 1.0 and np.nanmin(known) >= 0.0), f"{mode}: known share between 0 and 1 in every ward")

        sim_rows[mode] = dict(potholes=float(np.mean(sizes)), wards_with_potholes=int((potholes > 0).sum()), reach=int(reach.sum()),
                              unreachable=[int(w) for w in order[(~base["matched"]) & (target > 0)]], target_total=float(target.sum()),
                              expected_total=float(base["exp"].sum()), sim_total=float(sim_mean.sum()), share_match=share_match,
                              share_inside=share_inside, spearman=rho, h_median=float(np.median(base["h"][reach])), h_p10=float(np.percentile(base["h"][reach], 10)),
                              h_p90=float(np.percentile(base["h"][reach], 90)), h_max=float(base["h"].max()),
                              known_city=float(known_all.mean()), known_ward_min=float(np.nanmin(known)), known_ward_median=float(np.nanmedian(known)),
                              known_ward_max=float(np.nanmax(known)), dup_total=float(h50["exp"].sum()))
    summary["placements"] = sim_rows

    check(all(all_sizes[m] == all_sizes[C.FAIR_PLACEMENTS[0]] for m in C.FAIR_PLACEMENTS), "P1 and P2 have the same number of potholes in every seed (draw order fixed)")
    banned = ("phone", "mobile", "email", "name", "contractor")
    check(not [c for c in out.columns if any(b in c.lower() for b in banned)], "no name or phone column in the hazard file")
    out.to_csv(HAZARD, index=False)
    check(len(pd.read_csv(HAZARD)) == N_WARDS, f"{HAZARD.name} saved with {N_WARDS} wards")
    summary["problems"] = problems
    summary["labels"] = "complaint targets Measured (Sahaaya citizen channels 2020 to 2024 mean); hazards and everything simulated are Simulated, cell location and no duplicates Assumed"
    (RES_DIR / "summary_37.json").write_text(json.dumps(summary, indent=2))

    print("\nSUMMARY (37)  Phase 7 simulated complaint channel  [targets Measured; hazards Simulated; one complaint per pothole, no duplicates Assumed]")
    print(f"tuning seeds {seeds[0]} to {seeds[-1]} only; no gap or trait is computed here")
    print(f"target: citizen complaints per year, mean of {C.FAIR_COMPLAINT_YEARS[0]} to {C.FAIR_COMPLAINT_YEARS[-1]}, {target.sum():,.0f} in total, {int((target == 0).sum())} wards with none")
    for mode, r in sim_rows.items():
        print(f"\n{mode}  ({'even per road km' if mode == 'P2' else 'per ward like Fix My Street 2022'})")
        print(f"  potholes per simulated year {r['potholes']:,.0f}; wards holding potholes {r['wards_with_potholes']} of {nw}")
        print(f"  complaints per year: target {r['target_total']:,.0f}, expected {r['expected_total']:,.0f}, simulated 5-seed mean {r['sim_total']:,.0f}")
        print(f"  wards matched within {C.COMPLAINT_CALIB_TOL:.0%}: {r['share_match']:.1%} of {r['reach']}; simulated mean inside its band: {r['share_inside']:.1%}; Spearman with Sahaaya {r['spearman']:.3f}")
        print(f"  daily hazard per pothole: median {r['h_median']:.5f}, 10th to 90th percentile {r['h_p10']:.5f} to {r['h_p90']:.5f}, largest {r['h_max']:.3f}")
        print(f"  share of potholes ever complained about before repair: city {r['known_city']:.3f}; per ward min {r['known_ward_min']:.3f}, median {r['known_ward_median']:.3f}, max {r['known_ward_max']:.3f}")
        print(f"  wards the channel cannot match (target above what the potholes there allow): {len(r['unreachable'])}" + (f"  {r['unreachable']}" if r["unreachable"] else ""))
    print(f"\nminutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

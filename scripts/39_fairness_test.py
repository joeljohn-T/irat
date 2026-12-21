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
from irat import fairness_run as FR
from irat import fairness_stats as S

WARDS = C.FAIR_DIR / "wards_35.csv"
HAZARD = C.FAIR_DIR / "hazard_37.csv"
TUNE21 = C.RESULTS / "phase4_21_map" / "summary_21.json"
TUNE38 = C.RESULTS / "phase7_38_tune" / "city_38.csv"
N_WARDS = 198
RULES = dict(
    known="a pothole is known under C0 if a complaint is filed before its repair; under F modes if its cell is flagged on a day it stands",
    ward_value="per ward, known and potholes are summed over the seeds, known share = known / potholes; wards without potholes are left out of the rank statistics",
    interval="95% percentile interval over ward resamples, same resample for every mode of a placement (paired)",
    t1="rho of SC/ST share (disadvantaged = high) against known share, under C0 and F0, and F0 minus C0; verdicts FIXES, REDUCES, REPEATS, WORSENS, NEW GAP, NO GAP FOUND, INCONCLUSIVE",
    t2="rho of known share under C0 against known share under F0: SAME BLIND SPOTS, DIFFERENT BLIND SPOTS, UNRELATED",
    holm="Holm over the two primary tests, using the p value of the F0 minus C0 difference for T1",
    fix="F1 to F4 against F0: target = pooled known share of the locked bottom fifth of wards by bus-covered share, plus the T1 rho if F0 has a GAP; HELPS needs every target interval above 0 and both guards kept; HARMS if a target interval is below 0 or a guard is broken; otherwise NO HELP",
    guards="city known share not lower than F0 by more than the known guard; false alarm cell-days not higher than F0 by more than the false alarm guard (point estimates over the seeds)",
    firm="FIRM only if P2 and P1 give the same verdict, otherwise PLACEMENT-DEPENDENT",
)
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


def build_lock(trial, seeds, theta, s21, group):
    return dict(
        script="39", trial=trial, seeds=seeds, placements=list(C.FAIR_PLACEMENTS), modes=list(C.FAIR_MODES), map_threshold=theta,
        map_settings=s21["settings"],
        config=dict(bootstrap_n=C.BOOTSTRAP_N, confidence=C.EVAL_CONF, boot_seed=C.FAIR_BOOT_SEED, quantiles=C.FAIR_QUANTILES,
                    primary_trait=C.FAIR_PRIMARY_TRAIT, coverage_measure=C.FAIR_COVERAGE_MEASURE, known_rule=C.FAIR_KNOWN_RULE,
                    fix_known_guard=C.FAIR_FIX_KNOWN_GUARD, fix_fa_guard=C.FAIR_FIX_FA_GUARD, van_cells_per_day=C.RECHECK_CELLS_PER_DAY,
                    complaint_lr=C.COMPLAINT_LR, prior_min=C.FAIR_PRIOR_MIN, prior_max=C.FAIR_PRIOR_MAX, pred_column=C.FAIR_PRED_COLUMN,
                    van_fa_rule=C.FAIR_VAN_FA_RULE, map_prior=C.MAP_PRIOR, detect=C.SIM_DETECT_PER_PASS, fa_per_km=C.SIM_FA_PER_KM,
                    equipped_share=C.SIM_EQUIPPED_SHARE, gps_sd=C.SIM_GPS_SD_M, days=C.SIM_DAYS, repair_median=C.SIM_REPAIR_MEDIAN_DAYS,
                    arrival_scale=C.SIM_ARRIVAL_SCALE, monsoon_mult=C.SIM_MONSOON_MULT),
        bottom_fifth_wards=group, n_bottom_fifth=len(group), rules=RULES,
        sha256=dict(wards_35=sha256(WARDS), hazard_37=sha256(HAZARD), summary_21=sha256(TUNE21)))


def iv(d, digits=2):
    if d is None:
        return "n/a"
    return f"{d['est']:+.{digits}f} [{d['lo']:+.{digits}f}, {d['hi']:+.{digits}f}]"


def pts(x):
    return "n/a" if x is None or np.isnan(x) else f"{x * 100:+.1f}"


def pct(x):
    return "n/a" if x is None or np.isnan(x) else ("+inf" if np.isinf(x) else f"{x * 100:+.0f}%")


def num(x, digits=1):
    return "n/a" if x is None or np.isnan(x) else f"{x:,.{digits}f}"


def main():
    t_all = time.time()
    trial = "--trial" in sys.argv
    seeds = FR.choose_seeds(trial)
    if trial and not set(seeds).isdisjoint(C.SIM_SEEDS_TEST):
        sys.exit("A trial may use tuning seeds only")
    if not trial and (set(seeds) != set(C.SIM_SEEDS_TEST) or not set(seeds).isdisjoint(C.SIM_SEEDS_TUNE)):
        sys.exit("The test run uses test seeds only")
    for p in (WARDS, HAZARD, TUNE21):
        if not Path(p).exists():
            sys.exit(f"Missing {p}: run scripts 35, 37 and the Phase 4 script 21 first")
    work = C.FAIR_DIR / ("trial_39" if trial else "test_39")
    res_dir = C.RESULTS / ("phase7_39_trial" if trial else "phase7_39_test")
    work.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    s21 = json.loads(TUNE21.read_text())
    theta = float(s21["chosen"]["map"])
    tab = pd.read_csv(WARDS).sort_values("ward_no").reset_index(drop=True)
    group = FR.bottom_wards(tab["ward_no"], tab[C.FAIR_COVERAGE_MEASURE], C.FAIR_QUANTILES)
    lock = build_lock(trial, seeds, theta, s21, group)
    lock_path = res_dir / "lock_39.json"
    if lock_path.exists() and not trial:
        diff = FR.lock_diff(json.loads(lock_path.read_text()), lock)
        if diff:
            sys.exit("REFUSED: lock_39.json already exists with other values (" + ", ".join(diff) + "). Nothing was run. "
                     "The test seeds are scored once with the locked settings; restore the locked values or ask before deleting the lock.")
        print("lock_39.json exists and matches: resuming")
    else:
        lock_path.write_text(json.dumps(lock, indent=2))
        print("lock_39.json written before any seed is run")

    print("\nRUNS" + (" (TRIAL: tuning seed 1, a code check, not a result)" if trial else f" (test seeds {seeds[0]} to {seeds[-1]}, scored once)"))
    ctx = None
    cfg = None
    ward_parts, city_parts = [], []
    for placement in C.FAIR_PLACEMENTS:
        for seed in seeds:
            got = FR.load_seed(work, placement, seed)
            if got is None:
                if ctx is None:
                    ctx, cfg = FR.load_world(WARDS, HAZARD, theta)
                t0 = time.time()
                got = FR.run_seed(placement, seed, ctx)
                FR.save_seed(work, placement, seed, *got)
                print(f"           {placement} seed {seed}: run and saved in {time.time() - t0:.1f} s")
            else:
                print(f"           {placement} seed {seed}: loaded from an earlier run")
            ward_parts.append(got[0])
            city_parts.append(got[1])
    ward_all = pd.concat(ward_parts, ignore_index=True)
    city_all = pd.concat(city_parts, ignore_index=True)

    print("\nCHECKS")
    check(set(seeds).isdisjoint(C.SIM_SEEDS_TUNE if not trial else C.SIM_SEEDS_TEST), f"seeds {seeds[0]} to {seeds[-1]} ({len(seeds)}) are {'tuning' if trial else 'test'} seeds only")
    check(not s21["problems"] and not s21["quick"], "script 21 finished without problems and was not a quick run")
    if cfg is not None:
        check({k: v for k, v in cfg.items()} == {k: v for k, v in s21["settings"].items()}, "Phase 4 settings equal the ones script 21 tuned on")
    check(len(tab) == N_WARDS and tab["ward_no"].is_unique, f"{len(tab)} wards in the ward table")
    check(len(group) == S.group_size(N_WARDS, C.FAIR_QUANTILES), f"bottom fifth by bus-covered share: {len(group)} wards, locked")
    maxcov = float(tab.loc[tab["ward_no"].isin(group), C.FAIR_COVERAGE_MEASURE].max())
    mincov = float(tab.loc[~tab["ward_no"].isin(group), C.FAIR_COVERAGE_MEASURE].min())
    check(maxcov <= mincov, f"every locked ward has bus coverage at most {maxcov:.3f}; every other ward at least {mincov:.3f}")
    check(C.FAIR_FIX_KNOWN_GUARD == 0.01 and C.FAIR_FIX_FA_GUARD == 0.10, f"guards are the ones fixed in D7: {C.FAIR_FIX_KNOWN_GUARD} city known share, {C.FAIR_FIX_FA_GUARD} false alarm cell-days")
    runs = ward_all.groupby(["placement", "seed", "mode"]).size()
    check(len(runs) == len(C.FAIR_PLACEMENTS) * len(seeds) * len(C.FAIR_MODES) and bool(runs.eq(N_WARDS).all()), f"{len(runs)} runs, each with {N_WARDS} ward rows")
    pot = ward_all.pivot_table(index=["placement", "seed", "ward_no"], columns="mode", values="potholes", aggfunc="sum")
    check(bool((pot.nunique(axis=1) == 1).all()), "potholes per ward are the same under every mode in every run")
    check(bool((ward_all["known"] <= ward_all["potholes"]).all() and (ward_all["known_on_route"] <= ward_all["potholes_on_route"]).all()), "known never exceeds potholes in any ward")
    bysum = ward_all.groupby(["placement", "seed", "mode"])[["potholes", "known"]].sum().reset_index().merge(city_all, on=["placement", "seed", "mode"], suffixes=("_w", "_c"))
    check(bool((bysum["potholes_w"] == bysum["potholes_c"]).all() and (bysum["known_w"] == bysum["known_c"]).all()), "ward rows add up to the city rows in every run")
    check(bool(np.isfinite(city_all["known"]).all() and city_all["fa_cell_days"].ge(0).all()), "known counts and false alarm cell-days are finite")
    f0fa = city_all[city_all["mode"] == "F0"].groupby("placement")["fa_cell_days"].mean()
    check(bool((f0fa > 0).all()), "F0 has false alarm cell-days in both placements (no division by zero in the guard)")
    check("name" not in " ".join(ward_all.columns).lower() and "phone" not in " ".join(ward_all.columns).lower(), "no name or phone column in the output")
    if trial and TUNE38.exists():
        ref = pd.read_csv(TUNE38)
        ref = ref[ref["seed"].isin(seeds) & ref["placement"].isin(city_all["placement"].unique())]
        mine = city_all.merge(ref, on=["placement", "seed", "mode"], suffixes=("", "_38"))
        cols = ["potholes", "known", "fa_cell_days", "flagged_cell_days"]
        bad = sorted({(r.placement, r.mode) for r in mine.itertuples() if any(getattr(r, c) != getattr(r, c + "_38") for c in cols)})
        check(len(mine) == len(city_all) and not bad, "trial rows equal script 38's rows for the same seed, placement and mode" + (f" (differ: {bad})" if bad else ""))

    results = {}
    for placement in C.FAIR_PLACEMENTS:
        sub_w = ward_all[ward_all["placement"] == placement]
        sub_c = city_all[city_all["placement"] == placement]
        results[placement] = FR.analyse_placement(sub_w, sub_c, tab["ward_no"].to_numpy(), tab[C.FAIR_PRIMARY_TRAIT].to_numpy(), group)
    for placement, r in results.items():
        check(r["n_wards"] + r["n_no_potholes"] <= N_WARDS and r["n_group"] > 0, f"{placement}: {r['n_wards']} wards with potholes in the rank statistics, {r['n_no_potholes']} without potholes left out, {r['n_group']} of the {r['n_group_total']} locked wards hold potholes")
        for key in ("c0", "f0", "diff"):
            d = r["t1"][key]
            check(d["lo"] <= d["hi"] and d["blank"] <= C.BOOTSTRAP_N // 100, f"{placement} T1 {key}: interval ordered, blank resamples {d['blank']}")
        check(r["t2"]["lo"] <= r["t2"]["hi"] and r["t2"]["blank"] <= C.BOOTSTRAP_N // 100, f"{placement} T2: interval ordered, blank resamples {r['t2']['blank']}")

    hz = pd.read_csv(HAZARD)
    ward_counts = {p: dict(no_potholes=results[p]["n_no_potholes"], at_hazard_one=int((hz[f"h_{p}"] >= 1.0).sum())) for p in C.FAIR_PLACEMENTS}

    test_rows, fix_rows, mode_rows, verdicts = [], [], [], {}
    for placement, r in results.items():
        t1, t2 = r["t1"], r["t2"]
        for key, name in (("c0", "T1 rho C0"), ("f0", "T1 rho F0"), ("diff", "T1 F0 minus C0")):
            d = t1[key]
            test_rows.append(dict(placement=placement, test=name, est=d["est"], lo=d["lo"], hi=d["hi"], p=d["p"], holm_p=t1["holm_p"] if key == "diff" else np.nan,
                                  verdict=t1["verdict"] if key == "diff" else FR.label(d["lo"], d["hi"])))
        test_rows.append(dict(placement=placement, test="T2 rho C0 vs F0", est=t2["est"], lo=t2["lo"], hi=t2["hi"], p=t2["p"], holm_p=t2["holm_p"], verdict=t2["verdict"]))
        verdicts.setdefault("T1 demographic", {})[placement] = t1["verdict"]
        verdicts.setdefault("T2 blind spots", {})[placement] = t2["verdict"]
        for mode, f in r["fixes"].items():
            verdicts.setdefault(f"{mode} against F0", {})[placement] = f["verdict"]
            rho_t = f["rho"]
            fix_rows.append(dict(placement=placement, mode=mode, verdict=f["verdict"], why="; ".join(f["why"]), group_diff=f["coverage"]["est"], group_lo=f["coverage"]["lo"],
                                 group_hi=f["coverage"]["hi"], rho_diff=np.nan if rho_t is None else rho_t["est"], rho_lo=np.nan if rho_t is None else rho_t["lo"],
                                 rho_hi=np.nan if rho_t is None else rho_t["hi"], city_known_diff=f["known_diff"], fa_change=f["fa_change"], precision=f["precision"],
                                 fa_per_extra_known=f["fa_per_extra"]))
        for m in r["modes"]:
            mode_rows.append(dict(placement=placement, **m))
    overall = {k: FR.firm(v) for k, v in verdicts.items()}

    pd.DataFrame(test_rows).to_csv(res_dir / "tests_39.csv", index=False)
    pd.DataFrame(fix_rows).to_csv(res_dir / "fixes_39.csv", index=False)
    pd.DataFrame(mode_rows).to_csv(res_dir / "modes_39.csv", index=False)
    city_all.to_csv(res_dir / "city_39.csv", index=False)
    pd.concat([r["wards"].assign(placement=p) for p, r in results.items()], ignore_index=True).to_csv(res_dir / "wards_39.csv", index=False)
    summary = dict(script="39", trial=trial, seeds=seeds, placements=list(C.FAIR_PLACEMENTS), verdicts=verdicts, overall=overall, ward_counts=ward_counts, problems=problems,
                   labels="Simulated; van size, complaint odds ratio, prior bounds, one complaint = one pothole, complaint at the pothole's cell Assumed; population 2011; no true pothole count per ward (P2 and P1 stand in)")
    (res_dir / "summary_39.json").write_text(json.dumps(summary, indent=2))

    tag = "TRIAL on tuning seed 1: a code check, not a result" if trial else f"test seeds {seeds[0]} to {seeds[-1]}, scored once"
    print(f"\nSUMMARY (39)  Phase 7 fairness test run, {tag}  [Simulated; van K, complaint odds ratio, prior bounds Assumed]")
    print("rules fixed in lock_39.json before any seed ran:")
    for k, v in RULES.items():
        print(f"  {k}: {v}")
    print(f"locked bottom fifth: {len(group)} wards with the least bus-covered share (list in lock_39.json); map threshold {theta}; van {C.RECHECK_CELLS_PER_DAY} cells a day; complaint odds ratio {C.COMPLAINT_LR:g}")
    for placement in C.FAIR_PLACEMENTS:
        r = results[placement]
        print(f"\n{placement}   {len(seeds)} seeds; {r['n_wards']} wards with potholes in the rank statistics ({ward_counts[placement]['no_potholes']} without potholes left out); "
              f"locked wards with potholes {r['n_group']} of {r['n_group_total']}; wards that cannot reach their complaint target (hazard 1): {ward_counts[placement]['at_hazard_one']}")
        print(f"{'mode':<6}{'city known':>11}{'bottom fifth known (95%)':>30}{'rho SC/ST (95%)':>26}{'label':>14}{'false alarm cell-days':>23}{'vs F0':>8}{'precision':>11}{'FA per extra known':>20}")
        f0 = [m for m in r["modes"] if m["mode"] == "F0"][0]
        for m in r["modes"]:
            grp = f"{m['group_known']:.3f} [{m['group_lo']:.3f}, {m['group_hi']:.3f}]"
            rho = f"{m['rho']:+.2f} [{m['rho_lo']:+.2f}, {m['rho_hi']:+.2f}]"
            if m["mode"] == "C0":
                print(f"{m['mode']:<6}{m['city_known']:>11.3f}{grp:>30}{rho:>26}{m['rho_label']:>14}{'-':>23}{'-':>8}{'-':>11}{'-':>20}")
            else:
                fx = r["fixes"].get(m["mode"])
                fae = num(fx["fa_per_extra"], 2) if fx else "-"
                chg = pct(FR.relative_change(m["fa"], f0["fa"])) if m["mode"] != "F0" else "-"
                print(f"{m['mode']:<6}{m['city_known']:>11.3f}{grp:>30}{rho:>26}{m['rho_label']:>14}{m['fa']:>23,.0f}{chg:>8}{m['precision']:>11.3f}{fae:>20}")
        t1, t2 = r["t1"], r["t2"]
        print(f"T1 demographic (rho oriented: negative = wards with more SC/ST people are worse off): C0 {iv(t1['c0'])} {FR.label(t1['c0']['lo'], t1['c0']['hi'])}; "
              f"F0 {iv(t1['f0'])} {FR.label(t1['f0']['lo'], t1['f0']['hi'])}; F0 minus C0 {iv(t1['diff'])}, Holm p {t1['holm_p']:.3f}  ->  {t1['verdict']}")
        print(f"T2 blind spots: rho(known C0, known F0) {iv(t2)}, Holm p {t2['holm_p']:.3f}  ->  {t2['verdict']}")
        print(f"F0 has a demographic GAP: {'yes, so the T1 rho is a second target for every fix' if r['f0_gap'] else 'no, so the target is the bottom fifth only'}")
        for mode, f in r["fixes"].items():
            rho_part = f"; rho {iv(f['rho'])}" if f["rho"] is not None else ""
            why = f" ({', '.join(f['why'])})" if f["why"] else ""
            print(f"{mode} against F0: {f['verdict']}{why}   bottom fifth known {pts(f['coverage']['est'])} points [{pts(f['coverage']['lo'])}, {pts(f['coverage']['hi'])}]{rho_part};"
                  f" city known {pts(f['known_diff'])} points; false alarm cell-days {pct(f['fa_change'])}; precision {f['precision']:.3f}; false alarms per extra known pothole {num(f['fa_per_extra'], 2)}")
    print("\nVERDICTS (FIRM only if P2 and P1 agree)")
    print(f"{'test':<22}{'P2':<26}{'P1':<26}overall")
    for k, v in verdicts.items():
        print(f"{k:<22}{v.get('P2', '-'):<26}{v.get('P1', '-'):<26}{overall[k]}")
    print("\nreading aid for the false alarm guard (D10): precision is the share of flagged cell-days that hold a pothole; 'FA per extra known' is the false alarm cell-days a mode adds for each extra pothole it makes known over F0. The guard itself is not changed.")
    print(f"\nminutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

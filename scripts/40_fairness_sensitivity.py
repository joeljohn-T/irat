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
from irat import fairness_sens as FS
from irat import fairness_stats as S

WARDS = C.FAIR_DIR / "wards_35.csv"
HAZARD = C.FAIR_DIR / "hazard_37.csv"
TUNE21 = C.RESULTS / "phase4_21_map" / "summary_21.json"
N_WARDS = 198
TESTS = ("T1", "T2", "F1", "F2", "F3", "F4")
SUMMARY39_KEYS = {"T1": "T1 demographic", "T2": "T2 blind spots", "F1": "F1 against F0", "F2": "F2 against F0", "F3": "F3 against F0", "F4": "F4 against F0"}
ALT_LABELS = {"partial_density": "partial Spearman controlling density", "weighted_population": "population-weighted Spearman"}
RULES = dict(
    sensitivity="every row changes one thing and leaves the rest at the central setting of script 39; the central setting, the map threshold and the guards are not changed",
    seeds="the same test seeds as script 39, both placements, all six modes in every run; the map uses the same detection rate and false alarm rate as the passes",
    analysis="the same statistics, bootstrap seed, locked bottom fifth and verdict rules as script 39",
    alt="partial Spearman (density) and population-weighted Spearman are computed from the central runs of script 39, no new simulation",
    complaints_2022="complaint hazards recalibrated on the tuning seeds exactly as script 37, to the 2022 citizen complaints only",
    reading="a verdict that changes is reported as changed; no row is a new central result",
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


def combined_hash(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(Path(p).name.encode())
        h.update(sha256(p).encode())
    return h.hexdigest()


def same_frames(a, b):
    cols = [c for c in a.columns if c not in ("placement", "mode")]
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    if not (a["mode"].to_numpy() == b["mode"].to_numpy()).all():
        return False
    return bool((a[cols].fillna(-999.0).to_numpy(float) == b[cols].fillna(-999.0).to_numpy(float)).all())


def verdicts_of(r):
    out = dict(T1=r["t1"]["verdict"], T2=r["t2"]["verdict"])
    for mode, f in r["fixes"].items():
        out[mode] = f["verdict"]
    return out


def iv(d):
    return f"{d['est']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"


def main():
    t_all = time.time()
    trial = "--trial" in sys.argv
    seeds = FR.choose_seeds(trial)
    if trial and not set(seeds).isdisjoint(C.SIM_SEEDS_TEST):
        sys.exit("A trial may use tuning seeds only")
    if not trial and (set(seeds) != set(C.SIM_SEEDS_TEST) or not set(seeds).isdisjoint(C.SIM_SEEDS_TUNE)):
        sys.exit("The sensitivity run uses the same test seeds as script 39")
    central_dir = C.FAIR_DIR / ("trial_39" if trial else "test_39")
    central_res = C.RESULTS / ("phase7_39_trial" if trial else "phase7_39_test")
    work = C.FAIR_DIR / ("trial_40" if trial else "test_40")
    res_dir = C.RESULTS / ("phase7_40_trial" if trial else "phase7_40_sensitivity")
    need = [WARDS, HAZARD, TUNE21, central_res / "lock_39.json", central_res / "summary_39.json"]
    for placement in C.FAIR_PLACEMENTS:
        need += [p for seed in seeds for p in FR.seed_files(central_dir, placement, seed)]
    missing = [str(p) for p in need if not Path(p).exists()]
    if missing:
        sys.exit("Missing files, run script 35, 37, 21 and script 39" + (" --trial" if trial else "") + " first: " + "; ".join(missing[:4]) + (" ..." if len(missing) > 4 else ""))
    work.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    s21 = json.loads(TUNE21.read_text())
    theta = float(s21["chosen"]["map"])
    lock39 = json.loads((central_res / "lock_39.json").read_text())
    group = [int(w) for w in lock39["bottom_fifth_wards"]]
    variants = FS.variant_list()
    lock = dict(script="40", trial=trial, seeds=seeds, placements=list(C.FAIR_PLACEMENTS), map_threshold=theta, bottom_fifth_wards=group,
                variants=[dict(id=v["id"], label=v["label"], const=v["const"], k=v["k"], lr=v["lr"], hazard=v["hazard"], pred=v["pred"]) for v in variants],
                alt_kinds=list(FS.ALT_KINDS), central=dict(equipped_share=C.SIM_EQUIPPED_SHARE, fa_per_km=C.SIM_FA_PER_KM, van_cells_per_day=C.RECHECK_CELLS_PER_DAY,
                                                          complaint_lr=C.COMPLAINT_LR, pred_column=C.FAIR_PRED_COLUMN, detect=C.SIM_DETECT_PER_PASS, dup_share=C.COMPLAINT_DUP_SHARE,
                                                          complaint_years=list(C.FAIR_COMPLAINT_YEARS)),
                config=dict(bootstrap_n=C.BOOTSTRAP_N, confidence=C.EVAL_CONF, boot_seed=C.FAIR_BOOT_SEED, fix_known_guard=C.FAIR_FIX_KNOWN_GUARD, fix_fa_guard=C.FAIR_FIX_FA_GUARD,
                            sens_complaint_years=list(C.FAIR_SENS_COMPLAINT_YEARS), calibration_seeds=list(C.SIM_SEEDS_TUNE)),
                rules=RULES,
                sha256=dict(wards_35=sha256(WARDS), hazard_37=sha256(HAZARD), summary_21=sha256(TUNE21), lock_39=sha256(central_res / "lock_39.json"),
                            summary_39=sha256(central_res / "summary_39.json"), central_seed_files=combined_hash([p for p in need if Path(p).parent == central_dir])))
    lock_path = res_dir / "lock_40.json"
    if lock_path.exists() and not trial:
        diff = FR.lock_diff(json.loads(lock_path.read_text()), lock)
        if diff:
            sys.exit("REFUSED: lock_40.json already exists with other values (" + ", ".join(diff) + "). Nothing was run.")
        print("lock_40.json exists and matches: resuming")
    else:
        lock_path.write_text(json.dumps(lock, indent=2))
        print("lock_40.json written before any variant is run")

    tab = pd.read_csv(WARDS).sort_values("ward_no").reset_index(drop=True)
    ward_ids = tab["ward_no"].to_numpy()
    trait = tab[C.FAIR_PRIMARY_TRAIT].to_numpy()
    cw, cc = [], []
    for placement in C.FAIR_PLACEMENTS:
        for seed in seeds:
            w, c = FR.load_seed(central_dir, placement, seed)
            cw.append(w)
            cc.append(c)
    central_w = pd.concat(cw, ignore_index=True)
    central_c = pd.concat(cc, ignore_index=True)
    central = {p: FR.analyse_placement(central_w[central_w["placement"] == p], central_c[central_c["placement"] == p], ward_ids, trait, group) for p in C.FAIR_PLACEMENTS}
    central_verdicts = {p: verdicts_of(central[p]) for p in C.FAIR_PLACEMENTS}

    print("\nSETUP")
    base = FS.load_base(WARDS, HAZARD, theta)
    cal_check = FS.calibrate(base["inp"], base["idx"], base["tab"], base["order"], C.FAIR_COMPLAINT_YEARS, "P2", C.SIM_SEEDS_TUNE)
    hz_central = pd.read_csv(HAZARD).set_index("ward_no").loc[base["order"].to_numpy()]["h_P2"].to_numpy()
    check(float(np.abs(cal_check["h"] - hz_central).max()) < 1e-9, f"the calibration code reproduces the central hazards of script 37 (largest difference {float(np.abs(cal_check['h'] - hz_central).max()):.1e})")
    cal = FS.add_years_hazard(base, C.SIM_SEEDS_TUNE)
    for placement in C.FAIR_PLACEMENTS:
        check(cal[placement]["share_match"] >= C.COMPLAINT_CALIB_SHARE,
              f"{placement} 2022-only hazards: expected complaints within {C.COMPLAINT_CALIB_TOL:.0%} of the 2022 target in {cal[placement]['share_match']:.1%} of the wards that hold potholes; {cal[placement]['unreachable']} wards cannot reach their target")
    check(set(C.SIM_SEEDS_TUNE).isdisjoint(C.SIM_SEEDS_TEST), "hazards for the 2022 variant are calibrated on tuning seeds only")

    print("\nCHECKS")
    check(set(seeds).isdisjoint(C.SIM_SEEDS_TUNE if not trial else C.SIM_SEEDS_TEST), f"seeds {seeds[0]} to {seeds[-1]} ({len(seeds)}) are {'tuning' if trial else 'test'} seeds only, the same as script 39")
    check(len(tab) == N_WARDS and tab["ward_no"].is_unique, f"{len(tab)} wards in the ward table")
    check(group == FR.bottom_wards(tab["ward_no"], tab[C.FAIR_COVERAGE_MEASURE], C.FAIR_QUANTILES) and len(group) == 40, "locked bottom fifth of script 39 equals the 40 wards of least bus coverage")
    check(lock39["map_threshold"] == theta and lock39["config"]["fix_known_guard"] == C.FAIR_FIX_KNOWN_GUARD and lock39["config"]["fix_fa_guard"] == C.FAIR_FIX_FA_GUARD, "map threshold and guards equal the ones locked in script 39")
    s39 = json.loads((central_res / "summary_39.json").read_text())
    same39 = all(s39["verdicts"][SUMMARY39_KEYS[t]][p] == central_verdicts[p][t] for t in TESTS for p in C.FAIR_PLACEMENTS)
    check(same39 and not s39["problems"], "central verdicts recomputed here equal the verdicts script 39 printed")
    check(len(variants) == len({v["id"] for v in variants}) and not any(v["const"] == {} and v["k"] is None and v["lr"] is None and v["hazard"] == "central" and v["pred"] == C.FAIR_PRED_COLUMN for v in variants),
          f"{len(variants)} variants, each different from the central setting")
    base_ctx_variant = FS.null_variant()
    for placement in C.FAIR_PLACEMENTS:
        got = FS.run_variant_seed(base_ctx_variant, placement, seeds[0], base)
        ref = FR.load_seed(central_dir, placement, seeds[0])
        check(same_frames(got[0], ref[0]) and same_frames(got[1], ref[1]), f"{placement} seed {seeds[0]}: the central setting run through this script gives script 39's saved numbers exactly")

    print("\nRUNS" + (" (TRIAL: tuning seed 1, a code check, not a result)" if trial else f" (test seeds {seeds[0]} to {seeds[-1]})"))
    results = {"central": central}
    labels = {"central": "central (script 39)"}
    changed_numbers = {}
    all_w, all_c = [], []
    for v in variants:
        t0 = time.time()
        vdir = work / v["id"]
        loaded = {}
        todo = []
        for placement in C.FAIR_PLACEMENTS:
            for seed in seeds:
                got = FR.load_seed(vdir, placement, seed)
                if got is None:
                    todo.append((placement, seed))
                else:
                    loaded[(placement, seed)] = got
        ran = len(todo)
        for placement, seed, got in (FS.run_variant_jobs(v, base, todo) if todo else []):
            FR.save_seed(vdir, placement, seed, *got)
            loaded[(placement, seed)] = got
        parts_w = [loaded[(p, s)][0] for p in C.FAIR_PLACEMENTS for s in seeds]
        parts_c = [loaded[(p, s)][1] for p in C.FAIR_PLACEMENTS for s in seeds]
        vw = pd.concat(parts_w, ignore_index=True)
        vc = pd.concat(parts_c, ignore_index=True)
        all_w.append(vw.assign(variant=v["id"]))
        all_c.append(vc.assign(variant=v["id"]))
        results[v["id"]] = {p: FR.analyse_placement(vw[vw["placement"] == p], vc[vc["placement"] == p], ward_ids, trait, group) for p in C.FAIR_PLACEMENTS}
        labels[v["id"]] = v["label"]
        key = ["placement", "seed", "mode"]
        merged = vc.merge(central_c, on=key, suffixes=("", "_c"))
        changed_numbers[v["id"]] = bool(len(merged) == len(vc) and any((merged[c] != merged[c + "_c"]).any() for c in ("known", "fa_cell_days", "flagged_cell_days")))
        print(f"           {v['label']}: {ran} runs made, {len(parts_w) - ran} loaded, {time.time() - t0:.1f} s")
    aw = pd.concat(all_w, ignore_index=True)
    ac = pd.concat(all_c, ignore_index=True)

    check(all(changed_numbers.values()), "every variant changes the simulated numbers" + ("" if all(changed_numbers.values()) else f" (no change: {[k for k, x in changed_numbers.items() if not x]})"))
    check(bool((aw["known"] <= aw["potholes"]).all() and ac["fa_cell_days"].ge(0).all() and np.isfinite(ac["known"]).all()), "known never exceeds potholes and every count is finite in every variant")
    check("name" not in " ".join(aw.columns).lower() and "phone" not in " ".join(aw.columns).lower(), "no name or phone column in the output")
    per_run = aw.groupby(["variant", "placement", "seed", "mode"]).size()
    check(bool(per_run.eq(N_WARDS).all()) and len(per_run) == len(variants) * len(C.FAIR_PLACEMENTS) * len(seeds) * len(C.FAIR_MODES), f"{len(per_run)} runs in all, each with {N_WARDS} ward rows")
    f0fa = ac[ac["mode"] == "F0"].groupby(["variant", "placement"])["fa_cell_days"].min()
    check(bool((f0fa > 0).all()), "F0 has false alarm cell-days in every variant (no division by zero in the guard)")
    for vid, per in results.items():
        for placement, r in per.items():
            ok = all(d["lo"] <= d["hi"] for d in (r["t1"]["c0"], r["t1"]["f0"], r["t1"]["diff"], r["t2"]))
            if not ok:
                check(False, f"{vid} {placement}: an interval has its ends the wrong way round")

    alt = {}
    for kind in FS.ALT_KINDS:
        alt[kind] = {}
    for placement in C.FAIR_PLACEMENTS:
        a = FS.alt_analysis(central_w[central_w["placement"] == placement], ward_ids, trait, tab["density_per_km2"].to_numpy(), tab["population"].to_numpy())
        for kind in FS.ALT_KINDS:
            alt[kind][placement] = a[kind]
    for kind in FS.ALT_KINDS:
        labels[kind] = ALT_LABELS[kind]

    rows = []
    for vid, per in results.items():
        for placement, r in per.items():
            f = r["fixes"]
            rows.append(dict(variant=vid, label=labels[vid], placement=placement, T1=r["t1"]["verdict"], c0_rho=r["t1"]["c0"]["est"], c0_lo=r["t1"]["c0"]["lo"], c0_hi=r["t1"]["c0"]["hi"],
                             f0_rho=r["t1"]["f0"]["est"], f0_lo=r["t1"]["f0"]["lo"], f0_hi=r["t1"]["f0"]["hi"], diff=r["t1"]["diff"]["est"], diff_lo=r["t1"]["diff"]["lo"], diff_hi=r["t1"]["diff"]["hi"],
                             T2=r["t2"]["verdict"], t2_rho=r["t2"]["est"], t2_lo=r["t2"]["lo"], t2_hi=r["t2"]["hi"],
                             **{f"{m}_verdict": f[m]["verdict"] for m in f}, **{f"{m}_why": "; ".join(f[m]["why"]) for m in f},
                             **{f"{m}_group_diff": f[m]["coverage"]["est"] for m in f}, **{f"{m}_fa_change": f[m]["fa_change"] for m in f},
                             city_known_C0=[x for x in r["modes"] if x["mode"] == "C0"][0]["city_known"], city_known_F0=[x for x in r["modes"] if x["mode"] == "F0"][0]["city_known"],
                             fa_F0=[x for x in r["modes"] if x["mode"] == "F0"][0]["fa"]))
    for kind in FS.ALT_KINDS:
        for placement in C.FAIR_PLACEMENTS:
            a = alt[kind][placement]
            rows.append(dict(variant=kind, label=labels[kind], placement=placement, T1=a["t1"]["verdict"], c0_rho=a["t1"]["c0"]["est"], c0_lo=a["t1"]["c0"]["lo"], c0_hi=a["t1"]["c0"]["hi"],
                             f0_rho=a["t1"]["f0"]["est"], f0_lo=a["t1"]["f0"]["lo"], f0_hi=a["t1"]["f0"]["hi"], diff=a["t1"]["diff"]["est"], diff_lo=a["t1"]["diff"]["lo"], diff_hi=a["t1"]["diff"]["hi"],
                             T2=a["t2"]["verdict"], t2_rho=a["t2"]["est"], t2_lo=a["t2"]["lo"], t2_hi=a["t2"]["hi"]))
    out = pd.DataFrame(rows)
    out.to_csv(res_dir / "sensitivity_40.csv", index=False)
    ac.to_csv(res_dir / "city_40.csv", index=False)

    changes = []
    for vid in list(results) + list(FS.ALT_KINDS):
        if vid == "central":
            continue
        for placement in C.FAIR_PLACEMENTS:
            now = verdicts_of(results[vid][placement]) if vid in results else dict(T1=alt[vid][placement]["t1"]["verdict"], T2=alt[vid][placement]["t2"]["verdict"])
            for test, was, is_now in FS.verdict_changes(central_verdicts[placement], now):
                changes.append(dict(variant=vid, placement=placement, test=test, central=was, now=is_now))
    overall_central = {t: FR.firm({p: central_verdicts[p][t] for p in C.FAIR_PLACEMENTS}) for t in TESTS}
    overall = {}
    for vid in list(results) + list(FS.ALT_KINDS):
        if vid in results:
            per = {p: verdicts_of(results[vid][p]) for p in C.FAIR_PLACEMENTS}
            tests = TESTS
        else:
            per = {p: dict(T1=alt[vid][p]["t1"]["verdict"], T2=alt[vid][p]["t2"]["verdict"]) for p in C.FAIR_PLACEMENTS}
            tests = ("T1", "T2")
        overall[vid] = {t: FR.firm({p: per[p][t] for p in C.FAIR_PLACEMENTS}) for t in tests}
    summary = dict(script="40", trial=trial, seeds=seeds, central=central_verdicts, overall_central=overall_central, overall=overall, changes=changes, problems=problems,
                   labels="Simulated sensitivity runs on the test seeds of script 39; each row changes one thing; none replaces the central result")
    (res_dir / "summary_40.json").write_text(json.dumps(summary, indent=2))

    tag = "TRIAL on tuning seed 1: a code check, not a result" if trial else f"test seeds {seeds[0]} to {seeds[-1]}"
    print(f"\nSUMMARY (40)  Phase 7 sensitivity, {tag}  [Simulated; sensitivity only, the central setting and the guards are not changed]")
    for k, v in RULES.items():
        print(f"  {k}: {v}")
    print(f"\nVERDICTS per variant (T1 demographic, T2 blind spots, F1 to F4 against F0)")
    print(f"{'variant':<46}{'pl':<4}{'T1':<14}{'T2':<24}{'F1':<9}{'F2':<9}{'F3':<9}{'F4':<9}")
    for vid in list(results) + list(FS.ALT_KINDS):
        for placement in C.FAIR_PLACEMENTS:
            if vid in results:
                v = verdicts_of(results[vid][placement])
                line = f"{v['T1']:<14}{v['T2']:<24}{v['F1']:<9}{v['F2']:<9}{v['F3']:<9}{v['F4']:<9}"
            else:
                a = alt[vid][placement]
                line = f"{a['t1']['verdict']:<14}{a['t2']['verdict']:<24}{'-':<9}{'-':<9}{'-':<9}{'-':<9}"
            print(f"{labels[vid] if placement == C.FAIR_PLACEMENTS[0] else '':<46}{placement:<4}{line}")
    print(f"\nT1 NUMBERS: rho of SC/ST share against known share, oriented so negative = wards with more SC/ST people worse off; 95% intervals")
    print(f"{'variant':<46}{'pl':<4}{'C0 rho':>22}{'F0 rho':>22}{'F0 minus C0':>22}{'T2 rho(C0, F0)':>22}")
    for vid in list(results) + list(FS.ALT_KINDS):
        for placement in C.FAIR_PLACEMENTS:
            if vid in results:
                r = results[vid][placement]
                c0, f0, df, t2 = r["t1"]["c0"], r["t1"]["f0"], r["t1"]["diff"], r["t2"]
            else:
                a = alt[vid][placement]
                c0, f0, df, t2 = a["t1"]["c0"], a["t1"]["f0"], a["t1"]["diff"], a["t2"]
            print(f"{labels[vid] if placement == C.FAIR_PLACEMENTS[0] else '':<46}{placement:<4}{iv(c0):>22}{iv(f0):>22}{iv(df):>22}{iv(t2):>22}")
    print(f"\nFIXES: bottom-fifth known share against F0 (points, 95%), city known share (points), false alarm cell-days against F0")
    print(f"{'variant':<46}{'pl':<4}" + "".join(f"{m:>26}" for m in ("F1", "F2", "F3", "F4")))
    for vid in results:
        for placement in C.FAIR_PLACEMENTS:
            f = results[vid][placement]["fixes"]
            cells = []
            for m in ("F1", "F2", "F3", "F4"):
                x = f[m]
                fa = "inf" if np.isinf(x["fa_change"]) else f"{x['fa_change'] * 100:+.0f}%"
                cells.append(f"{x['coverage']['est'] * 100:+.1f} / {x['known_diff'] * 100:+.1f} / {fa}")
            print(f"{labels[vid] if placement == C.FAIR_PLACEMENTS[0] else '':<46}{placement:<4}" + "".join(f"{c:>26}" for c in cells))
    print("\nVERDICTS THAT CHANGE against the central setting (per placement)")
    if not changes:
        print("  none: every verdict of every variant equals the central verdict")
    for c in changes:
        print(f"  {labels[c['variant']]:<46}{c['placement']}  {c['test']}: {c['central']} -> {c['now']}")
    print("\nOVERALL (FIRM only if P2 and P1 agree) for the tests whose overall verdict differs from the central one")
    shown = False
    for vid, o in overall.items():
        diffs = [(t, overall_central[t], o[t]) for t in o if o[t] != overall_central[t]]
        for t, was, now in diffs:
            shown = True
            print(f"  {labels[vid]:<46}{t}: {was} -> {now}")
    if not shown:
        print("  none")
    print(f"\ncentral overall: " + "; ".join(f"{t} {overall_central[t]}" for t in TESTS))
    print(f"\nminutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

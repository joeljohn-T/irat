import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from irat import config as C
from irat import fairness_stats as S
from irat import sim_complaints as SC
from irat import sim_passes as P
from irat import sim_recheck as RC
from irat import sim_run as R

FIX_MODES = ("F1", "F2", "F3", "F4")
SEED_WARD_COLUMNS = ("placement", "seed", "mode", "ward_no", "potholes", "known", "potholes_on_route", "known_on_route", "delay_median")
SEED_CITY_COLUMNS = ("placement", "seed", "mode", "potholes", "known", "known_new", "potholes_new", "fa_cell_days", "flagged_cell_days", "visits", "delay_median")


def choose_seeds(trial):
    if trial:
        return [int(C.SIM_SEEDS_TUNE[0])]
    return [int(s) for s in C.SIM_SEEDS_TEST]


def orientation(trait):
    flag = C.FAIR_DISADVANTAGED_HIGH[trait]
    if flag is None:
        raise ValueError("the trait has no disadvantaged direction")
    return 1.0 if flag else -1.0


def bottom_wards(ward_no, values, q):
    v = np.asarray(values, float)
    if not np.isfinite(v).all():
        raise ValueError("every ward needs a finite value")
    ids = np.asarray(ward_no)
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("ward numbers must be different")
    k = S.group_size(len(v), q)
    order = np.lexsort((ids, v))
    return sorted(int(w) for w in ids[order[:k]])


def known_share(pot, kn):
    pot = np.asarray(pot, float)
    kn = np.asarray(kn, float)
    out = np.full(len(pot), np.nan)
    np.divide(kn, pot, out=out, where=pot > 0)
    return out


def pooled_share(pot, kn):
    p = float(np.sum(pot))
    return float(np.sum(kn)) / p if p > 0 else float("nan")


def group_share_boots(pot, kn, idx):
    p = np.asarray(pot, float)[idx].sum(axis=1)
    k = np.asarray(kn, float)[idx].sum(axis=1)
    out = np.full(len(p), np.nan)
    np.divide(k, p, out=out, where=p > 0)
    return out


def rho_boots(x, y, idx):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    return float(S.spearman_rows(x[None], y[None])[0]), S.spearman_rows(x[idx], y[idx])


def summarise(est, boots, conf):
    lo, hi, p, blank = S.interval(boots, conf)
    return dict(est=float(est), lo=lo, hi=hi, p=p, blank=blank)


def paired(est_a, boots_a, est_b, boots_b, conf):
    return summarise(est_b - est_a, np.asarray(boots_b, float) - np.asarray(boots_a, float), conf)


def demographic_verdict(c0, f0, diff):
    if any(np.isnan(v) for pair in (c0, f0, diff) for v in pair):
        return "UNDEFINED"
    c0_gap = c0[1] < 0
    f0_gap = f0[1] < 0
    toward = diff[0] > 0
    against = diff[1] < 0
    if c0_gap and f0_gap:
        return "REDUCES" if toward else ("WORSENS" if against else "REPEATS")
    if c0_gap:
        return "FIXES" if toward else "INCONCLUSIVE"
    if f0_gap:
        return "NEW GAP"
    return "NO GAP FOUND"


def overlap_verdict(lo, hi):
    if np.isnan(lo) or np.isnan(hi):
        return "UNDEFINED"
    if lo > 0:
        return "SAME BLIND SPOTS"
    if hi < 0:
        return "DIFFERENT BLIND SPOTS"
    return "UNRELATED"


def relative_change(x, base):
    if base > 0:
        return float(x) / float(base) - 1.0
    return 0.0 if x == 0 else float("inf")


def fix_verdict(targets, known_diff, fa_change, known_guard, fa_guard):
    if not targets:
        raise ValueError("a fix needs at least one target")
    values = [v for t in targets for v in t] + [known_diff, fa_change]
    if any(np.isnan(v) for v in values):
        return "UNDEFINED", []
    why = []
    if known_diff < -known_guard - 1e-12:
        why.append("city known share")
    if fa_change > fa_guard + 1e-12:
        why.append("false alarm cell-days")
    if any(t[1] < 0 for t in targets):
        why.append("target worse")
    if why:
        return "HARMS", why
    if all(t[0] > 0 for t in targets):
        return "HELPS", []
    return "NO HELP", []


def firm(per_placement):
    vals = list(per_placement.values())
    if any(v == "UNDEFINED" for v in vals):
        return "UNDEFINED"
    return ("FIRM " + vals[0]) if len(set(vals)) == 1 else "PLACEMENT-DEPENDENT"


def precision(fa, flagged):
    return float("nan") if flagged <= 0 else 1.0 - fa / flagged


def fa_per_extra_known(fa_x, fa_0, known_x, known_0):
    extra = known_x - known_0
    return float("nan") if extra <= 0 else (fa_x - fa_0) / extra


def mode_costs(city):
    g = city.groupby("mode").agg(potholes=("potholes", "mean"), known=("known", "mean"), fa=("fa_cell_days", "mean"),
                                 flagged=("flagged_cell_days", "mean"), visits=("visits", "mean"))
    return g


def totals(ward_df, ward_ids):
    g = ward_df.groupby(["mode", "ward_no"])[["potholes", "known"]].sum()
    out = {}
    for mode in C.FAIR_MODES:
        s = g.loc[mode].reindex(list(ward_ids)).fillna(0.0)
        out[mode] = (s["potholes"].to_numpy(float), s["known"].to_numpy(float))
    return out


def label(lo, hi):
    return S.verdict(lo, hi, True)


def analyse_placement(ward_df, city_df, ward_ids, trait, group, known_guard=None, fa_guard=None, n_boot=None, boot_seed=None, conf=None):
    known_guard = C.FAIR_FIX_KNOWN_GUARD if known_guard is None else known_guard
    fa_guard = C.FAIR_FIX_FA_GUARD if fa_guard is None else fa_guard
    n_boot = C.BOOTSTRAP_N if n_boot is None else n_boot
    boot_seed = C.FAIR_BOOT_SEED if boot_seed is None else boot_seed
    conf = C.EVAL_CONF if conf is None else conf
    ward_ids = np.asarray(ward_ids)
    tot = totals(ward_df, ward_ids)
    pot = tot["C0"][0]
    for mode in C.FAIR_MODES:
        if not np.array_equal(tot[mode][0], pot):
            raise ValueError("potholes per ward differ between modes")
    x_all = orientation(C.FAIR_PRIMARY_TRAIT) * np.asarray(trait, float)
    use = (pot > 0) & np.isfinite(x_all)
    m = int(use.sum())
    if m < 10:
        raise ValueError("too few wards with potholes")
    idx = S.boot_indices(m, n_boot, boot_seed)
    x = x_all[use]
    share = {mode: known_share(pot[use], tot[mode][1][use]) for mode in C.FAIR_MODES}
    rho = {mode: rho_boots(x, share[mode], idx) for mode in C.FAIR_MODES}
    rho_rows = {}
    for mode in C.FAIR_MODES:
        r = summarise(rho[mode][0], rho[mode][1], conf)
        r["label"] = label(r["lo"], r["hi"])
        rho_rows[mode] = r
    t1_diff = paired(rho["C0"][0], rho["C0"][1], rho["F0"][0], rho["F0"][1], conf)
    t1 = dict(c0=rho_rows["C0"], f0=rho_rows["F0"], diff=t1_diff)
    t1["verdict"] = demographic_verdict((t1["c0"]["lo"], t1["c0"]["hi"]), (t1["f0"]["lo"], t1["f0"]["hi"]), (t1_diff["lo"], t1_diff["hi"]))
    ov_est, ov_boots = rho_boots(share["C0"], share["F0"], idx)
    t2 = summarise(ov_est, ov_boots, conf)
    t2["verdict"] = overlap_verdict(t2["lo"], t2["hi"])
    holm = S.holm([t1_diff["p"], t2["p"]])
    t1["holm_p"] = float(holm[0])
    t2["holm_p"] = float(holm[1])

    gmask = np.isin(ward_ids, np.asarray(group)) & (pot > 0)
    n_group = int(gmask.sum())
    if n_group < 3:
        raise ValueError("too few bottom-fifth wards with potholes")
    gidx = S.boot_indices(n_group, n_boot, boot_seed)
    gshare = {mode: (pooled_share(pot[gmask], tot[mode][1][gmask]), group_share_boots(pot[gmask], tot[mode][1][gmask], gidx)) for mode in C.FAIR_MODES}
    city_share = {mode: pooled_share(pot, tot[mode][1]) for mode in C.FAIR_MODES}
    cost = mode_costs(city_df)
    f0_gap = bool(rho_rows["F0"]["hi"] < 0)

    modes = []
    for mode in C.FAIR_MODES:
        g = summarise(gshare[mode][0], gshare[mode][1], conf)
        row = dict(mode=mode, city_known=city_share[mode], group_known=g["est"], group_lo=g["lo"], group_hi=g["hi"],
                   rho=rho_rows[mode]["est"], rho_lo=rho_rows[mode]["lo"], rho_hi=rho_rows[mode]["hi"], rho_label=rho_rows[mode]["label"],
                   fa=float(cost.loc[mode, "fa"]), flagged=float(cost.loc[mode, "flagged"]), visits=float(cost.loc[mode, "visits"]),
                   known_mean=float(cost.loc[mode, "known"]))
        row["precision"] = precision(row["fa"], row["flagged"])
        modes.append(row)

    fixes = {}
    for mode in FIX_MODES:
        cov_t = paired(gshare["F0"][0], gshare["F0"][1], gshare[mode][0], gshare[mode][1], conf)
        targets = [(cov_t["lo"], cov_t["hi"])]
        rho_t = None
        if f0_gap:
            rho_t = paired(rho["F0"][0], rho["F0"][1], rho[mode][0], rho[mode][1], conf)
            targets.append((rho_t["lo"], rho_t["hi"]))
        known_diff = city_share[mode] - city_share["F0"]
        fa_change = relative_change(float(cost.loc[mode, "fa"]), float(cost.loc["F0", "fa"]))
        verdict, why = fix_verdict(targets, known_diff, fa_change, known_guard, fa_guard)
        fixes[mode] = dict(verdict=verdict, why=why, coverage=cov_t, rho=rho_t, known_diff=known_diff, fa_change=fa_change,
                           precision=precision(float(cost.loc[mode, "fa"]), float(cost.loc[mode, "flagged"])),
                           fa_per_extra=fa_per_extra_known(float(cost.loc[mode, "fa"]), float(cost.loc["F0", "fa"]),
                                                           float(cost.loc[mode, "known"]), float(cost.loc["F0", "known"])))

    wards = pd.DataFrame(dict(ward_no=ward_ids, trait=np.asarray(trait, float), in_bottom_fifth=np.isin(ward_ids, np.asarray(group)), potholes=pot))
    for mode in C.FAIR_MODES:
        wards[f"known_{mode}"] = tot[mode][1]
        wards[f"share_{mode}"] = known_share(pot, tot[mode][1])
    return dict(n_wards=m, n_no_potholes=int((pot <= 0).sum()), n_group=n_group, n_group_total=int(np.isin(ward_ids, np.asarray(group)).sum()),
                f0_gap=f0_gap, t1=t1, t2=t2, modes=modes, fixes=fixes, wards=wards)


def seed_files(folder, placement, seed):
    folder = Path(folder)
    return folder / f"ward_{placement}_{seed}.csv.gz", folder / f"city_{placement}_{seed}.csv"


def save_seed(folder, placement, seed, ward_df, city_df):
    wf, cf = seed_files(folder, placement, seed)
    wf.parent.mkdir(parents=True, exist_ok=True)
    wt, ct = wf.with_name(wf.name + ".tmp"), cf.with_name(cf.name + ".tmp")
    ward_df.to_csv(wt, index=False, compression="gzip")
    city_df.to_csv(ct, index=False)
    os.replace(wt, wf)
    os.replace(ct, cf)


def load_seed(folder, placement, seed):
    wf, cf = seed_files(folder, placement, seed)
    if not (wf.exists() and cf.exists()):
        return None
    w = pd.read_csv(wf)
    c = pd.read_csv(cf)
    ok = (list(w.columns) == list(SEED_WARD_COLUMNS) and list(c.columns) == list(SEED_CITY_COLUMNS) and len(c) == len(C.FAIR_MODES)
          and set(w["placement"]) == {placement} and set(w["seed"]) == {seed} and set(c["placement"]) == {placement} and set(c["seed"]) == {seed})
    if not ok:
        raise ValueError(f"saved files for {placement} seed {seed} do not look like a finished run: delete them and rerun")
    return w, c


def lock_diff(old, new):
    a = json.loads(json.dumps(old))
    b = json.loads(json.dumps(new))
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def load_world(wards_path, hazard_path, theta):
    cfg = R.default_cfg()
    tab = pd.read_csv(wards_path)
    hz = pd.read_csv(hazard_path)
    inp = SC.load_inputs()
    order, idx = SC.ward_index(tab["ward_no"], inp["pieces"])
    tab = tab.set_index("ward_no").loc[order.to_numpy()].rename_axis("ward_no").reset_index()
    hz = hz.set_index("ward_no").loc[order.to_numpy()]
    cov = P.load_coverage(cfg["res"], cfg["gps_sd"], inp["pieces"], C.PROCESSED / "sim")
    hazard = {m: hz[f"h_{m}"].to_numpy() for m in C.FAIR_PLACEMENTS}
    ctx = RC.make_context(inp, cov, order, idx, hazard, tab[C.FAIR_PRED_COLUMN].to_numpy(), theta)
    return ctx, cfg


def run_seed(placement, seed, ctx):
    st = RC.prepare(seed, placement, ctx)
    order = ctx["ward_order"].to_numpy()
    wards, cities = [], []
    for mode in C.FAIR_MODES:
        if mode == "C0":
            w, c = RC.score(st, None, ctx, mode)
        else:
            e = RC.evaluate(st, mode, ctx)
            w, c = RC.score(st, e["flags"], ctx, mode, e["visited"])
        w = w.assign(placement=placement, seed=seed, mode=mode, ward_no=order[w["ward_idx"].to_numpy()]).drop(columns="ward_idx")
        wards.append(w[list(SEED_WARD_COLUMNS)])
        cities.append(dict(placement=placement, seed=seed, mode=mode, **c))
    return pd.concat(wards, ignore_index=True), pd.DataFrame(cities)[list(SEED_CITY_COLUMNS)]

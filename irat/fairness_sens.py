import contextlib

import numpy as np
import pandas as pd

from irat import config as C
from irat import fairness_run as FR
from irat import fairness_stats as S
from irat import sim_complaints as SC
from irat import sim_recheck as RC

ALT_KINDS = ("partial_density", "weighted_population")


@contextlib.contextmanager
def override(**values):
    missing = [k for k in values if not hasattr(C, k)]
    if missing:
        raise AttributeError(f"unknown setting(s): {missing}")
    old = {k: getattr(C, k) for k in values}
    try:
        for k, v in values.items():
            setattr(C, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(C, k, v)


def variant_list():
    out = []

    def add(vid, label, const=None, k=None, lr=None, hazard="central", pred=None):
        out.append(dict(id=vid, label=label, const=const or {}, k=k, lr=lr, hazard=hazard, pred=C.FAIR_PRED_COLUMN if pred is None else pred))

    for s in C.SIM_EQUIPPED_SWEEP:
        if s != C.SIM_EQUIPPED_SHARE:
            add(f"equipped_{s * 100:g}pct", f"equipped share {s:.0%}", const=dict(SIM_EQUIPPED_SHARE=s))
    for r in C.FAIR_SENS_FA:
        add(f"false_alarm_{str(r).replace('.', 'p')}", f"false alarms {r:g} per km", const=dict(SIM_FA_PER_KM=r))
    for k in C.FAIR_VAN_SWEEP:
        add(f"van_{k}", f"van {k} cells a day", k=int(k))
    for lr in C.COMPLAINT_LR_SWEEP:
        add(f"odds_ratio_{lr:g}", f"complaint odds ratio {lr:g}", lr=float(lr))
    add("complaints_2022", "complaint targets from 2022 only", hazard="years")
    add(f"duplicates_{int(round(C.COMPLAINT_DUP_SWEEP[0] * 100))}", f"each complaint = {C.COMPLAINT_DUP_SWEEP[0]:g} distinct potholes", hazard="dup")
    add("prediction_mean12", "prediction = ward 12-month complaint mean", pred=C.FAIR_SENS_PRED_COLUMN)
    add("detection_upper", "detection per pass 39/68", const=dict(SIM_DETECT_PER_PASS=C.SIM_DETECT_UPPER))
    ids = [v["id"] for v in out]
    if len(set(ids)) != len(ids):
        raise ValueError("variant ids must be different")
    return out


def calibrate(inp, idx, tab, order, years, placement, seeds):
    nw = len(order)
    parts = []
    for s in seeds:
        tr = SC.truth_for(s, placement, inp)
        parts.append((tr["appear_day"].to_numpy(), tr["repair_day"].to_numpy(), idx[tr["piece_idx"].to_numpy()]))
    wi = np.concatenate([p[2] for p in parts])
    m = np.concatenate([SC.days_standing(p[0], p[1], C.SIM_DAYS) for p in parts])
    target = SC.target_per_year(tab, years=years)
    h, exp, cap, matched = SC.solve_hazard(wi, m, target, nw, len(seeds))
    reach = cap > 0
    return dict(h=h, expected=exp, matched=matched, target=target, reach=reach, share_match=float(matched[reach].mean()),
                unreachable=int(((~matched) & (target > 0)).sum()))


def load_base(wards_path, hazard_path, theta):
    from irat import sim_passes as P
    from irat import sim_run as R
    tab = pd.read_csv(wards_path)
    hz = pd.read_csv(hazard_path)
    inp = SC.load_inputs()
    order, idx = SC.ward_index(tab["ward_no"], inp["pieces"])
    tab = tab.set_index("ward_no").loc[order.to_numpy()].rename_axis("ward_no").reset_index()
    hz = hz.set_index("ward_no").loc[order.to_numpy()]
    cfg = R.default_cfg()
    cov = P.load_coverage(cfg["res"], cfg["gps_sd"], inp["pieces"], C.PROCESSED / "sim")
    dup = f"_dup{int(round(C.COMPLAINT_DUP_SWEEP[0] * 100))}"
    hazard = dict(central={m: hz[f"h_{m}"].to_numpy() for m in C.FAIR_PLACEMENTS}, dup={m: hz[f"h_{m}{dup}"].to_numpy() for m in C.FAIR_PLACEMENTS})
    return dict(inp=inp, order=order, idx=idx, tab=tab, cov=cov, hazard=hazard, theta=float(theta), cfg=cfg)


def add_years_hazard(base, seeds):
    years = tuple(C.FAIR_SENS_COMPLAINT_YEARS)
    cal = {m: calibrate(base["inp"], base["idx"], base["tab"], base["order"], years, m, seeds) for m in C.FAIR_PLACEMENTS}
    base["hazard"]["years"] = {m: cal[m]["h"] for m in C.FAIR_PLACEMENTS}
    return cal


def build_ctx(variant, base):
    pred = base["tab"][variant["pred"]].to_numpy()
    return RC.make_context(base["inp"], base["cov"], base["order"], base["idx"], base["hazard"][variant["hazard"]], pred, base["theta"],
                           k=variant["k"], lr=variant["lr"])


def null_variant():
    return dict(id="central", label="central setting", const={}, k=None, lr=None, hazard="central", pred=C.FAIR_PRED_COLUMN)


def run_variant_jobs(variant, base, jobs):
    with override(**variant["const"]):
        ctx = build_ctx(variant, base)
        for placement, seed in jobs:
            yield placement, seed, FR.run_seed(placement, seed, ctx)


def run_variant_seed(variant, placement, seed, base):
    return next(run_variant_jobs(variant, base, [(placement, seed)]))[2]


def alt_analysis(ward_df, ward_ids, trait, density, population, n_boot=None, boot_seed=None, conf=None):
    n_boot = C.BOOTSTRAP_N if n_boot is None else n_boot
    boot_seed = C.FAIR_BOOT_SEED if boot_seed is None else boot_seed
    conf = C.EVAL_CONF if conf is None else conf
    ward_ids = np.asarray(ward_ids)
    tot = FR.totals(ward_df, ward_ids)
    pot = tot["C0"][0]
    x_all = FR.orientation(C.FAIR_PRIMARY_TRAIT) * np.asarray(trait, float)
    z_all = np.asarray(density, float)
    w_all = np.asarray(population, float)
    use = (pot > 0) & np.isfinite(x_all) & np.isfinite(z_all) & np.isfinite(w_all)
    m = int(use.sum())
    if m < 10:
        raise ValueError("too few wards with potholes")
    idx = S.boot_indices(m, n_boot, boot_seed)
    x, z, w = x_all[use], z_all[use], w_all[use]
    share = {mode: FR.known_share(pot[use], tot[mode][1][use]) for mode in ("C0", "F0")}

    def partial(a, b):
        return float(S.partial_spearman_rows(a[None], b[None], z[None])[0]), S.partial_spearman_rows(a[idx], b[idx], z[idx])

    def weighted(a, b):
        return float(S.weighted_spearman_rows(a[None], b[None], w[None])[0]), S.weighted_spearman_rows(a[idx], b[idx], w[idx])

    out = {}
    for name, fn in (("partial_density", partial), ("weighted_population", weighted)):
        c0 = fn(x, share["C0"])
        f0 = fn(x, share["F0"])
        t1 = dict(c0=FR.summarise(c0[0], c0[1], conf), f0=FR.summarise(f0[0], f0[1], conf), diff=FR.paired(c0[0], c0[1], f0[0], f0[1], conf))
        t1["verdict"] = FR.demographic_verdict((t1["c0"]["lo"], t1["c0"]["hi"]), (t1["f0"]["lo"], t1["f0"]["hi"]), (t1["diff"]["lo"], t1["diff"]["hi"]))
        ov = fn(share["C0"], share["F0"])
        t2 = FR.summarise(ov[0], ov[1], conf)
        t2["verdict"] = FR.overlap_verdict(t2["lo"], t2["hi"])
        out[name] = dict(t1=t1, t2=t2, n_wards=m)
    return out


def verdict_changes(central, other):
    return [(key, central[key], other[key]) for key in other if key in central and other[key] != central[key]]

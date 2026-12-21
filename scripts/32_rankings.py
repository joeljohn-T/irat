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

IN_POTHOLES = C.TIER4_DIR / "potholes_31b.csv.gz"
RES_DIR = C.RESULTS / "phase6_32_rankings"
EXPECTED_WEIGHTS = {
    "crisp": (0.571, 0.286, 0.143),
    "chang": (0.678, 0.322, 0.000),
    "buckley": (0.552, 0.299, 0.150),
}
WEIGHT_TOL = 0.0006
PERSONAL_WORDS = ("name", "phone", "mobile", "email", "contact")
METHODS = ("chang", "buckley", "topsis", "harm")
LABELS = {"crisp": "Crisp AHP", "chang": "Chang fuzzy AHP", "buckley": "Buckley fuzzy AHP", "topsis": "TOPSIS", "harm": "Harm score S x T x R"}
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


def seed_scores(p, seeds):
    s, t = p["S"].to_numpy(float), p["T"].to_numpy(float)
    r = p["R"].to_numpy(float)
    w = {"crisp": np.array(C.AHP_WEIGHTS), "chang": F.chang_weights(C.AHP_PAIRWISE, C.FUZZY_SPREAD), "buckley": F.buckley_weights(C.AHP_PAIRWISE, C.FUZZY_SPREAD)}
    out = {}
    for sd in seeds:
        c = p[f"conf_s{sd:02d}"].to_numpy(float)
        x = np.column_stack([s, t, c])
        out[sd] = {
            "crisp": F.weighted_score(x, w["crisp"]),
            "chang": F.weighted_score(x, w["chang"]),
            "buckley": F.weighted_score(x, w["buckley"]),
            "topsis": F.topsis_score(x, w["crisp"]),
            "harm": F.harm_score(s, t, r),
        }
        out[sd] = {k: np.round(v, F.SCORE_DECIMALS) for k, v in out[sd].items()}
    return w, out


def pair_metrics(sc, idx, mask_idx=None):
    out = {}
    k = F.top_count(len(idx))
    wb = F.topk_weights(sc["crisp"][idx], k)
    for m in METHODS:
        if m == "harm":
            continue
        out[m] = (F.overlap(wb, F.topk_weights(sc[m][idx], k)), F.tau_b(sc["crisp"][idx], sc[m][idx]))
    if mask_idx is not None:
        k2 = F.top_count(len(mask_idx))
        w2 = F.topk_weights(sc["crisp"][mask_idx], k2)
        out["harm"] = (F.overlap(w2, F.topk_weights(sc["harm"][mask_idx], k2)), F.tau_b(sc["crisp"][mask_idx], sc["harm"][mask_idx]))
    return out


def ward_groups(ward, rows):
    g = {}
    for i in rows:
        g.setdefault(int(ward[i]), []).append(i)
    return {k: np.array(v) for k, v in g.items()}


def resample(groups, rng):
    keys = list(groups)
    pick = rng.integers(0, len(keys), len(keys))
    return np.concatenate([groups[keys[i]] for i in pick])


def main():
    t0 = time.time()
    if not check(IN_POTHOLES.exists(), f"found {IN_POTHOLES.name}"):
        print("RESULT: run script 31b first")
        return
    RES_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(IN_POTHOLES)
    bad = [c for c in raw.columns if any(w in c.lower() for w in PERSONAL_WORDS)]
    check(not bad, f"no personal column in the input ({bad if bad else 'none'})")
    n_all = len(raw)
    p = raw[~raw["cost_outlier"].astype(bool)].reset_index(drop=True)
    n_out = n_all - len(p)
    print(f"         info: {n_all:,} potholes, {n_out} cost outliers left out of the central run, {len(p):,} kept")
    seeds = list(C.CONF_SEEDS)
    need = ["S", "T", "ward_no", "repair_mm", "road_class", "zone", "fms_status", "R"] + [f"conf_s{s:02d}" for s in seeds]
    check(all(c in p.columns for c in need), "all input columns are present")
    check(p[["S", "T"] + [f"conf_s{s:02d}" for s in seeds]].notna().all().all(), "S, T and all 20 confidence draws are complete")

    lock = dict(
        severity=C.TIER4_SEVERITY_VALUE, road=C.TIER4_ROAD_VALUE, ahp_pairwise=C.AHP_PAIRWISE, ahp_weights=C.AHP_WEIGHTS,
        fuzzy_spread=C.FUZZY_SPREAD, top_k=C.TOP_K, same_list_overlap=C.SAME_LIST_OVERLAP, bootstrap_n=C.BOOTSTRAP_N,
        boot_seed=C.TIER4_BOOT_SEED, seeds=seeds, done_status=list(C.FMS_DONE_STATUS), crash_years=C.CRASH_YEARS,
        station_inside_min=C.STATION_INSIDE_MIN, potholes_31b_sha256=sha256(IN_POTHOLES), n_potholes_kept=len(p),
    )
    (RES_DIR / "lock_32.json").write_text(json.dumps(lock, indent=2, default=str))

    w, sc = seed_scores(p, seeds)
    wt = pd.DataFrame([dict(method=LABELS[k], S=v[0], T=v[1], C=v[2]) for k, v in w.items()]).round(3)
    wt.to_csv(RES_DIR / "weights_32.csv", index=False)
    for k, exp in EXPECTED_WEIGHTS.items():
        check(bool(np.all(np.abs(w[k] - np.array(exp)) <= WEIGHT_TOL)), f"{LABELS[k]} weights {np.round(w[k], 3).tolist()} equal the design table {list(exp)}")
    check(abs(float(np.sum(w["chang"])) - 1) < 1e-9 and abs(float(np.sum(w["buckley"])) - 1) < 1e-9, "fuzzy weights add to 1")

    allscores = np.concatenate([np.concatenate([sc[sd][m][np.isfinite(sc[sd][m])] for m in sc[sd] if m != "harm"]) for sd in seeds])
    check(bool(np.all((allscores >= 0) & (allscores <= 1))), "every score lies between 0 and 1")
    check(bool(np.array_equal(sc[seeds[0]]["chang"], sc[seeds[1]]["chang"])), "Chang scores do not change with the confidence draw (weight on C is 0)")

    n = len(p)
    ward = p["ward_no"].to_numpy()
    has_r = p["R"].notna().to_numpy()
    sub = np.where(has_r)[0]
    full = np.arange(n)
    print(f"         info: harm score is compared on the {len(sub):,} potholes that have R")
    base = F.topk_weights(sc[seeds[0]]["crisp"], F.top_count(n))
    check(abs(base.sum() - F.top_count(n)) < 1e-9, f"top 10% holds exactly {F.top_count(n)} potholes (ties counted fractionally)")
    check(abs(F.overlap(base, base) - 1) < 1e-12 and abs(F.tau_b(sc[seeds[0]]["crisp"], sc[seeds[0]]["crisp"]) - 1) < 1e-12, "a list compared with itself gives overlap 1 and tau 1")

    per_seed = []
    for sd in seeds:
        for m, (ov, ta) in pair_metrics(sc[sd], full, sub).items():
            per_seed.append(dict(seed=sd, method=m, overlap=ov, tau=ta))
    ps = pd.DataFrame(per_seed)
    ps.to_csv(RES_DIR / "per_seed_32.csv", index=False)
    point = ps.groupby("method")[["overlap", "tau"]].mean()

    rng = np.random.default_rng(C.TIER4_BOOT_SEED)
    g_full = ward_groups(ward, full)
    g_sub = ward_groups(ward, sub)
    boots = {m: [] for m in METHODS}
    for _ in range(C.BOOTSTRAP_N):
        sd = seeds[int(rng.integers(0, len(seeds)))]
        idx = resample(g_full, rng)
        idx_s = resample(g_sub, rng)
        k = F.top_count(len(idx))
        wb = F.topk_weights(sc[sd]["crisp"][idx], k)
        for m in ("chang", "buckley", "topsis"):
            boots[m].append((F.overlap(wb, F.topk_weights(sc[sd][m][idx], k)), F.tau_b(sc[sd]["crisp"][idx], sc[sd][m][idx])))
        k2 = F.top_count(len(idx_s))
        w2 = F.topk_weights(sc[sd]["crisp"][idx_s], k2)
        boots["harm"].append((F.overlap(w2, F.topk_weights(sc[sd]["harm"][idx_s], k2)), F.tau_b(sc[sd]["crisp"][idx_s], sc[sd]["harm"][idx_s])))
    a = (1 - C.EVAL_CONF) / 2 * 100
    rows = []
    for m in METHODS:
        b = np.array(boots[m], dtype=float)
        lo_o, hi_o = np.nanpercentile(b[:, 0], [a, 100 - a])
        lo_t, hi_t = np.nanpercentile(b[:, 1], [a, 100 - a])
        rows.append(dict(method=LABELS[m], overlap_top10=point.loc[m, "overlap"], overlap_low=lo_o, overlap_high=hi_o,
                         tau_b=point.loc[m, "tau"], tau_low=lo_t, tau_high=hi_t, verdict=F.verdict(lo_o, hi_o, C.SAME_LIST_OVERLAP),
                         compared_on=len(sub) if m == "harm" else n))
    comp = pd.DataFrame(rows)
    comp.round(4).to_csv(RES_DIR / "comparison_32.csv", index=False)
    check(comp["overlap_top10"].between(0, 1).all(), "all overlaps lie between 0 and 1")
    check(comp["overlap_low"].le(comp["overlap_high"]).all(), "every interval has low <= high")

    cpairs = []
    for i, s1 in enumerate(seeds):
        for s2 in seeds[i + 1:]:
            k = F.top_count(n)
            cpairs.append((F.overlap(F.topk_weights(sc[s1]["crisp"], k), F.topk_weights(sc[s2]["crisp"], k)), F.tau_b(sc[s1]["crisp"], sc[s2]["crisp"])))
    cp = np.array(cpairs)
    ceff = dict(pairs=len(cp), overlap_mean=float(cp[:, 0].mean()), overlap_min=float(cp[:, 0].min()), tau_mean=float(cp[:, 1].mean()), tau_min=float(cp[:, 1].min()))
    (RES_DIR / "c_effect_32.json").write_text(json.dumps(ceff, indent=2))

    bands = []
    x1 = np.column_stack([p["S"], p["T"], p[f"conf_s{seeds[0]:02d}"]])
    for key in ("crisp", "chang", "buckley"):
        sco = F.weighted_score(x1, w[key])
        bands.append(dict(method=LABELS[key], high=int((sco >= C.PRIORITY_HIGH).sum()), medium=int(((sco >= C.PRIORITY_MEDIUM) & (sco < C.PRIORITY_HIGH)).sum()), low=int((sco < C.PRIORITY_MEDIUM).sum())))
    pd.DataFrame(bands).to_csv(RES_DIR / "bands_32.csv", index=False)

    memb = {}
    for m in ("crisp",) + METHODS:
        if m == "harm":
            wsum = np.zeros(n)
            for sd in seeds[:1]:
                wsum[sub] = F.topk_weights(sc[sd]["harm"][sub], F.top_count(len(sub)))
            memb[m] = wsum
        else:
            memb[m] = np.mean([F.topk_weights(sc[sd][m], F.top_count(n)) for sd in seeds], axis=0)
    prof = []
    for dim in ("repair_mm", "road_class", "zone"):
        for lvl, idx in p.groupby(dim).groups.items():
            ix = np.asarray(idx)
            row = dict(dimension=dim, level=lvl, potholes=len(ix), share_of_all=len(ix) / n)
            for m in memb:
                row[f"top10_share_{m}"] = memb[m][ix].sum() / memb[m].sum() if memb[m].sum() > 0 else np.nan
            prof.append(row)
    pd.DataFrame(prof).round(4).to_csv(RES_DIR / "profile_32.csv", index=False)
    wr = p.groupby("ward_no").size().rename("potholes").reset_index()
    for m in memb:
        wr[f"top10_count_{m}"] = p.assign(_w=memb[m]).groupby("ward_no")["_w"].sum().reindex(wr["ward_no"]).to_numpy()
    wr.round(3).to_csv(RES_DIR / "ward_top_32.csv", index=False)
    check(abs(wr["top10_count_crisp"].sum() - F.top_count(n)) < 1e-6, "ward top-10% counts add up to the top-10% size")

    done = p["fms_status"].isin(C.FMS_DONE_STATUS).to_numpy()
    rep = [dict(method="all potholes", potholes=n, share_with_work_done_status=float(done.mean()))]
    for m in memb:
        wsum = memb[m].sum()
        rep.append(dict(method=LABELS[m], potholes=round(float(wsum), 1), share_with_work_done_status=float((memb[m] * done).sum() / wsum) if wsum > 0 else float("nan")))
    pd.DataFrame(rep).round(4).to_csv(RES_DIR / "repaired_32.csv", index=False)

    distinct = {m: int(len(np.unique(sc[seeds[0]][m]))) for m in ("crisp", "chang", "buckley", "topsis")}
    summary = dict(script="32", potholes=n, cost_outliers_left_out=n_out, potholes_with_R=int(len(sub)),
                   weights={LABELS[k]: np.round(v, 3).tolist() for k, v in w.items()},
                   comparison=comp.round(4).to_dict(orient="records"), c_effect=ceff, bands=bands, distinct_scores=distinct,
                   done_share_all=float(done.mean()), problems=problems, input_sha256=lock["potholes_31b_sha256"],
                   labels="Rankings Simulated (real potholes, classes and costs; assumed values; drawn confidence)")
    (RES_DIR / "summary_32.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\nSUMMARY (32)  five rankings [Simulated: real potholes, assumed values, drawn confidence]")
    print(f"potholes {n:,} (cost outliers left out: {n_out}); harm compared on {len(sub):,}")
    for r in comp.itertuples():
        print(f"{r.method:<22} overlap {r.overlap_top10:.3f} ({r.overlap_low:.3f} to {r.overlap_high:.3f})  tau-b {r.tau_b:.3f} ({r.tau_low:.3f} to {r.tau_high:.3f})  {r.verdict}")
    print(f"C alone moves crisp AHP: overlap between two confidence draws {ceff['overlap_mean']:.3f} (lowest {ceff['overlap_min']:.3f}), tau {ceff['tau_mean']:.3f}")
    print("distinct scores: " + ", ".join(f"{k} {v:,}" for k, v in distinct.items()))
    for b in bands:
        print(f"bands {b['method']}: High {b['high']:,}, Medium {b['medium']:,}, Low {b['low']:,}")
    print(f"share with a work-done status: all {done.mean() * 100:.1f}%; top 10% crisp {pd.DataFrame(rep).set_index('method').loc['Crisp AHP', 'share_with_work_done_status'] * 100:.1f}%")
    print(f"minutes {(time.time() - t0) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

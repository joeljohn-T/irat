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
from irat import fairness as F
from irat import fairness_stats as S

WARDS = C.FAIR_DIR / "wards_35.csv"
NEIGHBOURS = C.FAIR_DIR / "neighbours_35.csv"
RES_DIR = C.RESULTS / "phase7_36_measured"
N_WARDS = 198
MIN_WARDS = 150
RULE = ("per measure and trait: GAP if the upper end of the 95% ward-bootstrap interval of the oriented Spearman rho is below 0, "
        "REVERSE if the lower end is above 0, NO GAP FOUND otherwise; traits without a disadvantaged direction: NEGATIVE, POSITIVE, NO LINK")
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


def orientation(trait):
    flag = C.FAIR_DISADVANTAGED_HIGH[trait]
    return (-1.0 if flag is False else 1.0), flag is not None


def group_of(measure):
    if measure in C.FAIR_MEASURES_MAIN:
        return "main"
    if measure in C.FAIR_MEASURES_SECOND:
        return "second"
    return "descriptive"


def gap_row(t, trait, measure, cache):
    sign, directional = orientation(trait)
    cols = list(dict.fromkeys(["ward_no", trait, measure, "density_per_km2", "population"]))
    d = t[cols].replace([np.inf, -np.inf], np.nan).dropna(subset=[trait, measure])
    x = sign * d[trait].to_numpy(float)
    y = d[measure].to_numpy(float)
    m = len(d)
    if m not in cache:
        cache[m] = S.boot_indices(m, C.BOOTSTRAP_N, C.FAIR_BOOT_SEED)
    idx = cache[m]
    rho = float(S.spearman_rows(x[None], y[None])[0])
    lo, hi, p, nan = S.interval(S.spearman_rows(x[idx], y[idx]), C.EVAL_CONF)
    fr = float(S.fifths_ratio_rows(x[None], y[None], C.FAIR_QUANTILES)[0])
    flo, fhi, _, fnan = S.interval(S.fifths_ratio_rows(x[idx], y[idx], C.FAIR_QUANTILES), C.EVAL_CONF)
    raw = float(spearmanr(d[trait], d[measure])[0])
    row = dict(trait=trait, measure=measure, group=group_of(measure), directional=directional, n_wards=m, rho=rho, lo=lo, hi=hi,
               p_boot=p, verdict=S.verdict(lo, hi, directional), fifths_ratio=fr, fifths_lo=flo, fifths_hi=fhi,
               fifths_blank_resamples=fnan, raw_rho=raw, rho_partial_density=np.nan, partial_lo=np.nan, partial_hi=np.nan,
               rho_weighted_population=np.nan, weighted_lo=np.nan, weighted_hi=np.nan, holm_p=np.nan)
    if trait == C.FAIR_PRIMARY_TRAIT and measure in C.FAIR_MEASURES_MAIN:
        z = d["density_per_km2"].to_numpy(float)
        w = d["population"].to_numpy(float)
        row["rho_partial_density"] = float(S.partial_spearman_rows(x[None], y[None], z[None])[0])
        row["partial_lo"], row["partial_hi"], _, _ = S.interval(S.partial_spearman_rows(x[idx], y[idx], z[idx]), C.EVAL_CONF)
        row["rho_weighted_population"] = float(S.weighted_spearman_rows(x[None], y[None], w[None])[0])
        row["weighted_lo"], row["weighted_hi"], _, _ = S.interval(S.weighted_spearman_rows(x[idx], y[idx], w[idx]), C.EVAL_CONF)
    return row


def fmt(v, digits=2):
    return "  n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.{digits}f}"


def main():
    t_all = time.time()
    missing = [str(p) for p in (WARDS, NEIGHBOURS) if not Path(p).exists()]
    if missing:
        sys.exit("Missing input files (run script 35 first): " + "; ".join(missing))
    t = pd.read_csv(WARDS)
    nb = pd.read_csv(NEIGHBOURS)
    t["fms_per_road_km"] = F.ratio(t["fms_potholes"], t["road_km"]).to_numpy()
    measures = list(C.FAIR_MEASURES_MAIN) + list(C.FAIR_MEASURES_SECOND) + list(C.FAIR_MEASURES_DESCRIPTIVE)
    traits = list(C.FAIR_TRAITS)

    RES_DIR.mkdir(parents=True, exist_ok=True)
    lock = dict(script="36", bootstrap_n=C.BOOTSTRAP_N, confidence=C.EVAL_CONF, boot_seed=C.FAIR_BOOT_SEED, moran_permutations=C.MORAN_PERM,
                quantiles=C.FAIR_QUANTILES, primary_trait=C.FAIR_PRIMARY_TRAIT, traits=traits,
                disadvantaged_high={k: v for k, v in C.FAIR_DISADVANTAGED_HIGH.items()},
                measures_main=list(C.FAIR_MEASURES_MAIN), measures_second=list(C.FAIR_MEASURES_SECOND),
                measures_descriptive=list(C.FAIR_MEASURES_DESCRIPTIVE), rule=RULE,
                sha256=dict(wards_35=sha256(WARDS), neighbours_35=sha256(NEIGHBOURS)))
    (RES_DIR / "lock_36.json").write_text(json.dumps(lock, indent=2))

    print("\nCHECKS")
    check(len(t) == N_WARDS and t["ward_no"].is_unique, f"{len(t)} different wards in the Phase 7 table")
    absent = [c for c in traits + measures if c not in t.columns]
    check(not absent, "every trait and measure column exists" + (f" (missing {absent})" if absent else ""))
    if absent:
        sys.exit("PROBLEM: " + "; ".join(problems))
    known = set(t["ward_no"])
    check(set(nb["ward_no"]) <= known and set(nb["neighbour_no"]) <= known, "neighbour list uses only the 198 ward numbers")
    check(set(map(tuple, nb.to_numpy())) == set(map(tuple, nb[["neighbour_no", "ward_no"]].to_numpy())), "neighbour list is symmetric")
    check(all(C.FAIR_PRIMARY_TRAIT == tr for tr in traits[:1]) and C.FAIR_PRIMARY_TRAIT in traits, "primary trait is the first trait")
    check(set(C.FAIR_MEASURES_MAIN).isdisjoint(C.FAIR_MEASURES_SECOND) and set(C.FAIR_MEASURES_MAIN + C.FAIR_MEASURES_SECOND).isdisjoint(C.FAIR_MEASURES_DESCRIPTIVE),
          "no measure sits in two groups")
    check(sha256(WARDS) == json.loads((RES_DIR / "lock_36.json").read_text())["sha256"]["wards_35"], "lock file written before any statistic and matches the input")
    check(not any(np.isinf(t[c]).any() for c in traits + measures), "no infinite values in any trait or measure")

    cache = {}
    rows = [gap_row(t, tr, ms, cache) for tr in traits for ms in measures]
    g = pd.DataFrame(rows)
    main_mask = (g["trait"] == C.FAIR_PRIMARY_TRAIT) & (g["group"] == "main")
    g.loc[main_mask, "holm_p"] = S.holm(g.loc[main_mask, "p_boot"].to_numpy())

    signs = np.array([orientation(tr)[0] for tr in g["trait"]])
    check(bool(np.allclose(g["rho"], signs * g["raw_rho"], atol=1e-9)), f"all {len(g)} rows: oriented rho equals the sign times scipy's Spearman (largest gap {float(np.max(np.abs(g['rho'] - signs * g['raw_rho']))):.1e})")
    check(bool((g["lo"] <= g["hi"]).all()), "every interval has its lower end below its upper end")
    check(int(g["n_wards"].min()) >= MIN_WARDS, f"every row uses at least {MIN_WARDS} wards (fewest {int(g['n_wards'].min())})")
    check(bool(g["rho"].between(-1, 1).all()), "every rho lies between -1 and 1")
    check(bool((g["holm_p"].dropna() >= g.loc[main_mask, "p_boot"]).all()) and int(main_mask.sum()) == len(C.FAIR_MEASURES_MAIN), f"Holm over {int(main_mask.sum())} main rows never lowers a p value")
    check(not bool(np.isinf(g[["fifths_ratio", "fifths_lo", "fifths_hi"]]).any().any()), "no infinite fifths ratio")
    check(int(g["fifths_blank_resamples"].max()) <= C.BOOTSTRAP_N // 100, f"fifths ratio undefined in at most 1% of resamples (most {int(g['fifths_blank_resamples'].max())})")

    spatial = []
    for name in traits + measures:
        r = S.moran_test(t.set_index("ward_no")[name].replace([np.inf, -np.inf], np.nan), nb, C.MORAN_PERM, C.FAIR_BOOT_SEED)
        spatial.append(dict(variable=name, kind="trait" if name in traits else group_of(name), **r))
    mo = pd.DataFrame(spatial)
    check(bool(mo["p"].between(0, 1).all()) and bool(mo["I"].between(-1, 1.2).all()), "Moran's I and its p value are in range for every variable")

    g.to_csv(RES_DIR / "gaps_36.csv", index=False)
    mo.to_csv(RES_DIR / "moran_36.csv", index=False)
    counts = g.groupby(["trait", "verdict"]).size().unstack(fill_value=0)
    summary = dict(script="36", rows=len(g), main_rows=int(main_mask.sum()), verdict_counts={k: {kk: int(vv) for kk, vv in v.items()} for k, v in counts.to_dict("index").items()},
                   main={r.measure: dict(rho=round(r.rho, 4), lo=round(r.lo, 4), hi=round(r.hi, 4), verdict=r.verdict, holm_p=round(r.holm_p, 4)) for r in g[main_mask].itertuples()},
                   moran_p_below_005=[r.variable for r in mo.itertuples() if r.p < 0.05], problems=problems,
                   labels="complaints, spending, road km, census traits Measured; bus coverage Measured geometry of a timetable; repaired shares Simulated and descriptive only")
    (RES_DIR / "summary_36.json").write_text(json.dumps(summary, indent=2))

    sc = "SC/ST share"
    print(f"\nSUMMARY (36)  Phase 7 measured gaps, 198 wards  [Measured; repaired shares Simulated, descriptive only]")
    print(f"rule fixed before testing: {RULE}")
    print(f"{C.BOOTSTRAP_N} ward resamples, {int(C.EVAL_CONF * 100)}% intervals; rho is oriented so that NEGATIVE means the disadvantaged wards are worse off")
    print(f"\nMAIN ROWS: {sc} (disadvantaged = high), measures per road km; Holm over these {int(main_mask.sum())}")
    print(f"{'measure':<28}{'n':>4}{'rho':>7}{'95% interval':>18}  {'verdict':<14}{'holm p':>7}{'fifths ratio (95%)':>26}{'partial|dens':>14}{'weighted|pop':>14}")
    for r in g[main_mask].itertuples():
        print(f"{r.measure:<28}{r.n_wards:>4}{r.rho:>+7.2f}{f'[{r.lo:+.2f}, {r.hi:+.2f}]':>18}  {r.verdict:<14}{r.holm_p:>7.3f}"
              f"{f'{r.fifths_ratio:.2f} ({r.fifths_lo:.2f} to {r.fifths_hi:.2f})':>26}{r.rho_partial_density:>+14.2f}{r.rho_weighted_population:>+14.2f}")
    for r in g[main_mask & (g['verdict'] == 'NO GAP FOUND')].itertuples():
        print(f"  no gap found for {r.measure}: a gap as large as rho {r.lo:+.2f} is not ruled out")
    print("\nALL OTHER ROWS (trait, measure, group, n, rho, interval, verdict, fifths ratio)")
    for r in g[~main_mask].itertuples():
        print(f"  {r.trait:<16}{r.measure:<34}{r.group:<12}{r.n_wards:>4}{r.rho:>+7.2f}{f'[{r.lo:+.2f}, {r.hi:+.2f}]':>18}  {r.verdict:<13}{r.fifths_ratio:>6.2f}")
    print("\nverdict counts per trait:")
    print(counts.to_string())
    print("\nSPATIAL CHECK, Moran's I of ranks (one-sided p for clustering; a small p means neighbouring wards look alike and the ward intervals above are probably too narrow)")
    for r in mo.itertuples():
        print(f"  {r.variable:<34}{r.kind:<12}n {r.n:>3}  I {r.I:+.3f}  p {r.p:.3f}" + ("   <- clustered" if r.p < 0.05 else ""))
    print(f"\nminutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

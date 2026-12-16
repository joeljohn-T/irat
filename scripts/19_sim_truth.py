# ---------------------------------------------------------------------------
# IRAT major project | Phase 4 (simulator and map) | Tier 2 | script 19
#
# WHAT IT DOES
#   Builds and checks the simulated potholes (the "truth") that the virtual buses look for
#   (design approved 16 Dec 2026). No bus and no detector is in this script.
#   1. Reads Fix My Street 2022 (data/raw/fix_my_street_clean_v2.csv): potholes that were not
#      Rejected or Transferred, per ward number (from Ward_Name "(nnn)"). Complaints are used for
#      two things only: how many potholes stand at day 0 and how they are shared between wards (P1).
#      They are never used as truth for a place.
#   2. Reads the road pieces of script 17. P2 = potholes spread evenly per road km; P1 = shared
#      between wards like the FMS potholes, evenly per km inside a ward. Both are reported.
#   3. Potholes appear (steady state: arrivals x mean delay = standing stock, x3 in June to November
#      [Assumed]) and are repaired after a delay (median 45 days [Assumed, from the FMS survival
#      estimate below; it matches at 39 days and is faster than FMS at 30 days]). They do not grow. Day 0 = 1 April 2027 [Assumed].
#   4. Checks: stock stays at the FMS count before the monsoon, monsoon arrivals are x mult, P1 follows
#      the FMS ward shares, P2 follows road km, the same seed repeats exactly, tuning and test seeds
#      do not overlap. Prints the modelled repair delay next to the delay estimated from FMS.
#   5. Writes data/processed/sim/ward_weights.csv and, in results/phase4_19_truth/: summary_19.json,
#      stock_by_day_central.csv, repair_vs_fms.csv, sweep_sizes.csv.
#   The potholes themselves are not saved: scripts 20 to 22 call irat.sim_truth.make_truth(seed, ...)
#   and get the same potholes every time.
#
# HOW TO RUN (laptop, D:\irat-major, inside .venv)
#   python scripts\19_sim_truth.py          (needs data\processed\osm from script 17; about 1 minute)
#
# EXPECTED
#   8,523 FMS potholes, stock about 8,523 on days 0 to 60, monsoon ratio about 3, ALL CHECKS PASSED.
#   Labels: FMS counts and the repair estimate [Measured]; everything else in the model [Assumed].
#
# PASTE BACK
#   Everything from "SUMMARY" to the end.
# ---------------------------------------------------------------------------
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C  # noqa: E402
from irat import sim_truth as S  # noqa: E402

OSM_PIECES = C.PROCESSED / "osm" / "road_pieces.csv.gz"
OUT_DIR = C.PROCESSED / "sim"
RES_DIR = C.RESULTS / "phase4_19_truth"
FMS_POTHOLES_EXPECTED = 8523            # [Measured, 16 Dec 2026] not Rejected, not Transferred, type Pothole
FMS_DONE_EXPECTED = {14: 0.143, 30: 0.191, 39: 0.451}   # [Measured 16 Dec 2026, survival estimate]
STOCK_DAYS_BEFORE_MONSOON = 60          # 1 April to 30 May
MAX_TRUTH_ROWS = 3_000_000              # [Assumed] memory limit for one run; the sweep sizes are printed
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def run_truth(seed, mode, probs, standing, median, scale, mult):
    """One simulated year; returns (truth DataFrame, stock per day)."""
    mean = S.mean_from_median(median)
    months = S.day_months(C.SIM_START_DATE, C.SIM_DAYS)
    rates = S.arrival_rates(standing, mean, scale, months, C.SIM_MONSOON_MONTHS, mult)
    t = S.make_truth(seed, probs, standing, mean, rates, scale)
    return t, S.stock_by_day(t["appear_day"], t["repair_day"], C.SIM_DAYS)


def main():
    t_all = time.time()
    fms = pd.read_csv(C.FIX_MY_STREET, dtype=str)
    pieces = pd.read_csv(OSM_PIECES, usecols=["piece_id", "ward_no", "road_class", "length_m"])
    print(f"FMS rows {len(fms):,}; road pieces {len(pieces):,}")

    # ---- 1. Fix My Street 2022 ----
    p = S.fms_potholes(fms)
    standing = len(p)
    check(standing == FMS_POTHOLES_EXPECTED, f"FMS potholes (not Rejected/Transferred): {standing:,} (expected {FMS_POTHOLES_EXPECTED:,})")
    check(p["ward_no"].notna().all(), f"all {standing:,} FMS potholes have a ward number")
    counts = S.fms_ward_counts(fms)
    ward_km = pieces.groupby("ward_no")["length_m"].sum() / 1000.0
    check(set(counts.index) <= set(ward_km.index), f"every FMS ward has road pieces ({len(counts)} wards in FMS, {len(ward_km)} with road)")
    road_km = float(ward_km.sum())
    zero_wards = int((counts.reindex(ward_km.index).fillna(0) == 0).sum())

    # ---- 2. repair delay: model vs FMS estimate ----
    done = S.fms_done_by(fms, [14, 30, 39])      # FMS follow-up is at most 39 days (opened 10 May to 18 Jun 2022)
    for k, v in FMS_DONE_EXPECTED.items():
        check(abs(done[k] - v) <= 0.005, f"FMS repaired by {k} days: {done[k] * 100:.1f}% (earlier estimate {v * 100:.1f}%)")
    mean_c = S.mean_from_median(C.SIM_REPAIR_MEDIAN_DAYS)
    model = {k: 1.0 - float(np.exp(-k / mean_c)) for k in (14, 30, 39)}
    check(abs(model[39] - done[39]) <= 0.03, f"model repaired by 39 days {model[39] * 100:.1f}% vs FMS {done[39] * 100:.1f}% (limit 3 points; the median 45 days was chosen to match here)")
    rep = pd.DataFrame({"days": list(model), "model_done": [round(model[k], 4) for k in model], "fms_done": [round(done[k], 4) for k in model]})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    rep.to_csv(RES_DIR / "repair_vs_fms.csv", index=False)

    # ---- 3. where potholes go ----
    ward = pieces["ward_no"].to_numpy()
    length = pieces["length_m"].to_numpy()
    probs = {m: S.piece_probabilities(ward, length, m, counts) for m in ("P1", "P2")}
    for m, pr in probs.items():
        check(abs(pr.sum() - 1.0) < 1e-9 and (pr >= 0).all(), f"{m}: piece probabilities sum to 1")
    share_p1 = pd.Series(probs["P1"]).groupby(ward).sum()
    fms_share = counts.reindex(share_p1.index).fillna(0)
    fms_share = fms_share / fms_share.sum()
    check(np.allclose(share_p1.to_numpy(), fms_share.to_numpy(), atol=1e-9), "P1: ward shares equal the FMS ward shares")
    dens1 = (share_p1 * standing / ward_km.reindex(share_p1.index)).replace([np.inf], np.nan)
    dens2 = standing / road_km
    ww = pd.DataFrame({"ward_no": ward_km.index, "road_km": ward_km.round(3).to_numpy(),
                       "fms_potholes": counts.reindex(ward_km.index).fillna(0).astype(int).to_numpy(),
                       "p1_share": share_p1.reindex(ward_km.index).round(6).to_numpy(),
                       "p2_share": (ward_km / road_km).round(6).to_numpy(),
                       "p1_standing_per_km": dens1.reindex(ward_km.index).round(3).to_numpy(),
                       "p2_standing_per_km": round(dens2, 3)})
    ww.to_csv(OUT_DIR / "ward_weights.csv", index=False)
    top10_p1 = float(ww.nlargest(10, "p1_share")["p1_share"].sum())
    top10_p2 = float(ww.nlargest(10, "p2_share")["p2_share"].sum())

    # ---- 4. central run, all 25 seeds, both placements ----
    seeds = list(C.SIM_SEEDS_TUNE) + list(C.SIM_SEEDS_TEST)
    check(not set(C.SIM_SEEDS_TUNE) & set(C.SIM_SEEDS_TEST), f"{len(C.SIM_SEEDS_TUNE)} tuning seeds and {len(C.SIM_SEEDS_TEST)} test seeds do not overlap")
    months = S.day_months(C.SIM_START_DATE, C.SIM_DAYS)
    wet = np.isin(months, C.SIM_MONSOON_MONTHS)
    stocks, n_total, n_new_wet, n_new_dry, ward_hits = [], [], 0, 0, {"P1": np.zeros(len(ward_km)), "P2": np.zeros(len(ward_km))}
    ward_index = pd.Index(ward_km.index)
    for s in seeds:
        for m in ("P1", "P2"):
            t, stock = run_truth(s, m, probs[m], standing, C.SIM_REPAIR_MEDIAN_DAYS, C.SIM_ARRIVAL_SCALE, C.SIM_MONSOON_MULT)
            if m == "P2":
                stocks.append(stock)
                new = t[~t["initial"]]
                n_new_wet += int(wet[new["appear_day"].to_numpy()].sum())
                n_new_dry += int((~wet[new["appear_day"].to_numpy()]).sum())
                n_total.append(len(t))
            w_of = ward[t["piece_idx"].to_numpy()]
            ward_hits[m] += np.bincount(ward_index.get_indexer(w_of), minlength=len(ward_km))
    stocks = np.array(stocks)
    mean_before = stocks[:, 1:STOCK_DAYS_BEFORE_MONSOON + 1].mean(axis=1)
    check(abs(mean_before.mean() / standing - 1) <= 0.02, f"stock on days 1 to {STOCK_DAYS_BEFORE_MONSOON} (before the monsoon): mean {mean_before.mean():,.0f} vs {standing:,} standing (limit 2%)")
    check(np.abs(mean_before / standing - 1).max() <= 0.05, f"every seed within 5% of {standing:,} (worst {np.abs(mean_before / standing - 1).max() * 100:.1f}%)")
    ratio = (n_new_wet / wet.sum()) / (n_new_dry / (~wet).sum())
    check(abs(ratio / C.SIM_MONSOON_MULT - 1) <= 0.03, f"new potholes per day, monsoon months vs others: x{ratio:.2f} (set x{C.SIM_MONSOON_MULT:g}, limit 3%)")
    for m, ref, name in (("P1", fms_share.reindex(ward_km.index).to_numpy(), "FMS ward shares"), ("P2", (ward_km / road_km).to_numpy(), "road km shares")):
        sim_share = ward_hits[m] / ward_hits[m].sum()
        r = float(np.corrcoef(sim_share, ref)[0, 1])
        check(r >= 0.99, f"{m}: simulated ward shares vs {name}: correlation {r:.4f} (limit 0.99)")
    a, _ = run_truth(seeds[0], "P2", probs["P2"], standing, C.SIM_REPAIR_MEDIAN_DAYS, C.SIM_ARRIVAL_SCALE, C.SIM_MONSOON_MULT)
    b, _ = run_truth(seeds[0], "P2", probs["P2"], standing, C.SIM_REPAIR_MEDIAN_DAYS, C.SIM_ARRIVAL_SCALE, C.SIM_MONSOON_MULT)
    check(a.equals(b), "the same seed gives exactly the same potholes")
    mean_stock = stocks.mean(axis=0)
    pd.DataFrame({"day": np.arange(C.SIM_DAYS), "month": months, "mean_stock": mean_stock.round(1),
                  "min_stock": stocks.min(axis=0), "max_stock": stocks.max(axis=0)}).to_csv(RES_DIR / "stock_by_day_central.csv", index=False)

    # ---- 5. size of every sweep setting (seed 1, P2) ----
    rows = []
    settings = [("central", C.SIM_REPAIR_MEDIAN_DAYS, C.SIM_ARRIVAL_SCALE, C.SIM_MONSOON_MULT)]
    settings += [(f"repair median {v} d", v, C.SIM_ARRIVAL_SCALE, C.SIM_MONSOON_MULT) for v in C.SIM_REPAIR_MEDIAN_SWEEP if v != C.SIM_REPAIR_MEDIAN_DAYS]
    settings += [(f"arrival x{v:g}", C.SIM_REPAIR_MEDIAN_DAYS, v, C.SIM_MONSOON_MULT) for v in C.SIM_ARRIVAL_SWEEP if v != C.SIM_ARRIVAL_SCALE]
    settings += [(f"monsoon x{v:g}", C.SIM_REPAIR_MEDIAN_DAYS, C.SIM_ARRIVAL_SCALE, v) for v in C.SIM_MONSOON_SWEEP if v != C.SIM_MONSOON_MULT]
    for name, med, sc, mu in settings:
        t, stock = run_truth(1, "P2", probs["P2"], standing, med, sc, mu)
        rows.append(dict(setting=name, potholes_in_year=len(t), stock_day0=int(stock[0]), stock_mean=int(stock.mean()), stock_peak=int(stock.max()),
                         peak_per_km=round(stock.max() / road_km, 2), never_repaired=int((t["repair_day"] >= C.SIM_DAYS).sum())))
    sweep = pd.DataFrame(rows)
    sweep.to_csv(RES_DIR / "sweep_sizes.csv", index=False)
    check(int(sweep["potholes_in_year"].max()) <= MAX_TRUTH_ROWS, f"largest sweep setting has {int(sweep['potholes_in_year'].max()):,} potholes in a year (limit {MAX_TRUTH_ROWS:,})")

    summary = dict(script="19", fms_potholes=standing, fms_wards_with_zero=zero_wards, road_km=round(road_km, 1), standing_per_km=round(dens2, 3),
                   top10_ward_share_p1=round(top10_p1, 3), top10_ward_share_p2=round(top10_p2, 3), repair_median_days=C.SIM_REPAIR_MEDIAN_DAYS,
                   repair_mean_days=round(mean_c, 1), repair_done_model={str(k): round(v, 3) for k, v in model.items()},
                   repair_done_fms={str(k): round(v, 3) for k, v in done.items()}, arrivals_per_day_base=round(standing / mean_c, 1),
                   stock_mean_before_monsoon=round(float(mean_before.mean()), 0), potholes_in_year_central_mean=round(float(np.mean(n_total)), 0),
                   monsoon_ratio=round(float(ratio), 3), problems=problems,
                   labels="FMS counts and repair estimate Measured (survival estimate, last status date = repair date); placement, arrivals, delay, monsoon, start date Assumed")
    (RES_DIR / "summary_19.json").write_text(json.dumps(summary, indent=2))

    print("\nSUMMARY (19)  simulated potholes  [FMS counts + repair estimate Measured; model Assumed]")
    print(f"FMS potholes {standing:,} on {road_km:,.0f} road km = {dens2:.2f} per km standing; {zero_wards} of {len(ward_km)} wards have no FMS pothole (P1 puts none there)")
    print(f"top 10 wards hold {top10_p1 * 100:.0f}% of potholes under P1 and {top10_p2 * 100:.0f}% under P2 (road km)")
    print(f"repair delay: median {C.SIM_REPAIR_MEDIAN_DAYS} d (mean {mean_c:.1f} d); repaired by 14 / 30 / 39 days: model "
          + " / ".join(f"{model[k] * 100:.0f}%" for k in (14, 30, 39)) + ", FMS " + " / ".join(f"{done[k] * 100:.0f}%" for k in (14, 30, 39))
          + " (FMS cannot be followed beyond 39 days; the model is too fast at 30 days, the 90-day sweep value is closer there)")
    print(f"arrivals {standing / mean_c:.0f} per day, x{C.SIM_MONSOON_MULT:g} in June to November; stock before monsoon {mean_before.mean():,.0f}, peak {stocks.max(axis=1).mean():,.0f} (mean of seeds)")
    print("size of each sweep setting (seed 1, P2):")
    print(sweep.to_string(index=False))
    print(f"minutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

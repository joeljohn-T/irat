# ---------------------------------------------------------------------------
# IRAT major project | Phase 4 (simulator and map) | Tier 2 | script 20
#
# WHAT IT DOES
#   Builds and checks the virtual bus passes (design approved 16 Dec 2026): which road pieces a bus route
#   covers, how many passes a cell gets, and what the camera reports. Scripts 21 and 22 use the saved tables.
#   1. Route shapes (script 18) are cut into points every 12.5 m. A road piece (script 17) is "on route" when a
#      shape point lies within config.SIM_ROUTE_BUFFER_M of its midpoint (no snapping). T = trips per day type
#      (weekday / Saturday / Sunday) of the DISTINCT shapes that cover the piece. [GTFS = timetable, not real runs]
#   2. Per cell and resolution: N = trips per day type that cross the cell, Lbar = mean length of route in the cell.
#   3. GPS error: each piece gets the share of noisy positions (sd config.SIM_GPS_SD_M per axis) that stay in its
#      own cell, and the cell that takes most of the others. A detection is reported in the noisy cell.
#   4. Passes: a trip is equipped with probability SIM_EQUIPPED_SHARE (independent per trip [Assumed]); each pass
#      covering a pothole detects it with probability d (33/68 [Measured]); a pass raises a false alarm with
#      probability q = 1 - exp(-r x Lbar) (r per km, PROVISIONAL until the 06f eye check); optional repeat
#      look-alike cells. See irat/sim_passes.py for the exact rules.
#   5. Checks on real inputs, then a one-year test run on tuning seed 1.
#   Writes data/processed/sim/: piece_trips.csv.gz, cover_cells_res{8,9,10}.csv.gz, jitter_res{r}_sd{sd}.csv.gz
#   and results/phase4_20_passes/summary_20.json, passes_per_cell.csv.
#
# HOW TO RUN (laptop, D:\irat-major, inside .venv)
#   python scripts\20_sim_passes.py      (needs scripts 17, 18 and 19 run first; a few minutes)
#
# EXPECTED
#   Most bus shape points within 25 m of a road piece, a share of road km on a bus route, detections per
#   pothole pass near 0.485, false alarms per km near the set rate, passes per cell like script 18, ALL CHECKS PASSED.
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
from irat import sim_passes as P  # noqa: E402
from irat import sim_truth as S  # noqa: E402

BMTC = C.PROCESSED / "bmtc"
OSM = C.PROCESSED / "osm"
OUT_DIR = C.PROCESSED / "sim"
RES_DIR = C.RESULTS / "phase4_20_passes"
NEAR_OSM_M = 25.0                       # report: a shape point within this distance of a road piece midpoint
MIN_SHAPE_NEAR = 0.85                   # [Assumed] sanity limit for that share
MAX_F_CLIPPED = 0.40                    # [Assumed] report limit for the share of covered pieces capped at 'every crossing pass covers it'
PART_BASE = 100_000                     # shape code x PART_BASE + part number = id of one clipped piece of a shape
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def load_inputs():
    from pyproj import Transformer
    to_utm = Transformer.from_crs(4326, C.UTM_BENGALURU, always_xy=True)
    pieces = pd.read_csv(OSM / "road_pieces.csv.gz")
    trips = pd.read_csv(BMTC / "shape_trips.csv")
    pts = pd.read_csv(BMTC / "shapes_city.csv.gz", dtype={"shape_id": str})
    trips["shape_id"] = trips["shape_id"].astype(str)
    return to_utm, pieces, trips, pts


def main():
    t_all = time.time()
    from scipy.spatial import cKDTree
    to_utm, pieces, trips, pts = load_inputs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"road pieces {len(pieces):,}; shapes with trips {len(trips):,}; shape vertices {len(pts):,}")

    # ---- 1. shape points and the road-piece join ----
    pts = pts.merge(trips[["shape_id"]].reset_index().rename(columns={"index": "code"}), on="shape_id", how="inner")
    pts = pts.sort_values(["code", "part", "seq"]).reset_index(drop=True)
    vx, vy = to_utm.transform(pts["lon"].to_numpy(), pts["lat"].to_numpy())
    line_key = pts["code"].to_numpy().astype(np.int64) * PART_BASE + pts["part"].to_numpy().astype(np.int64)
    px, py, pk = P.resample_lines(vx, vy, line_key, P.SPACING_M)
    shape_code = (pk // PART_BASE).astype(np.int64)
    seg_ok = line_key[:-1] == line_key[1:]
    route_km_true = float(np.hypot(np.diff(vx), np.diff(vy))[seg_ok].sum() / 1000.0)
    ox, oy = to_utm.transform(pieces["lon"].to_numpy(), pieces["lat"].to_numpy())
    route_km = route_km_true
    print(f"{len(px):,} shape points, spaced at most {P.SPACING_M} m ({route_km:,.0f} km of route inside the wards; script 18: 135,179 km)")
    tree_osm = cKDTree(np.column_stack([ox, oy]))
    dist, _ = tree_osm.query(np.column_stack([px, py]), distance_upper_bound=NEAR_OSM_M)
    near = float(np.isfinite(dist).mean())
    check(near >= MIN_SHAPE_NEAR, f"{near * 100:.1f}% of bus route points lie within {NEAR_OSM_M:.0f} m of an OSM road piece (limit {MIN_SHAPE_NEAR * 100:.0f}%)")

    trip_arr = trips[["trips_weekday", "trips_sat", "trips_sun"]].to_numpy(float)
    t0 = time.time()
    T = P.piece_trips(px, py, shape_code, trip_arr, ox, oy, C.SIM_ROUTE_BUFFER_M)
    print(f"piece-to-route join done in {(time.time() - t0) / 60:.1f} min")
    on = T.sum(axis=1) > 0
    km_on = float(pieces.loc[on, "length_m"].sum() / 1000.0)
    km_all = float(pieces["length_m"].sum() / 1000.0)
    by_class = (pieces.assign(on=on).groupby("road_class").apply(lambda g: g.loc[g["on"], "length_m"].sum() / g["length_m"].sum(), include_groups=False))
    check(0.05 <= km_on / km_all <= 0.95, f"{km_on:,.0f} of {km_all:,.0f} road km lie within {C.SIM_ROUTE_BUFFER_M:.0f} m of a bus route ({km_on / km_all * 100:.0f}%); "
          + ", ".join(f"{k} {v * 100:.0f}%" for k, v in by_class.items()))
    pd.DataFrame({"piece_id": pieces["piece_id"], "T_wd": T[:, 0].round(1), "T_sat": T[:, 1].round(1), "T_sun": T[:, 2].round(1)}).to_csv(OUT_DIR / "piece_trips.csv.gz", index=False)

    # ---- 2 and 3. cells and GPS error per resolution ----
    covs, rows, f_clipped = {}, [], {}
    sd = C.SIM_GPS_SD_M
    for res in C.SIM_RESOLUTIONS:
        sc = pd.read_csv(BMTC / f"shape_cells_res{res}.csv.gz", dtype={"shape_id": str})
        piece_cell = pieces[f"cell_res{res}"].to_numpy(dtype=object)
        ct = P.cell_passes(sc, trips)
        ct.to_csv(OUT_DIR / f"cover_cells_res{res}.csv.gz", index=False)
        # GPS error only for covered pieces; the others never meet a bus
        idx = np.flatnonzero(on)
        t1 = time.time()
        stay_on, alt_on = P.jitter_stay(pieces["lat"].to_numpy()[idx], pieces["lon"].to_numpy()[idx], piece_cell[idx], sd, res, C.UTM_BENGALURU)
        stay = np.ones(len(pieces))
        alt = np.array([None] * len(pieces), dtype=object)
        stay[idx], alt[idx] = stay_on, alt_on
        pd.DataFrame({"piece_id": pieces["piece_id"].to_numpy()[idx], "stay": stay_on.round(4), "alt_cell": alt_on}).to_csv(OUT_DIR / f"jitter_res{res}_sd{sd:g}.csv.gz", index=False)
        cov = P.build_coverage(res, piece_cell, T, ct, stay, alt)
        covs[res] = cov
        covered = cov["f"].max(axis=1) > 0
        raw = np.where(cov["N"][:, cov["piece_cell"]].T > 0, T / np.maximum(cov["N"][:, cov["piece_cell"]].T, 1), 0.0)
        f_clipped[res] = float(((raw > 1.0).any(axis=1) & covered).sum() / max(covered.sum(), 1))
        check(f_clipped[res] <= MAX_F_CLIPPED, f"res {res}: {f_clipped[res] * 100:.1f}% of covered pieces have more covering trips than trips crossing their cell (a bus beside the cell edge); they are capped: every crossing pass covers them (limit {MAX_F_CLIPPED * 100:.0f}%)")
        route_cells = int((cov["N"].sum(axis=0) > 0).sum())
        wd = cov["N"][0][cov["N"][0] > 0]
        for sh in C.SIM_EQUIPPED_SWEEP:
            rows.append(dict(res=res, share=sh, cells_with_route=route_cells, median_passes_per_day=round(float(np.median(wd) * sh), 2),
                             share_cells_under_1_per_day=round(float((wd * sh < 1).mean()), 3)))
        print(f"res {res}: {route_cells:,} route cells; GPS sd {sd:g} m: {float((stay_on < 1).mean()) * 100:.1f}% of covered pieces can spill into a neighbour cell, "
              f"mean stay {float(stay_on.mean()):.3f}; {(time.time() - t1):.0f} s")
    pp = pd.DataFrame(rows)
    pp.to_csv(RES_DIR / "passes_per_cell.csv", index=False)
    # script 18's summary counted a shape once per ward row of a cell (232 trips per cell, median); each shape counts once here
    sc9 = pd.read_csv(BMTC / "shape_cells_res9.csv.gz", dtype={"shape_id": str}).merge(trips[["shape_id", "trips_weekday"]], on="shape_id")
    once = sc9.groupby(["shape_id", "cell"])["trips_weekday"].first().groupby("cell").sum()
    twice = sc9.groupby("cell")["trips_weekday"].sum()
    w9 = pp[(pp["res"] == 9)].set_index("share")
    check(abs(float(twice.median()) * 0.05 / 11.6 - 1) <= 0.01, f"script 18's 11.6 passes per cell per day at 5% reproduced with ward rows counted twice ({float(twice.median()) * 0.05:.2f})")
    check(abs(float(once.median()) * 0.05 / w9.loc[0.05, "median_passes_per_day"] - 1) <= 0.03, f"res 9, 5% equipped: median {w9.loc[0.05, 'median_passes_per_day']} passes per cell per weekday (each shape once; script 18's 11.6 counted a shape once per ward row)")

    # ---- 4. one-year test run: tuning seed 1, central settings, P1 and P2 ----
    fms = pd.read_csv(C.FIX_MY_STREET, dtype=str)
    counts = S.fms_ward_counts(fms)
    standing = len(S.fms_potholes(fms))
    mean = S.mean_from_median(C.SIM_REPAIR_MEDIAN_DAYS)
    months = S.day_months(C.SIM_START_DATE, C.SIM_DAYS)
    rates = S.arrival_rates(standing, mean, C.SIM_ARRIVAL_SCALE, months, C.SIM_MONSOON_MONTHS, C.SIM_MONSOON_MULT)
    cov = covs[9]
    res_info = {}
    for mode in ("P1", "P2"):
        probs = S.piece_probabilities(pieces["ward_no"].to_numpy(), pieces["length_m"].to_numpy(), mode, counts)
        truth = S.make_truth(1, probs, standing, mean, rates, C.SIM_ARRIVAL_SCALE)
        t1 = time.time()
        r = P.simulate_passes(1, truth, cov)
        secs = time.time() - t1
        dg = r["diag"]
        on_share = dg["on_route_potholes"] / dg["potholes"]
        det_rate = dg["pothole_detections"] / max(dg["pothole_passes"], 1)
        passes_total = int(r["n_pass"].sum()) - dg["spilled"]
        fa_km = dg["false_events"] / max(float((cov["Lbar_m"] / 1000.0 * r["n_pass"].sum(axis=0)).sum()), 1e-9)
        res_info[mode] = dict(on_route_share=on_share, det_rate=det_rate, fa_per_km=fa_km, seconds=secs, spilled=dg["spilled"], detections=dg["pothole_detections"])
        check(0.1 <= on_share <= 0.95, f"{mode}: {on_share * 100:.0f}% of the potholes of a year lie on a bus route")
        check(abs(det_rate / C.SIM_DETECT_PER_PASS - 1) <= 0.03, f"{mode}: detections per pothole pass {det_rate:.3f} (set {C.SIM_DETECT_PER_PASS:.3f}, limit 3%)")
        check(abs(fa_km / C.SIM_FA_PER_KM - 1) <= 0.10, f"{mode}: false alarms per route km {fa_km:.3f} (set {C.SIM_FA_PER_KM}; a little lower because q = 1 - exp(-r L) is a probability; limit 10%)")
        check((r["n_seen"] <= r["n_pass"]).all() and (r["n_seen"] <= r["n_events"]).all(), f"{mode}: seen passes never exceed passes or events")
        check(r["n_events"].sum() == dg["pothole_detections"] + dg["false_events"], f"{mode}: events = pothole detections + false events (GPS spill moves events, never creates them)")
        expect = float(sum(cov["N"][k].sum() * C.SIM_EQUIPPED_SHARE for k in P.day_types(C.SIM_START_DATE, C.SIM_DAYS)))
        check(abs(passes_total / expect - 1) <= 0.02, f"{mode}: {passes_total:,} equipped passes in the year vs {expect:,.0f} expected from trips x share")
        print(f"   {mode} one year: {len(truth):,} potholes, {dg['pothole_detections']:,} detections, {int(r['n_seen'].sum()):,} seen passes, {secs:.0f} s")

    summary = dict(script="20", route_points=len(px), route_km=round(route_km, 0), shape_points_near_osm=round(near, 3), road_km_on_route=round(km_on, 1),
                   road_km_on_route_share=round(km_on / km_all, 3), share_on_route_by_class={k: round(float(v), 3) for k, v in by_class.items()},
                   buffer_m=C.SIM_ROUTE_BUFFER_M, gps_sd_m=sd, f_clipped={str(k): round(v, 4) for k, v in f_clipped.items()},
                   test_run={m: {k: round(float(v), 4) for k, v in d.items()} for m, d in res_info.items()}, problems=problems,
                   labels="routes = timetable, not real runs; d Measured; share, buffer, GPS sd, repeat look-alikes Assumed; false alarm rate PROVISIONAL")
    (RES_DIR / "summary_20.json").write_text(json.dumps(summary, indent=2))

    print("\nSUMMARY (20)  virtual bus passes  [timetable routes; d Measured; share, buffer, GPS error Assumed; false alarm rate PROVISIONAL]")
    print(f"route points near an OSM piece (within {NEAR_OSM_M:.0f} m): {near * 100:.1f}%; road on a bus route (within {C.SIM_ROUTE_BUFFER_M:.0f} m): {km_on:,.0f} of {km_all:,.0f} km ({km_on / km_all * 100:.0f}%)")
    print("share of road on a route by class: " + ", ".join(f"{k} {v * 100:.0f}%" for k, v in by_class.items()))
    print("passes per cell per weekday (median) and share of cells under 1 per day:")
    print(pp.to_string(index=False))
    for m, d in res_info.items():
        print(f"{m} (seed 1, one year): {d['on_route_share'] * 100:.0f}% of potholes on a route, detections per pothole pass {d['det_rate']:.3f}, false alarms per km {d['fa_per_km']:.3f}, "
              f"GPS spill {d['spilled']:,} of {d['detections']:,} detections, {d['seconds']:.0f} s per year")
    print(f"minutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

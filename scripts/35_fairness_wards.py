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
from irat import fairness as F
from irat.wards import load_wards

OUT_DIR = C.FAIR_DIR
RES_DIR = C.RESULTS / "phase7_35_wards"
OSM = C.PROCESSED / "osm"
SIM = C.PROCESSED / "sim"
PIECES = OSM / "road_pieces.csv.gz"
TRIPS = SIM / "piece_trips.csv.gz"
WEIGHTS = SIM / "ward_weights.csv"
SELECTED = C.TIER4_DIR / "selected_33.csv.gz"
PREDICTIONS = C.PROCESSED / "bengaluru" / "transfer_predictions_30.csv.gz"
N_WARDS = 198
PRED_MONTHS = 24
KEPT_POTHOLES = 8422
CENTRAL_REPAIRS = {"ranked_list": 1536, "greedy_per_rupee": 2000, "OR_Tools_CP_SAT": 2000}
FMS_STANDING = 8523
ROAD_KM_TOTAL = 13126.0
COVERED_KM_RANGE = (3100.0, 3400.0)
BLOCKED_WORDS = ("phone", "mobile", "email", "staff", "contractor")
ALLOWED_BLANK = ("underreport_ratio", "repaired_share_ranked_list", "repaired_share_greedy_per_rupee", "repaired_share_OR_Tools_CP_SAT")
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


def main():
    t_all = time.time()
    needed = [C.WARD_MAP, C.WARD_NAMES, C.GRIEVANCES, C.WARD_TABLE, PIECES, TRIPS, WEIGHTS, SELECTED, PREDICTIONS]
    missing = [str(p) for p in needed if not Path(p).exists()]
    if missing:
        sys.exit("Missing input files: " + "; ".join(missing))

    wards = load_wards()
    ward_ids = wards["ward_no"].tolist()
    table = pd.read_csv(C.WARD_TABLE)
    rows = F.load_complaint_rows(C.GRIEVANCES, C.WARD_NAMES, C.COMPLAINT_YEARS)
    modes = F.mode_table(rows, C.CITIZEN_CHANNELS)
    by_year = F.complaints_by_year(rows, C.CITIZEN_CHANNELS, C.COMPLAINT_YEARS, ward_ids)
    pieces = pd.read_csv(PIECES, usecols=["piece_id", "ward_no", "road_class", "length_m"])
    trips = pd.read_csv(TRIPS)
    road = F.road_by_ward(pieces)
    bus = F.bus_by_ward(pieces, trips, C.FAIR_BUS_DAY_COLUMN)
    weights = pd.read_csv(WEIGHTS).rename(columns={"road_km": "road_km_weights"})
    sel = pd.read_csv(SELECTED)
    repairs = F.repairs_by_ward(sel, C.FAIR_SCHEDULERS, ward_ids)
    pred = pd.read_csv(PREDICTIONS)
    preds = F.predictions_by_ward(pred, C.FAIR_PRED_FIRST_MONTH)
    nb = F.ward_neighbours(wards.geometry.to_crs(C.UTM_BENGALURU), ward_ids, C.FAIR_NEIGHBOUR_GAP_M)
    degree = F.neighbour_degree(nb, ward_ids)

    t = F.assemble(table, road, bus, weights, by_year, repairs, preds)
    t["neighbours"] = degree.reindex(t["ward_no"]).to_numpy()

    print("\nCHECKS")
    check(len(t) == N_WARDS and t["ward_no"].is_unique, f"{len(t)} different wards in the Phase 7 table")
    sets = {"polygons": set(ward_ids), "ward table": set(table["ward_no"]), "road pieces": set(road["ward_no"]),
            "ward weights": set(weights["ward_no"]), "predictions": set(preds["ward_no"])}
    check(all(v == sets["polygons"] for v in sets.values()), "every source has the same 198 ward numbers")
    area_gap = float(np.max(np.abs(table.set_index("ward_no")["area_km2"] - wards.set_index("ward_no")["area_km2"]) / wards.set_index("ward_no")["area_km2"]))
    check(area_gap < 0.001, f"ward areas equal the polygons (largest relative gap {area_gap:.2e})")
    a164 = float(wards.set_index("ward_no").loc[164, "area_km2"])
    check(0.5 < a164 < 3.0, f"ward 164 area {a164:.2f} sq km, not the census file's 34,535")

    years = [f"citizen_{y}" for y in range(C.COMPLAINT_YEARS[0], C.COMPLAINT_YEARS[1] + 1)]
    check(bool((t[years].sum(axis=1) == t["complaints_2020_24"]).all()), "citizen complaints by year add up to the ward table's 2020 to 2024 count in every ward")
    check(bool((t["citizen_2022"] == t["complaints_2022"]).all()), "citizen complaints 2022 equal the ward table's in every ward")
    matched = int(rows["ward_no"].notna().sum())
    check(matched == int(table["complaints_2020_24_all_channels"].sum()) and int(modes["no_ward"].sum()) == len(rows) - matched,
          f"all-channel complaints: {matched:,} with a ward, {len(rows) - matched} without; equals the ward table")
    check(int(modes.loc[modes["citizen"], "complaints"].sum()) - int(modes.loc[modes["citizen"], "no_ward"].sum()) == int(t["complaints_2020_24"].sum()),
          "mode table: citizen channels with a ward equal the citizen complaint total")
    unused = sorted(m for m in C.CITIZEN_CHANNELS if m not in set(modes["mode"]))

    km_gap = float(np.max(np.abs(t["road_km"].to_numpy() - t["road_km_weights"].to_numpy())))
    check(km_gap < 0.01, f"road km per ward equals script 19's ward weights (largest gap {km_gap:.4f} km)")
    check(abs(t["road_km"].sum() - ROAD_KM_TOTAL) < 5, f"road km total {t['road_km'].sum():,.1f} (expected about {ROAD_KM_TOTAL:,.0f})")
    check(bool(np.allclose(t[["road_km_arterial", "road_km_sub_arterial", "road_km_other"]].sum(axis=1), t["road_km"])), "road km by class add up to road km in every ward")
    covered = float(t["bus_covered_km"].sum())
    check(COVERED_KM_RANGE[0] <= covered <= COVERED_KM_RANGE[1], f"road km on a bus route {covered:,.0f} km ({covered / t['road_km'].sum():.1%}); script 20 found 3,247 km")
    check(bool(t["bus_covered_share"].between(0, 1).all()), "bus covered share is between 0 and 1 in every ward")

    check(int(weights["fms_potholes"].sum()) == FMS_STANDING, f"Fix My Street standing potholes {int(weights['fms_potholes'].sum()):,} equal Phase 4's stock")
    check(abs(t["p1_share"].sum() - 1) < 1e-3 and abs(t["p2_share"].sum() - 1) < 1e-3, f"placement shares P1 and P2 add up to {t['p1_share'].sum():.5f} and {t['p2_share'].sum():.5f} (saved with 6 decimals)")
    check(int(t["kept_potholes_33"].sum()) == KEPT_POTHOLES, f"{int(t['kept_potholes_33'].sum()):,} potholes in Phase 6's schedules")
    got = {s: int(t[f"repaired_{s}"].sum()) for s in C.FAIR_SCHEDULERS}
    check(got == CENTRAL_REPAIRS, f"repairs per scheduler equal Phase 6's central result {got}")
    check(int(preds["pred_months"].min()) == PRED_MONTHS and int(preds["pred_months"].max()) == PRED_MONTHS, f"{PRED_MONTHS} predicted months in every ward")
    check(bool((preds["target_complaints_2023_24"] <= t.set_index("ward_no").loc[preds["ward_no"], "complaints_2020_24"].to_numpy()).all()),
          "complaints in the 2023 to 2024 target never exceed the 2020 to 2024 count")

    sym = set(map(tuple, nb.to_numpy())) == set(map(tuple, nb[["neighbour_no", "ward_no"]].to_numpy()))
    check(sym, "ward neighbour list is symmetric")
    islands = int((degree == 0).sum())
    check(islands == 0, f"{islands} wards with no neighbour (mean {degree.mean():.1f}, range {int(degree.min())} to {int(degree.max())})")

    blank = [c for c in t.columns if t[c].isna().any() and c not in ALLOWED_BLANK]
    check(not blank, "no blank cells outside the four ratio columns" + (f" (blank: {blank})" if blank else ""))
    bad = [c for c in t.columns if any(w in c.lower() for w in BLOCKED_WORDS)]
    check(not bad, "no column holds a name, phone number or e-mail" + (f" ({bad})" if bad else ""))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT_DIR / "wards_35.csv", index=False)
    nb.to_csv(OUT_DIR / "neighbours_35.csv", index=False)
    modes.to_csv(RES_DIR / "modes_35.csv", index=False)

    blanks = {c: int(t[c].isna().sum()) for c in ALLOWED_BLANK}
    summary = dict(
        script="35", wards=len(t), columns=list(t.columns), complaint_rows=len(rows), complaint_rows_without_ward=int(len(rows) - matched),
        citizen_complaints_2020_24=int(t["complaints_2020_24"].sum()), road_km=round(float(t["road_km"].sum()), 1),
        bus_covered_km=round(covered, 1), bus_covered_share=round(covered / float(t["road_km"].sum()), 4),
        kept_potholes_33=int(t["kept_potholes_33"].sum()), repaired=got, blank_cells=blanks,
        wards_without_fms_potholes=int((t["fms_potholes"] == 0).sum()), wards_without_kept_potholes=int((t["kept_potholes_33"] == 0).sum()),
        neighbour_pairs=int(len(nb)), wards_without_neighbour=islands,
        sha256={p.name: sha256(p) for p in (C.WARD_TABLE, PIECES, TRIPS, WEIGHTS, SELECTED, PREDICTIONS, C.GRIEVANCES)},
        problems=problems,
        labels="counts, road km, census traits Measured; bus coverage Measured geometry of a timetable; Phase 6 repairs Simulated; predictions Measured model output")
    (RES_DIR / "summary_35.json").write_text(json.dumps(summary, indent=2))

    print("\nSUMMARY (35)  Phase 7 ward table  [Measured: census, complaints, road km, bus geometry; Simulated: Phase 6 repairs]")
    print(f"wards {len(t)}; columns {len(t.columns)}; saved {(OUT_DIR / 'wards_35.csv').relative_to(C.ROOT)}")
    print(f"complaint rows 2020 to 2024: {len(rows):,} ({len(rows) - matched} without a ward); citizen channels with a ward: {int(t['complaints_2020_24'].sum()):,}")
    print("complaint channels (count, no ward, used as citizen):")
    for r in modes.itertuples():
        print(f"  {r.mode:<28}{r.complaints:>8,}{r.no_ward:>6}   {'citizen' if r.citizen else '-'}")
    print("citizen channels in config with no pothole complaint 2020 to 2024: " + (", ".join(unused) if unused else "none"))
    print(f"road km {t['road_km'].sum():,.1f}: arterial {t['road_km_arterial'].sum():,.1f}, sub-arterial {t['road_km_sub_arterial'].sum():,.1f}, other {t['road_km_other'].sum():,.1f}")
    print(f"road km within {C.SIM_ROUTE_BUFFER_M:.0f} m of a bus route {covered:,.0f} ({covered / t['road_km'].sum():.1%}); per ward: min {t['bus_covered_share'].min():.1%}, median {t['bus_covered_share'].median():.1%}, max {t['bus_covered_share'].max():.1%}")
    print(f"wards with no bus route on any road: {int((t['bus_covered_km'] == 0).sum())}; wards under 5% covered: {int((t['bus_covered_share'] < 0.05).sum())}")
    print(f"Fix My Street potholes {int(t['fms_potholes'].sum()):,} (wards with none: {summary['wards_without_fms_potholes']}); Phase 6 potholes {int(t['kept_potholes_33'].sum()):,} (wards with none: {summary['wards_without_kept_potholes']})")
    print("repairs at the central setting: " + ", ".join(f"{k} {v:,}" for k, v in got.items()) + f"; wards with no repair: " + ", ".join(f"{k} {int((t[f'repaired_{k}'] == 0).sum())}" for k in C.FAIR_SCHEDULERS))
    print(f"predictions: {int(preds['pred_months'].iloc[0])} months from {C.FAIR_PRED_FIRST_MONTH}; Chicago count distinct values {t['pred_chicago_count'].nunique()}, Chicago score distinct {t['pred_chicago_score'].nunique()}, share of wards with score above 0.99 {float((t['pred_chicago_score'] > 0.99).mean()):.0%}")
    print(f"under-reporting ratio (citizen complaints 2022 per Fix My Street pothole): blank in {int(t['underreport_ratio'].isna().sum())} wards; median {t['underreport_ratio'].median():.2f}")
    print(f"ward neighbours: {len(nb)} pairs, mean {degree.mean():.1f} per ward, fewest {int(degree.min())}, most {int(degree.max())}")
    spread_cols = ["population", "density_per_km2", "sc_st_share", "literate_share", "complaints_per_1000", "complaints_per_road_km", "road_km", "bus_covered_share", "underreport_ratio"]
    print("\nspread across wards (min, 10%, median, 90%, max):")
    print(t[spread_cols].quantile([0, 0.1, 0.5, 0.9, 1]).round(3).to_string())
    print(f"\nminutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

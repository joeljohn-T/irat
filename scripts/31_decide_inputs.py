# ---------------------------------------------------------------------------
# IRAT major project | Phase 6 (Decide) | Tier 4 | script 31
#
# WHAT IT DOES
#   Builds the per-pothole table that every Phase 6 ranking and schedule uses
#   (design decided 17 Dec 2026, docs/phase6-design.md sections 2 and 3).
#   1. Reads data/raw/fix_my_street_clean_v2.csv (the cleaned file; the original
#      KML with names and phone numbers is never read) and keeps the Pothole jobs:
#      drops Rejected and Transferred records, exact duplicate rows, records with
#      no cost or no area, and records whose repair class is not one of the four
#      known classes (up to 40, 75, 100, 150 mm). Every step prints its count.
#   2. Ward number by coordinates (point in the 198-ward map), never by ward name.
#   3. Severity S from the repair class (config.TIER4_SEVERITY_VALUE).
#   4. Traffic T from BBMP's own road type in the record (Arterial, Sub-Arterial,
#      Others). The nearest OSM road piece (script 17) is a check: how often it
#      gives the same class, and how far away it is. The 8 records with no BBMP
#      road type take the OSM class.
#   5. Flags repair costs above the 99th percentile (kept in the file; the central
#      run leaves them out) and potholes farther than 30 m from any OSM piece.
#   6. Draws the detection confidence C: 20 draws (config.CONF_SEEDS), each pothole
#      gets one value from the best box confidence of the tracks that matched a sure
#      pothole in script 06 run 2. C is random with respect to S by construction.
#   Writes in data/processed/decide/:
#        potholes_31.csv.gz   one row per kept pothole (no names, no phone numbers)
#   and in results/phase6_31_inputs/: summary_31.json, steps_31.csv,
#        road_class_agreement_31.csv.
#   NOT in this script: the crash data and the harm score input R (script 31b, after
#   the Traffic Police files are downloaded; see setup steps given with this script).
#
# HOW TO RUN (laptop, D:\irat-major, inside .venv)
#   python scripts\31_decide_inputs.py
#   Needs no internet. About 30 seconds. Needs script 17's saved roads and script
#   06 run 2's tracks_06.csv.
#
# EXPECTED [Measured in a first check on the same files]
#   8,526 Pothole records; 8,523 after dropping Rejected (the same stock as the
#   Phase 4 simulator); repair classes 4,395 / 2,482 / 799 / 850; then ALL CHECKS PASSED.
#
# PASTE BACK
#   Everything from "SUMMARY" to the end.
# ---------------------------------------------------------------------------
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C  # noqa: E402

OUT_DIR = C.TIER4_DIR
RES_DIR = C.RESULTS / "phase6_31_inputs"
PIECES = C.PROCESSED / "osm" / "road_pieces.csv.gz"

FMS_COLUMNS = ["Latitude", "Longitude", "Length__in", "Width__in", "Area__in_s", "Total_Esti", "Open_Date", "Status_Upd",
               "commentdat", "Zone", "Ward_Name", "Is_Road_In", "Status", "Type_of_Ro", "Type_of_Wo", "Filling_Ty", "Is_Work_Or"]
PERSONAL = re.compile(r"phone|mobile|email|e-mail|reporter|contact|user|person", re.I)    # no such column may be read or written
DROP_STATUS = ("Rejected", "Transferred")
EXPECTED_POTHOLE_ROWS = 8526            # [Measured, context file section 6]
EXPECTED_NOT_REJECTED = 8523            # [Measured] the Phase 4 simulator's standing stock (script 19)
EXPECTED_CLASS_COUNTS = {40: 4395, 75: 2482, 100: 799, 150: 850}   # [Measured, context file section 6]
MAX_DROP_SHARE = 0.02                   # [Assumed] sanity limit: cleaning may drop at most this share of the 8,523
MAX_OUTSIDE_SHARE = 0.01                # [Assumed] sanity limit: records outside every ward
MIN_LABEL_AGREE = 0.90                  # [Assumed] sanity limit: ward by coordinates vs the number in the record's own ward label
MAX_SNAP_FAR_SHARE = 0.05               # design section 3: the run fails its check above this share
MIN_POOL = 30                           # [Assumed] smallest pool of tracks to draw C from
MAX_CONF_S_CORR = 0.05                  # [Assumed] C must not track S: |correlation| of every draw with S below this
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


# ---------------- pure functions (tested in tests/test_decide_inputs.py) ----------------
def depth_class_mm(text):
    """Depth in mm the repair is made for, from the Fix My Street repair text ("... depth upto 75mm"); None if absent."""
    if not isinstance(text, str):
        return None
    m = re.search(r"depth\s*up\s*to\s*(\d+)\s*mm", text, flags=re.I)
    return int(m.group(1)) if m else None


def personal_columns(columns):
    """Columns whose name looks personal (phone, mobile, email, reporter, contact, user, person)."""
    return [c for c in columns if PERSONAL.search(str(c))]


def clean_fms(d):
    """Pothole jobs from the cleaned Fix My Street table. Returns (table, steps) with steps = [(label, rows left)].
    The table keeps the file's row number (fms_row), the repair depth class and the BBMP road class."""
    steps = [("rows in file", len(d))]
    raw_cols = list(d.columns)
    d = d.copy()
    d.insert(0, "fms_row", np.arange(len(d)))
    p = d[d["Type_of_Wo"] == "Pothole"]
    steps.append(("Type_of_Wo = Pothole", len(p)))
    p = p[~p["Status"].isin(DROP_STATUS)]
    steps.append(("not Rejected or Transferred", len(p)))
    p = p[~p.duplicated(subset=raw_cols, keep="first")]
    steps.append(("not an exact duplicate row", len(p)))
    p = p[(p["Total_Esti"] > 0) & (p["Area__in_s"] > 0)]            # NaN compares False, so missing values drop too
    steps.append(("cost and area above zero", len(p)))
    p = p[np.isfinite(p["Latitude"].astype(float)) & np.isfinite(p["Longitude"].astype(float))]
    steps.append(("coordinates present", len(p)))
    p = p.copy()
    p["repair_mm"] = p["Filling_Ty"].map(depth_class_mm)
    p = p[p["repair_mm"].isin(list(C.TIER4_SEVERITY_VALUE))]
    steps.append(("repair class is 40, 75, 100 or 150 mm", len(p)))
    p["repair_mm"] = p["repair_mm"].astype(int)
    return p.reset_index(drop=True), steps


def nearest_piece(lat, lon, pieces):
    """Distance in metres to the nearest road piece midpoint (UTM 43N) and that piece's road class and ward."""
    from pyproj import Transformer
    from scipy.spatial import cKDTree
    if len(pieces) == 0:
        raise ValueError("no road pieces")
    tr = Transformer.from_crs(4326, C.UTM_BENGALURU, always_xy=True)
    px, py = tr.transform(pieces["lon"].to_numpy(float), pieces["lat"].to_numpy(float))
    qx, qy = tr.transform(np.asarray(lon, float), np.asarray(lat, float))
    dist, i = cKDTree(np.column_stack([px, py])).query(np.column_stack([qx, qy]))
    return dist, pieces["road_class"].to_numpy()[i], pieces["ward_no"].to_numpy()[i]


def share_equal(a, b):
    """(share of positions where a == b, number compared) over positions where both are known. NaN share if none."""
    a, b = pd.Series(list(a), dtype=object), pd.Series(list(b), dtype=object)
    m = a.notna() & b.notna()
    n = int(m.sum())
    return (float((a[m] == b[m]).mean()) if n else float("nan")), n


def cost_outlier_flag(cost, pctl):
    """True where cost is above the pctl-th percentile of cost (strictly above, so ties at the cut are kept)."""
    c = np.asarray(cost, float)
    if len(c) == 0:
        return np.zeros(0, bool), float("nan")
    cut = float(np.percentile(c, pctl))
    return c > cut, cut


def draw_conf(pool, n, seeds):
    """One confidence value per pothole for each seed: n values drawn with replacement from the pool.
    Same seed, same values; independent of everything else in the table."""
    pool = np.asarray(pool, float)
    if pool.size == 0:
        raise ValueError("empty confidence pool")
    return pd.DataFrame({f"conf_s{s:02d}": np.random.default_rng(s).choice(pool, size=n, replace=True) for s in seeds})


def conf_pool(tracks, kind="sure"):
    """Best box confidence of the tracks of one kind (sure = matched a sure labelled pothole; all = every track)."""
    t = tracks if kind == "all" else tracks[tracks["kind"] == kind]
    return t["max_conf"].dropna().to_numpy(float)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------- main ----------------
def main():
    t_all = time.time()
    import geopandas as gpd
    from irat.geo import assign_wards
    from irat.wards import load_wards

    check(C.FIX_MY_STREET.suffix == ".csv" and "clean" in C.FIX_MY_STREET.name,
          f"input is the cleaned file {C.FIX_MY_STREET.name} (the KML is never read)")
    d = pd.read_csv(C.FIX_MY_STREET, low_memory=False)
    check(not personal_columns(d.columns), f"no personal column in the input (columns: {len(d.columns)})")
    check(set(d.columns) == set(FMS_COLUMNS), f"input has exactly the 17 expected columns (extra {sorted(set(d.columns) - set(FMS_COLUMNS))}, missing {sorted(set(FMS_COLUMNS) - set(d.columns))})")

    raw_pot = d[d["Type_of_Wo"] == "Pothole"]
    check(len(raw_pot) == EXPECTED_POTHOLE_ROWS, f"{len(raw_pot):,} Pothole records (context file: {EXPECTED_POTHOLE_ROWS:,})")
    cls_counts = raw_pot["Filling_Ty"].map(depth_class_mm).value_counts().to_dict()
    check({int(k): int(v) for k, v in cls_counts.items()} == EXPECTED_CLASS_COUNTS,
          f"repair classes {dict(sorted((int(k), int(v)) for k, v in cls_counts.items()))} equal the context file's {EXPECTED_CLASS_COUNTS}")

    p, steps = clean_fms(d)
    for label, n in steps:
        print(f"         step: {label:<40} {n:>7,}")
    st = dict(steps)
    check(st["not Rejected or Transferred"] == EXPECTED_NOT_REJECTED,
          f"{st['not Rejected or Transferred']:,} left after Rejected and Transferred: equals the Phase 4 simulator's stock ({EXPECTED_NOT_REJECTED:,})")
    dropped = 1 - len(p) / st["not Rejected or Transferred"]
    check(dropped <= MAX_DROP_SHARE, f"{dropped * 100:.2f}% of the {st['not Rejected or Transferred']:,} dropped by cleaning (limit {MAX_DROP_SHARE * 100:.0f}%)")

    # ward by coordinates
    wards = load_wards()
    wards_ll = gpd.GeoDataFrame(wards[["ward_no", "geometry"]], crs=4326)
    p["ward_no"] = assign_wards(p["Latitude"].to_numpy(float), p["Longitude"].to_numpy(float), wards_ll)
    outside = int((p["ward_no"] < 0).sum())
    check(outside / len(p) <= MAX_OUTSIDE_SHARE, f"{outside} records lie outside every ward and are dropped ({outside / len(p) * 100:.2f}%, limit {MAX_OUTSIDE_SHARE * 100:.0f}%)")
    label_no = pd.to_numeric(p["Ward_Name"].str.extract(r"\((\d+)\)")[0], errors="coerce")
    agree, n_lab = share_equal(label_no.where(label_no.notna(), None), p["ward_no"].where(p["ward_no"] >= 0, None))
    check(agree >= MIN_LABEL_AGREE, f"ward by coordinates equals the ward number in the record's own label for {agree * 100:.1f}% of {n_lab:,} records (limit {MIN_LABEL_AGREE * 100:.0f}%)")
    p = p[p["ward_no"] >= 0].reset_index(drop=True)
    steps.append(("inside the 198 wards", len(p)))
    print(f"         step: {'inside the 198 wards':<40} {len(p):>7,}")

    # road class: BBMP's own label, OSM as check and fallback
    pieces = pd.read_csv(PIECES, usecols=["lat", "lon", "ward_no", "road_class"])
    dist, osm_cls, osm_ward = nearest_piece(p["Latitude"], p["Longitude"], pieces)
    p["road_class_fms"] = p["Type_of_Ro"].map(C.FMS_ROAD_CLASS)
    p["road_class_osm"] = osm_cls
    p["snap_dist_m"] = np.round(dist, 1)
    p["snap_far"] = dist > C.TIER4_SNAP_MAX_M
    unknown_label = sorted(set(p["Type_of_Ro"].dropna()) - set(C.FMS_ROAD_CLASS))
    check(not unknown_label, f"every BBMP road type is one of {sorted(C.FMS_ROAD_CLASS)} (others found: {unknown_label})")
    agree_rc, n_rc = share_equal(p["road_class_fms"], p["road_class_osm"])
    p["road_class"] = p["road_class_fms"].fillna(p["road_class_osm"])
    p["road_source"] = np.where(p["road_class_fms"].notna(), "BBMP label", "OSM nearest")
    n_fallback = int((p["road_source"] == "OSM nearest").sum())
    far_share = float(p["snap_far"].mean())
    check(far_share <= MAX_SNAP_FAR_SHARE, f"{far_share * 100:.1f}% of potholes are over {C.TIER4_SNAP_MAX_M:.0f} m from the nearest OSM piece (limit {MAX_SNAP_FAR_SHARE * 100:.0f}%)")
    check(p["road_class"].notna().all(), f"every pothole has a road class ({n_fallback} from the OSM fallback)")
    ct = pd.crosstab(p["road_class_fms"].fillna("(none)"), p["road_class_osm"])
    ct.index.name = "bbmp_label"

    # severity, traffic, outliers
    p["S"] = p["repair_mm"].map(C.TIER4_SEVERITY_VALUE)
    p["T"] = p["road_class"].map(C.TIER4_ROAD_VALUE)
    p["cost_rs"] = p["Total_Esti"].round(2)
    p["area"] = p["Area__in_s"]
    flag, cut = cost_outlier_flag(p["cost_rs"], C.TIER4_COST_PCTL)
    p["cost_outlier"] = flag
    check(p["S"].notna().all() and p["T"].notna().all(), "S and T are set for every pothole")

    # confidence draws
    tracks = pd.read_csv(C.TIER4_TRACKS)
    pool = conf_pool(tracks, "sure")
    pool_all = conf_pool(tracks, "all")
    check(len(pool) >= MIN_POOL and pool.min() >= C.YOLO_CONF - 1e-9 and pool.max() <= 1.0,
          f"confidence pool: {len(pool)} tracks that matched a sure pothole, values {pool.min():.3f} to {pool.max():.3f} (all tracks: {len(pool_all)})")
    draws = draw_conf(pool, len(p), C.CONF_SEEDS)
    check(draws.equals(draw_conf(pool, len(p), C.CONF_SEEDS)), f"{len(C.CONF_SEEDS)} confidence draws repeat exactly with the same seeds")
    corr = float(max(abs(np.corrcoef(draws[c], p["S"])[0, 1]) for c in draws))
    check(corr < MAX_CONF_S_CORR, f"largest |correlation| between a confidence draw and S is {corr:.3f} (limit {MAX_CONF_S_CORR})")
    out = pd.concat([p.reset_index(drop=True), draws], axis=1)

    cols = (["fms_row", "Latitude", "Longitude", "ward_no", "Zone", "Status", "repair_mm", "S", "road_class", "road_source", "T",
             "road_class_osm", "snap_dist_m", "snap_far", "cost_rs", "area", "cost_outlier"] + list(draws.columns))
    out = out[cols].rename(columns={"Latitude": "lat", "Longitude": "lon", "Zone": "zone", "Status": "fms_status"})
    check(not personal_columns(out.columns), "no personal column is written")
    check(out["fms_row"].is_unique, f"fms_row is unique over {len(out):,} potholes")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_DIR / "potholes_31.csv.gz", index=False)
    pd.DataFrame(steps, columns=["step", "rows"]).to_csv(RES_DIR / "steps_31.csv", index=False)
    ct.to_csv(RES_DIR / "road_class_agreement_31.csv")

    per_ward = out.groupby("ward_no").size()
    summary = dict(
        script="31", rows_in_file=len(d), steps={k: int(v) for k, v in steps}, potholes_kept=len(out), wards_with_potholes=int(per_ward.size),
        potholes_per_ward_median=float(per_ward.median()), potholes_per_ward_max=int(per_ward.max()),
        repair_mm_counts={int(k): int(v) for k, v in out["repair_mm"].value_counts().sort_index().items()},
        road_class_counts={k: int(v) for k, v in out["road_class"].value_counts().items()}, road_class_from_osm_fallback=n_fallback,
        bbmp_vs_osm_road_class_agree=round(agree_rc, 4), bbmp_vs_osm_compared=n_rc, ward_label_agree=round(agree, 4),
        snap_far_share=round(far_share, 4), snap_dist_median_m=round(float(np.median(out["snap_dist_m"])), 1),
        cost_median_rs=round(float(out["cost_rs"].median()), 1), cost_cut_rs=round(cut, 1), cost_outliers=int(out["cost_outlier"].sum()),
        cost_total_rs=round(float(out["cost_rs"].sum()), 0), cost_total_without_outliers_rs=round(float(out.loc[~out["cost_outlier"], "cost_rs"].sum()), 0),
        conf_pool_sure=len(pool), conf_pool_all=len(pool_all), conf_pool_sure_mean=round(float(pool.mean()), 4),
        conf_pool_all_mean=round(float(pool_all.mean()), 4), conf_s_corr_max=round(corr, 4),
        sha256=dict(fms=sha256(C.FIX_MY_STREET), pieces=sha256(PIECES), tracks=sha256(C.TIER4_TRACKS)), problems=problems,
        labels="FMS counts, classes, costs, road labels Measured (BBMP staff records); S and T values Assumed; C Simulated (drawn from real track scores)")
    (RES_DIR / "summary_31.json").write_text(json.dumps(summary, indent=2))

    print("\nSUMMARY (31)  Phase 6 inputs  [Measured: counts, classes, costs; Assumed: S and T values; Simulated: C]")
    print(f"potholes kept {len(out):,} in {per_ward.size} wards (per ward: median {per_ward.median():.0f}, max {per_ward.max()})")
    print("repair class mm: " + ", ".join(f"{k} {v:,}" for k, v in sorted(summary["repair_mm_counts"].items())))
    print("road class: " + ", ".join(f"{k} {v:,}" for k, v in summary["road_class_counts"].items()) + f" ({n_fallback} from OSM)")
    print(f"BBMP road type vs nearest OSM piece class: same for {agree_rc * 100:.1f}% of {n_rc:,}; median distance to the piece {summary['snap_dist_median_m']} m; over {C.TIER4_SNAP_MAX_M:.0f} m: {far_share * 100:.1f}%")
    print(crosstab_text(ct))
    print(f"cost: median Rs {summary['cost_median_rs']:,.0f}; total Rs {summary['cost_total_rs']:,.0f}; above the {C.TIER4_COST_PCTL}th percentile (Rs {cut:,.0f}): {summary['cost_outliers']} potholes")
    print(f"confidence pool: {len(pool)} sure tracks, mean {pool.mean():.3f} (all {len(pool_all)} tracks, mean {pool_all.mean():.3f}); largest |corr(C, S)| {corr:.3f}")
    print(f"minutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


def crosstab_text(ct):
    """Small cross table as text: rows = BBMP label, columns = OSM nearest class."""
    cols = list(ct.columns)
    lines = ["BBMP label (rows) vs OSM class (columns):   " + "  ".join(f"{c:>12}" for c in cols)]
    for idx, row in ct.iterrows():
        lines.append(f"  {idx:<18}                      " + "  ".join(f"{int(row[c]):>12,}" for c in cols))
    return "\n".join(lines)


if __name__ == "__main__":
    main()

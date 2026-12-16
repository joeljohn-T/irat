# ---------------------------------------------------------------------------
# IRAT major project | Phase 4 (simulator and map) | Tier 2 | script 18
#
# WHAT IT DOES
#   Prepares the real BMTC bus routes for the simulator (design approved 16 Dec 2026).
#   1. Gets the BMTC GTFS zip (Vonter/bmtc-gtfs, ODbL 1.0) once, saves it to
#      data/raw/bmtc_gtfs.zip and checks its SHA256 against config.BMTC_GTFS_SHA256.
#      A saved copy is never downloaded again.
#   2. Trips per day for every route shape from trips.txt + calendar.txt
#      [Measured: timetable, not real runs]: weekday = mean of Monday to Friday,
#      Saturday, Sunday. stop_times.txt is not needed and not read.
#   3. Clips every shape to the 198-ward outline (shapes reach far beyond the city),
#      cuts the clipped lines into pieces of config.SIM_STEP_M and puts each piece
#      at its midpoint into an H3 cell (resolutions 8, 9, 10) and a ward number.
#   4. Writes, in data/processed/bmtc/:
#        shape_trips.csv          one row per shape: trips per day, km total, km in city
#        shape_cells_res{8,9,10}.csv.gz   shape, cell, ward_no, length_m
#                                 (length_m = how far one pass runs inside that cell: the L in
#                                  q = 1 - exp(-r x L) of script 16)
#        shapes_city.csv.gz       the clipped lines as points (script 19 matches potholes to them)
#      and a summary in results/phase4_18_bmtc/.
#   No pothole, no detector and no fake number is used here.
#
# HOW TO RUN (laptop, D:\irat-major, inside .venv)
#   pip install h3 pyproj        (once; h3 and pyproj are new for this project)
#   python scripts\18_bmtc_routes.py
#   Needs internet the first time only (90 MB download) and about 6 min.
#
# EXPECTED
#   8,657 shapes, 67,343 trips (about 62,800 on a weekday), every trip's shape found,
#   shape_dist_traveled equal to the computed length within 1%, cell lengths adding
#   up to the clipped length, under 0.5% of pieces outside every ward, then
#   ALL CHECKS PASSED.
#
# PASTE BACK
#   Everything from "SUMMARY" to the end.
# ---------------------------------------------------------------------------
import hashlib
import json
import math
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C  # noqa: E402
from irat.geo import assign_wards, haversine_path_m, hex_cells, n_pieces, piece_positions  # noqa: E402,F401

OUT_DIR = C.PROCESSED / "bmtc"
RES_DIR = C.RESULTS / "phase4_18_bmtc"
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MIN_SHARE_IN_CITY, MAX_SHARE_IN_CITY = 0.10, 0.95       # [Assumed] sanity limits for km in city / km total
MAX_UNMATCHED_WARD = 0.005                              # share of pieces outside every ward
DIST_TOL = 0.01                                         # file length vs computed length
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


# ---------------- pure functions (tested in tests/test_bmtc_routes.py) ----------------
def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def trips_per_shape(trips, calendar):
    """trips: DataFrame(shape_id, service_id); calendar: DataFrame(service_id, monday..sunday = 0/1).
    One row per shape: trips_weekday (mean of Monday to Friday), trips_sat, trips_sun, trips_listed.
    A trip whose service_id is not in the calendar is an error (it would silently run on no day)."""
    cal = calendar[["service_id"] + DAYS]
    m = trips[["shape_id", "service_id"]].merge(cal, on="service_id", how="left")
    if m[DAYS].isna().any().any():
        raise ValueError("a trip has a service_id that is not in calendar.txt")
    g = m.groupby("shape_id")[DAYS].sum()
    return pd.DataFrame({"trips_weekday": g[DAYS[:5]].mean(axis=1), "trips_sat": g["saturday"],
                         "trips_sun": g["sunday"], "trips_listed": m.groupby("shape_id").size()})


def cell_lengths(shape_ids, cells, wards, lengths):
    """Sum of piece lengths per (shape, cell, ward)."""
    d = pd.DataFrame({"shape_id": shape_ids, "cell": cells, "ward_no": wards, "length_m": lengths})
    return d.groupby(["shape_id", "cell", "ward_no"], as_index=False, dropna=False)["length_m"].sum()


# ---------------- files ----------------
def get_zip():
    """Saved copy of the GTFS zip; downloaded once if missing. Returns (path, how)."""
    p = C.BMTC_GTFS_ZIP
    how = "saved copy"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {C.BMTC_GTFS_URL} ...")
        t = time.time()
        urllib.request.urlretrieve(C.BMTC_GTFS_URL, p)
        how = f"downloaded in {time.time() - t:.0f} s"
    return p, how


def city_outline_utm():
    import geopandas as gpd
    from irat.wards import load_wards
    wards = load_wards()
    w = gpd.GeoDataFrame(wards[["ward_no", "geometry"]], crs=4326)
    return w, w.to_crs(C.UTM_BENGALURU).geometry.union_all()


def main():
    t_all = time.time()
    import geopandas as gpd
    import shapely
    from pyproj import Transformer

    # ---- 1. zip
    zpath, how = get_zip()
    sha = sha256_file(zpath)
    check(sha == C.BMTC_GTFS_SHA256,
          f"GTFS zip ({how}, {zpath.stat().st_size / 1e6:.0f} MB) SHA256 {'matches' if sha == C.BMTC_GTFS_SHA256 else sha}")
    if sha != C.BMTC_GTFS_SHA256:
        print("The feed is not the one this study was designed on. Do not go on: check the feed "
              "first, then decide whether to re-pin it.")
        return
    with zipfile.ZipFile(zpath) as z:
        feed = pd.read_csv(z.open("feed_info.txt"), dtype=str).iloc[0]
        trips = pd.read_csv(z.open("trips.txt"), usecols=["route_id", "service_id", "trip_id", "shape_id"], dtype=str)
        cal = pd.read_csv(z.open("calendar.txt"))
        shp = pd.read_csv(z.open("shapes.txt"), dtype={"shape_id": str})
    print(f"feed_version {feed['feed_version']}, valid {feed['feed_start_date']} to {feed['feed_end_date']}")

    # ---- 2. trips per shape
    check(trips["trip_id"].is_unique, f"{len(trips):,} trips, trip_id unique")
    missing = set(trips["shape_id"]) - set(shp["shape_id"])
    check(not missing, f"every trip's shape is in shapes.txt ({trips['shape_id'].nunique():,} shapes, {len(missing)} missing)")
    tp = trips_per_shape(trips, cal)
    route = trips.groupby("shape_id")["route_id"].agg(route_id="first", n_routes="nunique")
    shp = shp.sort_values(["shape_id", "shape_pt_sequence"]).reset_index(drop=True)
    check(not shp.duplicated(["shape_id", "shape_pt_sequence"]).any(), f"{len(shp):,} shape points, no repeated sequence number")

    # ---- shape_dist_traveled against the computed length (200 shapes, fixed seed)
    ids = shp["shape_id"].drop_duplicates().to_numpy()
    pick = np.random.default_rng(42).choice(ids, size=min(200, len(ids)), replace=False)
    sub = shp[shp["shape_id"].isin(pick)]
    worst = 0.0
    for sid, g in sub.groupby("shape_id"):
        calc = haversine_path_m(g["shape_pt_lat"], g["shape_pt_lon"])
        if calc > 0:
            worst = max(worst, abs(g["shape_dist_traveled"].max() - calc) / calc)
    check(worst <= DIST_TOL, f"shape_dist_traveled vs computed length: largest difference {worst * 100:.2f}% over {len(pick)} shapes "
                              f"(limit {DIST_TOL * 100:.0f}%)")

    # ---- 3. clip to the city, cut into pieces, cells and wards
    wards_ll, city = city_outline_utm()
    to_utm = Transformer.from_crs(4326, C.UTM_BENGALURU, always_xy=True)
    to_ll = Transformer.from_crs(C.UTM_BENGALURU, 4326, always_xy=True)
    codes, uniq = pd.factorize(shp["shape_id"])
    x, y = to_utm.transform(shp["shape_pt_lon"].to_numpy(), shp["shape_pt_lat"].to_numpy())
    npts = np.bincount(codes)
    ok_shape = npts >= 2
    keep = ok_shape[codes]
    lines = shapely.linestrings(np.column_stack([x[keep], y[keep]]), indices=codes[keep])
    line_ids = np.array(uniq)[np.unique(codes[keep])]
    check(len(lines) == len(line_ids), f"{len(lines):,} route lines built ({int((~ok_shape).sum())} shapes with fewer than 2 points left out)")
    km_total = shapely.length(lines) / 1000.0
    clipped = shapely.intersection(lines, city)
    parts, which = shapely.get_parts(clipped, return_index=True)
    is_line = shapely.get_type_id(parts) == 1                     # 1 = LineString (drops stray points)
    parts, which = parts[is_line], which[is_line]
    plen = shapely.length(parts)
    ok = plen > 0
    parts, which, plen = parts[ok], which[ok], plen[ok]
    km_city = np.bincount(which, weights=plen, minlength=len(lines)) / 1000.0
    share = km_city.sum() / km_total.sum()
    check(MIN_SHARE_IN_CITY <= share <= MAX_SHARE_IN_CITY,
          f"{km_city.sum():,.0f} of {km_total.sum():,.0f} route km lie inside the 198 wards ({share * 100:.0f}%)")

    li, along, seg = piece_positions(plen, C.SIM_STEP_M)
    mids = shapely.line_interpolate_point(parts[li], along)
    mx, my = shapely.get_coordinates(mids).T
    lon, lat = to_ll.transform(mx, my)
    piece_shape = line_ids[which[li]]
    print(f"{len(lat):,} pieces of about {C.SIM_STEP_M:.0f} m; adding cells and wards ...")
    ward = assign_wards(lat, lon, wards_ll)
    unmatched = float((ward < 0).mean())
    check(unmatched <= MAX_UNMATCHED_WARD, f"{unmatched * 100:.2f}% of pieces are outside every ward (limit {MAX_UNMATCHED_WARD * 100:.1f}%)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    tables = {}
    for res in C.SIM_RESOLUTIONS:
        cells = hex_cells(lat, lon, res)
        t = cell_lengths(piece_shape, cells, ward, seg)
        add = t["length_m"].sum() / 1000.0
        check(abs(add - km_city.sum()) <= 1e-6 * km_city.sum(),
              f"res {res}: {t['cell'].nunique():,} cells, cell lengths add up to {add:,.1f} km (clipped {km_city.sum():,.1f} km)")
        t["length_m"] = t["length_m"].round(2)
        t.to_csv(OUT_DIR / f"shape_cells_res{res}.csv.gz", index=False)
        tables[res] = t

    # ---- clipped lines as points for script 19
    coords, pidx = shapely.get_coordinates(parts, return_index=True)
    vx, vy = to_ll.transform(coords[:, 0], coords[:, 1])
    counts = np.bincount(pidx, minlength=len(parts))
    seq = np.arange(len(pidx)) - np.repeat(np.cumsum(counts) - counts, counts)
    pd.DataFrame({"shape_id": line_ids[which[pidx]], "part": pidx, "seq": seq,
                  "lat": np.round(vy, 6), "lon": np.round(vx, 6)}).to_csv(OUT_DIR / "shapes_city.csv.gz", index=False)

    # ---- shape table
    st = pd.DataFrame({"shape_id": line_ids, "km_total": km_total.round(3), "km_city": km_city.round(3)}).set_index("shape_id")
    st = st.join(route).join(tp)
    st["trips_weekday"] = st["trips_weekday"].round(2)
    st.reset_index().to_csv(OUT_DIR / "shape_trips.csv", index=False)
    check(len(st) == trips["shape_id"].nunique(), f"shape_trips.csv has {len(st):,} shapes")
    bus_km_day = float((st["trips_weekday"] * st["km_city"]).sum())
    in_city = st[st["km_city"] > 0]
    trips_wd = float(tp["trips_weekday"].sum())

    summary = dict(script="18", feed_version=str(feed["feed_version"]), sha256=sha, shapes=len(st), shapes_in_city=len(in_city),
                   trips=len(trips), trips_weekday=round(trips_wd, 1), trips_sat=int(tp["trips_sat"].sum()), trips_sun=int(tp["trips_sun"].sum()),
                   route_km_total=round(float(km_total.sum()), 1), route_km_in_city=round(float(km_city.sum()), 1),
                   bus_km_per_weekday_in_city=round(bus_km_day, 0), pieces=int(len(lat)), step_m=C.SIM_STEP_M,
                   unmatched_ward_share=round(unmatched, 5), cells={str(r): int(t["cell"].nunique()) for r, t in tables.items()},
                   problems=problems, labels="timetable trips and route geometry Measured (BMTC feed); step length Assumed; not real bus runs")
    (RES_DIR / "summary_18.json").write_text(json.dumps(summary, indent=2))

    print("\nSUMMARY (18)  BMTC routes for the simulator  [timetable, not real runs]")
    print(f"feed {summary['feed_version']}, {len(trips):,} trips, {len(st):,} shapes ({len(in_city):,} touch the city)")
    print(f"trips per day: weekday {trips_wd:,.0f}, Saturday {summary['trips_sat']:,}, Sunday {summary['trips_sun']:,}")
    print(f"route km: {km_total.sum():,.0f} total, {km_city.sum():,.0f} inside the 198 wards; bus-km per weekday inside {bus_km_day:,.0f}")
    for r, t in tables.items():
        per_cell = t.groupby("cell")["shape_id"].nunique()
        print(f"res {r}: {t['cell'].nunique():,} cells with a route, shapes per cell median {per_cell.median():.0f}, "
              f"max {per_cell.max()}, {len(t):,} rows")
    print(f"minutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

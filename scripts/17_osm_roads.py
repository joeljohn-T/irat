# ---------------------------------------------------------------------------
# IRAT major project | Phase 4 (simulator and map) | Tier 2 | script 17
#
# WHAT IT DOES
#   Makes the real road network of Bengaluru that the simulator puts potholes on
#   (design approved 16 Dec 2026). New data from OpenStreetMap; the minor project's
#   traffic scores are never used.
#   1. Downloads the OSM drivable roads (osmnx, ODbL) inside the 198-ward outline
#      (outline simplified and widened by about 200 m for the query only), ONCE.
#      The result is saved in data/processed/osm/ with the download date; a saved
#      copy is never downloaded again (delete the folder to refresh on purpose).
#   2. Two-way streets are kept once (undirected network); a dual carriageway stays
#      two roads. Length is measured on the geometry in UTM metres.
#   3. Each road is cut into pieces of config.SIM_STEP_M; each piece gets a ward
#      number, an H3 cell at resolutions 8, 9 and 10, and a road class
#      (arterial / sub_arterial / other, the three classes of Fix My Street
#      [Assumed mapping from OSM highway]). Pieces outside every ward (the margin
#      of the widened query) are dropped and counted.
#   4. Writes in data/processed/osm/:
#        osm_meta.json            download date, osmnx version, query box, counts
#        osm_roads.gpkg           one row per road: edge_id, highway, road_class, length_m
#        road_pieces.csv.gz       piece_id, edge_id, lat, lon, ward_no, road_class, length_m,
#                                 cell_res8, cell_res9, cell_res10
#        road_cells_res{8,9,10}.csv.gz   cell, ward_no, road_class, length_m
#      and a summary in results/phase4_17_osm/ (km by class and by ward).
#
# HOW TO RUN (laptop, D:\irat-major, inside .venv)
#   pip install osmnx h3 pyproj scikit-learn        (new for this project; once)
#   python scripts\17_osm_roads.py
#   Needs internet the first time; the download can take 5 to 20 minutes.
#   If Overpass answers "too many requests" or times out, run it again later:
#   osmnx keeps what it already fetched in data\raw\osm_cache.
#
# EXPECTED
#   Between 4,000 and 30,000 km of road [Assumed sanity limits; BBMP statements in the
#   news speak of 14,000 to 15,000 km of road, a different definition], all 198 wards with
#   road, under 5% of road length in the outer margin, OSM length vs geometry length
#   within 1%, cell lengths adding up, then ALL CHECKS PASSED.
#
# PASTE BACK
#   Everything from "SUMMARY" to the end.
# ---------------------------------------------------------------------------
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C  # noqa: E402
from irat.geo import assign_wards, hex_cells, highway_class, piece_positions  # noqa: E402

OUT_DIR = C.PROCESSED / "osm"
RES_DIR = C.RESULTS / "phase4_17_osm"
CACHE_DIR = C.RAW / "osm_cache"
SIMPLIFY_DEG = 0.0005                   # about 50 m, for the query polygon only
MARGIN_DEG = 0.002                      # about 200 m, so roads on the city edge are not cut off
KM_LOW, KM_HIGH = 4000.0, 30000.0       # [Assumed] sanity limits for the whole network
MAX_MARGIN_SHARE = 0.05                 # road length outside every ward
LENGTH_TOL = 0.01
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


# ---------------- pure functions (tested in tests/test_osm_roads.py) ----------------
def edges_from_graph(G):
    """One row per road from an osmnx graph: edge_id, u, v, highway, road_class, osm_length_m, geometry (EPSG:4326).
    Two-way streets are merged to one road."""
    import osmnx as ox
    Gu = ox.convert.to_undirected(G)
    e = ox.graph_to_gdfs(Gu, nodes=False).reset_index()
    cls = e["highway"].map(highway_class)
    e["hw"] = [c[0] for c in cls]
    e["road_class"] = [c[1] for c in cls]
    e = e.rename(columns={"length": "osm_length_m"})
    e = e[e.geometry.notna()].copy()
    e.insert(0, "edge_id", np.arange(len(e)))
    return e[["edge_id", "u", "v", "hw", "road_class", "osm_length_m", "geometry"]].rename(columns={"hw": "highway"})


def query_polygon(wards_ll, simplify=SIMPLIFY_DEG, margin=MARGIN_DEG):
    """Outline for the Overpass query: the ward union, simplified (keeps the query small) and widened."""
    poly = wards_ll.geometry.union_all().simplify(simplify).buffer(margin)
    if poly.is_empty:
        raise ValueError("empty query polygon")
    return poly


def road_length_table(piece_cells, ward, road_class, length):
    """Sum of piece lengths per (cell, ward, road class)."""
    d = pd.DataFrame({"cell": piece_cells, "ward_no": ward, "road_class": road_class, "length_m": length})
    return d.groupby(["cell", "ward_no", "road_class"], as_index=False)["length_m"].sum()


# ---------------- download ----------------
def get_roads(wards_ll):
    """Roads as a GeoDataFrame (EPSG:4326) and the meta record; from the saved copy if there is one."""
    import geopandas as gpd
    gpkg, meta_path = OUT_DIR / "osm_roads.gpkg", OUT_DIR / "osm_meta.json"
    if gpkg.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        print(f"saved roads from {meta['download_date']} (osmnx {meta['osmnx']})")
        return gpd.read_file(gpkg), meta
    import osmnx as ox
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(CACHE_DIR)
    ox.settings.requests_timeout = 600
    ox.settings.log_console = False
    poly = query_polygon(wards_ll)
    print(f"downloading OSM drive network, query box {tuple(round(v, 4) for v in poly.bounds)} ...")
    t = time.time()
    G = ox.graph_from_polygon(poly, network_type="drive", simplify=True, retain_all=True, truncate_by_edge=True)
    print(f"downloaded {G.number_of_nodes():,} nodes, {G.number_of_edges():,} directed edges in {time.time() - t:.0f} s")
    e = edges_from_graph(G)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    e.to_file(gpkg, driver="GPKG")
    meta = dict(download_date=date.today().isoformat(), osmnx=ox.__version__, network_type="drive",
                query_bounds=[round(v, 5) for v in poly.bounds], nodes=G.number_of_nodes(),
                directed_edges=G.number_of_edges(), roads=len(e),
                note="OpenStreetMap contributors, ODbL 1.0; two-way streets merged to one road")
    meta_path.write_text(json.dumps(meta, indent=2))
    return e, meta


def main():
    t_all = time.time()
    import geopandas as gpd
    import shapely
    from pyproj import Transformer
    from irat.wards import load_wards

    wards = load_wards()
    wards_ll = gpd.GeoDataFrame(wards[["ward_no", "geometry"]], crs=4326)
    roads, meta = get_roads(wards_ll)
    check(len(roads) > 0 and roads["edge_id"].is_unique, f"{len(roads):,} roads, edge_id unique")
    check(set(roads["road_class"]) <= {"arterial", "sub_arterial", "other"}, f"road classes: {sorted(set(roads['road_class']))}")

    to_utm = Transformer.from_crs(4326, C.UTM_BENGALURU, always_xy=True)
    to_ll = Transformer.from_crs(C.UTM_BENGALURU, 4326, always_xy=True)
    ru = roads.to_crs(C.UTM_BENGALURU)
    length = ru.geometry.length.to_numpy()
    good = length > 0
    check(good.all(), f"{int((~good).sum())} roads with zero length left out")
    roads, ru, length = roads[good].reset_index(drop=True), ru[good].reset_index(drop=True), length[good]
    km = length.sum() / 1000.0
    ok_len = abs(roads["osm_length_m"].sum() - length.sum()) <= LENGTH_TOL * length.sum()
    check(ok_len, f"OSM length attribute {roads['osm_length_m'].sum() / 1000:,.0f} km vs geometry length {km:,.0f} km (limit {LENGTH_TOL * 100:.0f}%)")
    check(KM_LOW <= km <= KM_HIGH, f"{km:,.0f} km of drivable road in the query box (limits {KM_LOW:,.0f} to {KM_HIGH:,.0f} km)")

    idx, along, plen = piece_positions(length, C.SIM_STEP_M)
    mids = shapely.line_interpolate_point(ru.geometry.to_numpy()[idx], along)
    mx, my = shapely.get_coordinates(mids).T
    lon, lat = to_ll.transform(mx, my)
    ward = assign_wards(lat, lon, wards_ll)
    inside = ward >= 0
    margin = 1.0 - plen[inside].sum() / plen.sum()
    check(margin <= MAX_MARGIN_SHARE, f"{margin * 100:.1f}% of road length lies outside every ward (the query margin; limit {MAX_MARGIN_SHARE * 100:.0f}%) and is dropped")
    cls = roads["road_class"].to_numpy()[idx]
    pieces = pd.DataFrame({"edge_id": roads["edge_id"].to_numpy()[idx][inside], "lat": np.round(np.asarray(lat)[inside], 6),
                           "lon": np.round(np.asarray(lon)[inside], 6), "ward_no": ward[inside],
                           "road_class": cls[inside], "length_m": np.round(plen[inside], 3)})
    km_in = pieces["length_m"].sum() / 1000.0
    per_ward = pieces.groupby("ward_no")["length_m"].sum() / 1000.0
    missing = sorted(set(wards["ward_no"]) - set(per_ward.index))
    check(not missing, f"all 198 wards have road ({len(per_ward)} found, missing {missing[:10]})")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    tables = {}
    for res in C.SIM_RESOLUTIONS:
        pieces[f"cell_res{res}"] = hex_cells(pieces["lat"], pieces["lon"], res)
        t = road_length_table(pieces[f"cell_res{res}"], pieces["ward_no"], pieces["road_class"], pieces["length_m"])
        add = t["length_m"].sum() / 1000.0
        check(abs(add - km_in) <= 1e-6 * km_in, f"res {res}: {t['cell'].nunique():,} cells with road, lengths add up to {add:,.1f} km (pieces {km_in:,.1f} km)")
        t["length_m"] = t["length_m"].round(2)
        t.to_csv(OUT_DIR / f"road_cells_res{res}.csv.gz", index=False)
        tables[res] = t
    pieces.insert(0, "piece_id", np.arange(len(pieces)))
    pieces.to_csv(OUT_DIR / "road_pieces.csv.gz", index=False)

    by_class = pieces.groupby("road_class")["length_m"].sum() / 1000.0
    ward_km = per_ward.sort_values()
    summary = dict(script="17", download_date=meta["download_date"], osmnx=meta["osmnx"], roads=len(roads), road_km_query_box=round(km, 1),
                   road_km_in_wards=round(km_in, 1), margin_share=round(margin, 4), pieces=len(pieces), step_m=C.SIM_STEP_M,
                   km_by_class={k: round(float(v), 1) for k, v in by_class.items()},
                   ward_km_min=round(float(ward_km.iloc[0]), 2), ward_km_median=round(float(ward_km.median()), 2), ward_km_max=round(float(ward_km.iloc[-1]), 2),
                   cells={str(r): int(t["cell"].nunique()) for r, t in tables.items()}, problems=problems,
                   labels="OSM geometry Measured (OpenStreetMap, ODbL); road classes mapped from OSM highway [Assumed]; piece step [Assumed]")
    (RES_DIR / "summary_17.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame({"ward_no": per_ward.index, "road_km": per_ward.round(3).to_numpy()}).to_csv(RES_DIR / "road_km_by_ward.csv", index=False)

    print("\nSUMMARY (17)  OSM roads for the simulator  [OpenStreetMap, ODbL]")
    print(f"downloaded {meta['download_date']}, {len(roads):,} roads, {km:,.0f} km in the query box, {km_in:,.0f} km inside the 198 wards")
    print("km by class: " + ", ".join(f"{k} {v:,.0f}" for k, v in by_class.items()))
    print(f"road km per ward: min {ward_km.iloc[0]:.1f}, median {ward_km.median():.1f}, max {ward_km.iloc[-1]:.1f}")
    for r, t in tables.items():
        print(f"res {r}: {t['cell'].nunique():,} cells with road")
    print(f"minutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

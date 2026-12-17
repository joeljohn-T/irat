# ---------------------------------------------------------------------------
# IRAT major project | Phase 5 (prediction) | Tier 3 | script 24
#
# WHAT IT DOES
#   Builds the Chicago road cells and the cell graph that the prediction panel (script 26) and the graph
#   model (script 28) use (Phase 5 design, 17 Dec 2026, D1 and D2). OSM is used for road class only.
#   1. City outline: the OSM boundary of the City of Chicago (Nominatim, through osmnx), saved ONCE in
#      data/processed/chicago/ with its OSM id and the download date; a saved copy is never downloaded again.
#   2. Roads: the OSM drivable network inside the outline, widened by about 200 m for the query only (same
#      method as script 17: osmnx "drive", two-way streets kept once, length measured on the geometry in UTM
#      metres). Saved once, like the outline.
#   3. Each road is cut into pieces of config.SIM_STEP_M (as in script 17); a piece counts at its midpoint.
#      Pieces outside the city outline are dropped and counted. Each piece gets an H3 cell (config.H3_RESOLUTION),
#      the three-class road_class of script 17 (kept for the Bengaluru transfer) and a feature class:
#      motorway_trunk, primary, secondary, tertiary, residential, alley, other [Assumed mapping from OSM highway;
#      alleys are highway=service + service=alley and are kept apart from "other"].
#   4. Road cells: every res 9 cell that holds a piece inside the city, with metres of road per feature class.
#   5. Cell graph: two road cells are linked when they are H3 neighbours AND one road runs from one into the
#      other. Every road is sampled every GRAPH_STEP_M metres including both ends, so roads that meet at a
#      junction also link the junction's cell. A step that skips a cell (rare) is counted, not linked.
#   6. Join with the 311 reports (the stitched, non-duplicate, not-canceled series of script 23, saved files,
#      no internet): which of the report cells of 2012-2020 (the panel universe, 5,226 in script 23) hold a road,
#      which do not, and how many reports fall in cells without a road.
#   Writes data/processed/chicago/: chicago_boundary.geojson, osm_meta_chicago.json, osm_roads_chicago.gpkg,
#     road_pieces_chicago.csv.gz, road_cells_res9.csv.gz, cell_graph_res9.csv.gz
#   and results/phase5_24_chicago_roads/: summary_24.json, report_cells_without_road_24.csv
#
# HOW TO RUN (laptop, D:\irat-major, inside .venv)
#   Script 23 must have run (it reads data\raw\chicago and results\phase5_23_chicago\summary_23.json).
#   Free disk space first: the OSM download and its cache need about 1 GB [Assumed].
#   python scripts\24_chicago_roads_cells.py
#   Needs internet the first time; the download can take 5 to 20 minutes. If Overpass answers
#   "too many requests" or times out, run it again later (osmnx keeps what it fetched in data\raw\osm_cache_chicago).
#   python -m pytest tests\test_chicago_roads_cells.py -q
#
# EXPECTED [Assumed sanity limits]
#   City outline 550 to 700 sq km (city of Chicago about 607 sq km including water), 5,000 to 20,000 km of road
#   in the city, 4,500 to 7,000 road cells, report cells equal to script 23 (5,349 ever, 5,226 in 2012-2020),
#   under 2% of universe cells without a road and under 1% of their reports, every link between H3 neighbours,
#   under 0.1% of road steps skipping a cell, one big connected group with at least 95% of road cells,
#   then ALL CHECKS PASSED.
#
# PASTE BACK
#   Everything from "SUMMARY (24)" to the end.
# ---------------------------------------------------------------------------
import importlib.util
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
from irat.geo import hex_cells, highway_class, piece_positions  # noqa: E402

OUT_DIR = C.PROCESSED / "chicago"
RES_DIR = C.RESULTS / "phase5_24_chicago_roads"
CACHE_DIR = C.RAW / "osm_cache_chicago"
PLACE = "Chicago, Illinois, United States"
SIMPLIFY_DEG = 0.0005                   # about 50 m, for the query polygon only (as script 17)
MARGIN_DEG = 0.002                      # about 200 m, so roads on the city edge are not cut off (as script 17)
GRAPH_STEP_M = 10.0                     # [Assumed] roads are sampled this often for the cell graph (res 9 cells are about 350 m across)
AREA_KM2 = (550.0, 700.0)               # [Assumed] sanity limits for the city outline
KM_LIMITS = (5000.0, 20000.0)           # [Assumed] sanity limits for road inside the city
CELL_LIMITS = (4500, 7000)              # [Assumed] sanity limits for road cells
MAX_NO_ROAD_CELLS = 0.02                # [Assumed] share of universe cells without a road
MAX_NO_ROAD_REPORTS = 0.01              # [Assumed] share of universe reports in cells without a road
MAX_SKIP_SHARE = 0.001                  # [Assumed] share of road steps that jump over a cell
MIN_BIG_GROUP = 0.95                    # [Assumed] share of road cells in the largest connected group
LENGTH_TOL = 0.01
FEATURE_CLASSES = ("motorway_trunk", "primary", "secondary", "tertiary", "residential", "alley", "other")
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def share(a, b):
    """a / b, or None when b is 0 (no division by zero)."""
    return None if not b else a / b


def pct(x):
    return "n/a" if x is None else f"{x * 100:.2f}%"


def load_script(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------- pure functions (tested in tests/test_chicago_roads_cells.py) ----------------
def _tags(x):
    vals = list(x) if isinstance(x, (list, tuple, set)) else [x]
    return [str(v) for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]


def feature_class(hw, service=None):
    """Feature class of a road from its (simplified) OSM highway value and service tag."""
    base = str(hw).replace("_link", "")
    if base in ("motorway", "trunk"):
        return "motorway_trunk"
    if base in ("primary", "secondary", "tertiary"):
        return base
    if base in ("residential", "living_street"):
        return "residential"
    if base == "service" and "alley" in _tags(service):
        return "alley"
    return "other"


def edges_from_graph(G):
    """One row per road from an osmnx graph (two-way streets merged, as script 17), keeping the service tag:
    edge_id, highway, road_class (3 classes, script 17), feature_class, osm_length_m, geometry (EPSG:4326)."""
    import osmnx as ox
    Gu = ox.convert.to_undirected(G)
    e = ox.graph_to_gdfs(Gu, nodes=False).reset_index()
    e = e[e.geometry.notna()].copy()
    cls = e["highway"].map(highway_class)
    e["hw"] = [c[0] for c in cls]
    e["road_class"] = [c[1] for c in cls]
    svc = e["service"] if "service" in e.columns else pd.Series([None] * len(e), index=e.index)
    e["feature_class"] = [feature_class(h, s) for h, s in zip(e["hw"], svc)]
    e = e.rename(columns={"length": "osm_length_m"})
    e.insert(0, "edge_id", np.arange(len(e)))
    return e[["edge_id", "hw", "road_class", "feature_class", "osm_length_m", "geometry"]].rename(columns={"hw": "highway"})


def query_polygon(poly, simplify=SIMPLIFY_DEG, margin=MARGIN_DEG):
    """Outline for the Overpass query: simplified and widened (as script 17)."""
    q = poly.simplify(simplify).buffer(margin)
    if q.is_empty:
        raise ValueError("empty query polygon")
    return q


def inside_polygon(lat, lon, poly):
    """True for every point inside the polygon (EPSG:4326)."""
    import shapely
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    if len(lat) == 0:
        return np.zeros(0, bool)
    shapely.prepare(poly)
    return shapely.contains_xy(poly, lon, lat)


def sample_positions(lengths, step):
    """Points along each line for the graph: both ends and every `step` metres in between (equal spacing,
    never more than `step`). Returns (line index, distance along the line). A zero-length line gives one point."""
    if step <= 0:
        raise ValueError("step must be positive")
    L = np.asarray(lengths, float)
    n = np.where(L > 0, np.maximum(1, np.ceil(L / step - 1e-9)), 0).astype(int)      # gaps per line
    idx = np.repeat(np.arange(len(L)), n + 1)
    start = np.repeat(np.cumsum(n + 1) - (n + 1), n + 1)
    k = np.arange(len(idx)) - start
    gap = np.divide(L, n, out=np.zeros_like(L), where=n > 0)
    return idx, k * gap[idx]


def cell_table(cells, fclass, length):
    """Metres of road per cell, total and per feature class (one column m_<class> for every class)."""
    d = pd.DataFrame({"cell": cells, "fc": fclass, "m": np.asarray(length, float)})
    bad = sorted(set(d["fc"]) - set(FEATURE_CLASSES))
    if bad:
        raise ValueError(f"unknown feature classes {bad}")
    w = d.pivot_table(index="cell", columns="fc", values="m", aggfunc="sum", fill_value=0.0)
    w = w.reindex(columns=list(FEATURE_CLASSES), fill_value=0.0)
    w.columns = [f"m_{c}" for c in w.columns]
    w.insert(0, "road_m", w.sum(axis=1))
    return w.reset_index()


def cell_steps(line_idx, cells):
    """Every change of cell between consecutive points of the same line, as unordered pairs (cell_a < cell_b)
    with the number of times the pair was crossed. Points of different lines are never joined."""
    d = pd.DataFrame({"e": np.asarray(line_idx), "c": list(cells)})
    prev_e, prev_c = d["e"].shift(), d["c"].shift()
    m = (d["e"] == prev_e) & (d["c"] != prev_c)
    a, b = d.loc[m, "c"].to_numpy(), prev_c[m].to_numpy()
    lo, hi = np.where(a < b, a, b), np.where(a < b, b, a)
    out = pd.DataFrame({"cell_a": lo, "cell_b": hi})
    if out.empty:
        return pd.DataFrame(columns=["cell_a", "cell_b", "crossings"])
    return out.groupby(["cell_a", "cell_b"], as_index=False).size().rename(columns={"size": "crossings"})


def grid_distance(a, b):
    """H3 grid distance; -1 when h3 cannot give one (cells far apart or across a pentagon)."""
    import h3
    try:
        return int(h3.grid_distance(a, b))
    except Exception:
        return -1


def graph_links(steps, road_cells):
    """Keep steps between H3 neighbours where both cells are road cells. Returns (links, skipped crossings,
    all crossings between road cells)."""
    rc = set(road_cells)
    s = steps[steps["cell_a"].isin(rc) & steps["cell_b"].isin(rc)].copy()
    s["dist"] = [grid_distance(a, b) for a, b in zip(s["cell_a"], s["cell_b"])]
    links = s[s["dist"] == 1][["cell_a", "cell_b", "crossings"]].reset_index(drop=True)
    return links, int(s.loc[s["dist"] != 1, "crossings"].sum()), int(s["crossings"].sum())


def graph_stats(nodes, links):
    """Degree per node, number of connected groups, size of the largest, cells without any link."""
    import networkx as nx
    g = nx.Graph()
    g.add_nodes_from(nodes)
    g.add_edges_from(zip(links["cell_a"], links["cell_b"]))
    comps = sorted((len(c) for c in nx.connected_components(g)), reverse=True)
    deg = dict(g.degree())
    return dict(degree=deg, groups=len(comps), largest=comps[0] if comps else 0,
                isolated=sum(1 for v in deg.values() if v == 0))


def stitched_reports(old, new):
    """Report points of the stitched series exactly as script 23: old non-duplicate rows up to and including
    the last old day, new non-duplicate, not-canceled rows after it, usable coordinates inside config.CHICAGO_BOX.
    old, new: parsed tables (script 23 parsers). Returns DataFrame(lat, lon, ym)."""
    old_nd, new_nd = old[~old["dup"]], new[~new["dup"] & ~new["canceled"]]
    sw = old["date"].max()
    if pd.isna(sw):
        parts = [new_nd]
    else:
        sw = pd.Timestamp(sw).normalize()
        parts = [old_nd[old_nd["date"].dt.normalize() <= sw], new_nd[new_nd["date"].dt.normalize() > sw]]
    p = pd.concat([x[["date", "lat", "lon"]] for x in parts], ignore_index=True).dropna()
    box = C.CHICAGO_BOX
    p = p[p["lat"].between(box[0], box[1]) & p["lon"].between(box[2], box[3]) & (p["lat"] != 0) & (p["lon"] != 0)]
    return pd.DataFrame({"lat": p["lat"].to_numpy(), "lon": p["lon"].to_numpy(),
                         "ym": p["date"].dt.to_period("M").astype(str).to_numpy()})


def universe_reports(cm, first_month=C.CHICAGO_PANEL_FIRST_MONTH, years=C.CHICAGO_UNIVERSE_YEARS, gap=C.CHICAGO_GAP_MONTHS):
    """Reports (one row each, columns cell and ym) in the universe years, from the panel's first month on,
    without the gap months: the rows that define the panel universe in script 23."""
    y = cm["ym"].str[:4].astype(int)
    keep = (cm["ym"] >= first_month) & y.between(years[0], years[1]) & ~cm["ym"].isin(set(gap))
    return cm[keep]


def join_cells(universe_counts, road_cells):
    """universe_counts: reports per universe cell (Series indexed by cell). Returns the counts for universe cells
    with and without a road and the road cells without a report."""
    rc = set(road_cells)
    has = universe_counts.index.isin(list(rc))
    return dict(with_road=universe_counts[has], without_road=universe_counts[~has],
                road_no_report=sorted(rc - set(universe_counts.index)))


# ---------------- downloads (saved once) ----------------
def get_boundary():
    import geopandas as gpd
    path, meta_path = OUT_DIR / "chicago_boundary.geojson", OUT_DIR / "osm_meta_chicago.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if path.exists() and "boundary" in meta:
        print(f"saved city outline from {meta['boundary']['download_date']}")
        return gpd.read_file(path), meta
    import osmnx as ox
    ox.settings.use_cache, ox.settings.cache_folder, ox.settings.log_console = True, str(CACHE_DIR), False
    print(f"downloading the OSM outline of '{PLACE}' ...")
    b = ox.geocode_to_gdf(PLACE)
    b = b.iloc[[0]][["osm_type", "osm_id", "display_name", "geometry"]].reset_index(drop=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    b.to_file(path, driver="GeoJSON")
    meta["boundary"] = dict(download_date=date.today().isoformat(), osmnx=ox.__version__, place=PLACE,
                            osm_type=str(b.loc[0, "osm_type"]), osm_id=int(b.loc[0, "osm_id"]),
                            display_name=str(b.loc[0, "display_name"]), note="OpenStreetMap contributors, ODbL 1.0")
    meta_path.write_text(json.dumps(meta, indent=2))
    return b, meta


def get_roads(poly, meta):
    import geopandas as gpd
    gpkg, meta_path = OUT_DIR / "osm_roads_chicago.gpkg", OUT_DIR / "osm_meta_chicago.json"
    if gpkg.exists() and "roads" in meta:
        print(f"saved roads from {meta['roads']['download_date']} (osmnx {meta['roads']['osmnx']})")
        return gpd.read_file(gpkg), meta
    import osmnx as ox
    ox.settings.use_cache, ox.settings.cache_folder = True, str(CACHE_DIR)
    ox.settings.requests_timeout, ox.settings.log_console = 600, False
    q = query_polygon(poly)
    print(f"downloading OSM drive network, query box {tuple(round(v, 4) for v in q.bounds)} ...")
    t = time.time()
    G = ox.graph_from_polygon(q, network_type="drive", simplify=True, retain_all=True, truncate_by_edge=True)
    print(f"downloaded {G.number_of_nodes():,} nodes, {G.number_of_edges():,} directed edges in {time.time() - t:.0f} s")
    e = edges_from_graph(G)
    e.to_file(gpkg, driver="GPKG")
    meta["roads"] = dict(download_date=date.today().isoformat(), osmnx=ox.__version__, network_type="drive",
                         query_bounds=[round(v, 5) for v in q.bounds], nodes=G.number_of_nodes(),
                         directed_edges=G.number_of_edges(), roads=len(e),
                         note="OpenStreetMap contributors, ODbL 1.0; two-way streets merged to one road")
    meta_path.write_text(json.dumps(meta, indent=2))
    return e, meta


def main():
    t_all = time.time()
    import h3
    import shapely
    from pyproj import Transformer

    # 1. outline
    b, meta = get_boundary()
    poly = b.geometry.iloc[0]
    utm = b.estimate_utm_crs()
    area_km2 = float(b.to_crs(utm).area.iloc[0]) / 1e6
    check(meta["boundary"]["osm_type"] == "relation" and poly.geom_type in ("Polygon", "MultiPolygon"),
          f"outline is an OSM {meta['boundary']['osm_type']} {meta['boundary']['osm_id']} ({poly.geom_type}): {meta['boundary']['display_name']}")
    check(AREA_KM2[0] <= area_km2 <= AREA_KM2[1], f"outline area {area_km2:,.0f} sq km (limits {AREA_KM2[0]:,.0f} to {AREA_KM2[1]:,.0f}); metres in {utm.to_string()}")

    # 2. roads
    roads, meta = get_roads(poly, meta)
    check(len(roads) > 0 and roads["edge_id"].is_unique, f"{len(roads):,} roads, edge_id unique")
    check(set(roads["feature_class"]) <= set(FEATURE_CLASSES), f"feature classes: {sorted(set(roads['feature_class']))}")
    ru = roads.to_crs(utm)
    length = ru.geometry.length.to_numpy()
    good = length > 0
    check(good.all(), f"{int((~good).sum())} roads with zero length left out")
    roads, ru, length = roads[good].reset_index(drop=True), ru[good].reset_index(drop=True), length[good]
    ok_len = abs(roads["osm_length_m"].sum() - length.sum()) <= LENGTH_TOL * length.sum()
    check(ok_len, f"OSM length attribute {roads['osm_length_m'].sum() / 1000:,.0f} km vs geometry length {length.sum() / 1000:,.0f} km (limit {LENGTH_TOL * 100:.0f}%)")
    to_ll = Transformer.from_crs(utm, 4326, always_xy=True)
    geoms = ru.geometry.to_numpy()

    # 3. pieces and road cells
    idx, along, plen = piece_positions(length, C.SIM_STEP_M)
    mx, my = shapely.get_coordinates(shapely.line_interpolate_point(geoms[idx], along)).T
    lon, lat = to_ll.transform(mx, my)
    lat, lon = np.asarray(lat), np.asarray(lon)
    inside = inside_polygon(lat, lon, poly)
    out_share = 1.0 - share(plen[inside].sum(), plen.sum())
    km_city = plen[inside].sum() / 1000.0
    check(KM_LIMITS[0] <= km_city <= KM_LIMITS[1], f"{km_city:,.0f} km of drivable road inside the city (limits {KM_LIMITS[0]:,.0f} to {KM_LIMITS[1]:,.0f}); "
          f"{out_share * 100:.1f}% of the downloaded length lies outside the outline and is dropped")
    pieces = pd.DataFrame({"edge_id": roads["edge_id"].to_numpy()[idx][inside], "lat": np.round(lat[inside], 6),
                           "lon": np.round(lon[inside], 6), "road_class": roads["road_class"].to_numpy()[idx][inside],
                           "feature_class": roads["feature_class"].to_numpy()[idx][inside], "length_m": np.round(plen[inside], 3)})
    pieces["cell"] = hex_cells(pieces["lat"], pieces["lon"], C.H3_RESOLUTION)
    cells = cell_table(pieces["cell"], pieces["feature_class"], pieces["length_m"])
    check(abs(cells["road_m"].sum() - pieces["length_m"].sum()) <= 1e-6 * pieces["length_m"].sum(),
          f"cell lengths add up: {cells['road_m'].sum() / 1000:,.1f} km (pieces {pieces['length_m'].sum() / 1000:,.1f} km)")
    n_cells = len(cells)
    check(CELL_LIMITS[0] <= n_cells <= CELL_LIMITS[1], f"{n_cells:,} road cells at H3 res {C.H3_RESOLUTION} (limits {CELL_LIMITS[0]:,} to {CELL_LIMITS[1]:,})")

    # 4. cell graph
    gi, gd = sample_positions(length, GRAPH_STEP_M)
    gx, gy = shapely.get_coordinates(shapely.line_interpolate_point(geoms[gi], gd)).T
    glon, glat = to_ll.transform(gx, gy)
    steps = cell_steps(gi, hex_cells(glat, glon, C.H3_RESOLUTION))
    links, skipped, crossings = graph_links(steps, cells["cell"])
    skip_share = share(skipped, crossings)
    check(skip_share is not None and skip_share <= MAX_SKIP_SHARE,
          f"{skipped:,} of {crossings:,} road steps between road cells skip a cell ({pct(skip_share)}; limit {MAX_SKIP_SHARE * 100:.1f}%; not linked)")
    check(bool((links["cell_a"] < links["cell_b"]).all()) and not links.duplicated(["cell_a", "cell_b"]).any(),
          f"{len(links):,} links, each pair once, no cell linked to itself")
    gs = graph_stats(cells["cell"], links)
    deg = pd.Series(gs["degree"]).reindex(cells["cell"]).fillna(0).astype(int)
    check(int(deg.max()) <= 6, f"links per cell: mean {deg.mean():.2f}, max {int(deg.max())} (H3 allows 6)")
    big = share(gs["largest"], n_cells)
    check(big is not None and big >= MIN_BIG_GROUP, f"{gs['groups']:,} connected groups; the largest holds {gs['largest']:,} cells ({pct(big)}; "
          f"limit {MIN_BIG_GROUP * 100:.0f}%); {gs['isolated']:,} cells with no link")
    cells["links"] = deg.to_numpy()

    # 5. join with the 311 reports of script 23
    m23 = load_script("chicago23", "23_chicago_data_check.py")
    s23_path = C.RESULTS / "phase5_23_chicago" / "summary_23.json"
    s23 = json.loads(s23_path.read_text()) if s23_path.exists() else None
    check(s23 is not None, f"script 23 summary found ({s23_path})")
    man = m23.load_manifest(C.CHICAGO_RAW)
    parsed = {}
    for name in ("311_old", "311_new"):
        raw, bad = m23.read_months(C.CHICAGO_RAW, name, m23.months_for(name, False), man)
        check(not bad, f"{name}: {len(raw):,} saved rows read, all months match the manifest" + ("" if not bad else f" (problems: {bad[:4]})"))
        parsed[name] = m23.PARSERS[name](raw)
    pts = stitched_reports(parsed["311_old"], parsed["311_new"])
    cm = pd.DataFrame({"cell": hex_cells(pts["lat"], pts["lon"], C.H3_RESOLUTION), "ym": pts["ym"].to_numpy()})
    uni = universe_reports(cm)          # cells_ever below counts every month, as script 23 does
    ucount = uni.groupby("cell").size()
    if s23 is not None:
        check(cm["cell"].nunique() == s23["cells"]["cells_ever"] and len(ucount) == s23["cells"]["universe_cells"],
              f"report cells equal script 23: {cm['cell'].nunique():,} ever (23: {s23['cells']['cells_ever']:,}), "
              f"{len(ucount):,} in {C.CHICAGO_UNIVERSE_YEARS[0]}-{C.CHICAGO_UNIVERSE_YEARS[1]} (23: {s23['cells']['universe_cells']:,})")
    j = join_cells(ucount, cells["cell"])
    no_cells, no_rep = share(len(j["without_road"]), len(ucount)), share(int(j["without_road"].sum()), int(ucount.sum()))
    check(no_cells is not None and no_cells <= MAX_NO_ROAD_CELLS,
          f"{len(j['without_road']):,} of {len(ucount):,} universe cells have no road ({pct(no_cells)}; limit {MAX_NO_ROAD_CELLS * 100:.0f}%)")
    check(no_rep is not None and no_rep <= MAX_NO_ROAD_REPORTS,
          f"{int(j['without_road'].sum()):,} of {int(ucount.sum()):,} universe reports fall in cells without a road ({pct(no_rep)}; limit {MAX_NO_ROAD_REPORTS * 100:.0f}%)")
    cells["in_report_universe"] = cells["cell"].isin(list(ucount.index)).astype(int)

    # 6. write
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    pieces.insert(0, "piece_id", np.arange(len(pieces)))
    pieces.to_csv(OUT_DIR / "road_pieces_chicago.csv.gz", index=False)
    cr = cells.copy()
    num = [c for c in cr.columns if c.startswith("m_") or c == "road_m"]
    cr[num] = cr[num].round(2)
    cr.to_csv(OUT_DIR / f"road_cells_res{C.H3_RESOLUTION}.csv.gz", index=False)
    links.to_csv(OUT_DIR / f"cell_graph_res{C.H3_RESOLUTION}.csv.gz", index=False)
    wo = j["without_road"].rename("reports_universe").reset_index().rename(columns={"index": "cell"})
    if len(wo):
        ll = [h3.cell_to_latlng(c) for c in wo["cell"]]
        wo["lat"], wo["lon"] = [round(a, 5) for a, _ in ll], [round(o, 5) for _, o in ll]
    wo.sort_values("reports_universe", ascending=False).to_csv(RES_DIR / "report_cells_without_road_24.csv", index=False)

    km_fc = {c: round(float(cells[f"m_{c}"].sum()) / 1000.0, 1) for c in FEATURE_CLASSES}
    km_rc = {k: round(float(v) / 1000.0, 1) for k, v in pieces.groupby("road_class")["length_m"].sum().items()}
    summary = dict(script="24", boundary=meta["boundary"], roads_download=meta["roads"]["download_date"], osmnx=meta["roads"]["osmnx"],
                   area_km2=round(area_km2, 1), roads=len(roads), road_km_city=round(km_city, 1), outside_share=round(out_share, 4),
                   km_by_feature_class=km_fc, km_by_road_class=km_rc, h3_resolution=C.H3_RESOLUTION, road_cells=n_cells,
                   links=len(links), mean_links=round(float(deg.mean()), 3), groups=gs["groups"], largest_group=gs["largest"],
                   isolated=gs["isolated"], skipped_steps=skipped, steps=crossings, graph_step_m=GRAPH_STEP_M, piece_step_m=C.SIM_STEP_M,
                   report_cells_ever=int(cm["cell"].nunique()), universe_cells=int(len(ucount)), universe_reports=int(ucount.sum()),
                   universe_cells_with_road=int(len(j["with_road"])), universe_cells_without_road=int(len(j["without_road"])),
                   universe_reports_without_road=int(j["without_road"].sum()), road_cells_without_report=len(j["road_no_report"]),
                   problems=problems,
                   labels="OSM geometry and 311 counts Measured (OpenStreetMap ODbL; Chicago Data Portal); feature classes mapped from OSM "
                          "highway [Assumed]; piece and graph steps and all check limits [Assumed]")
    (RES_DIR / "summary_24.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\nSUMMARY (24)  Chicago road cells and cell graph  [OpenStreetMap, ODbL; 311 from script 23]")
    print(f"outline: OSM {meta['boundary']['osm_type']} {meta['boundary']['osm_id']}, {area_km2:,.0f} sq km; roads downloaded {meta['roads']['download_date']}")
    print(f"{len(roads):,} roads; {km_city:,.0f} km inside the city ({out_share * 100:.1f}% of the download outside, dropped)")
    print("km by feature class: " + ", ".join(f"{k} {v:,.0f}" for k, v in km_fc.items()))
    print("km by road class (transfer): " + ", ".join(f"{k} {v:,.0f}" for k, v in km_rc.items()))
    print(f"road cells (res {C.H3_RESOLUTION}): {n_cells:,}; links {len(links):,}; links per cell mean {deg.mean():.2f}; "
          f"groups {gs['groups']:,}, largest {gs['largest']:,}; cells with no link {gs['isolated']:,}; skipped steps {skipped:,}")
    print(f"report cells ever {cm['cell'].nunique():,}; universe ({C.CHICAGO_UNIVERSE_YEARS[0]}-{C.CHICAGO_UNIVERSE_YEARS[1]}) {len(ucount):,} cells, {int(ucount.sum()):,} reports")
    print(f"  universe cells with a road {len(j['with_road']):,}; WITHOUT a road {len(j['without_road']):,} "
          f"({pct(no_cells)}) holding {int(j['without_road'].sum()):,} reports ({pct(no_rep)})")
    print(f"  road cells with no report in {C.CHICAGO_UNIVERSE_YEARS[0]}-{C.CHICAGO_UNIVERSE_YEARS[1]}: {len(j['road_no_report']):,}")
    print(f"minutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import chicago_bus as B
from irat import chicago_map_file as M
from irat import chicago_truth as T
from irat import config as C
from irat import sim_passes as P

FOLDER = C.PROCESSED / "chicago"
NEAR_ROAD_M = 25.0
MIN_NEAR_ROAD = 0.85
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def pct(x):
    return "n/a" if x is None else f"{x:.1%}"


def plain(text):
    return text.encode("ascii", "replace").decode()


def download(box, refresh):
    import requests
    session = requests.Session()
    print("asking OpenStreetMap for the list of bus routes in the city box ...")
    listed, old = B.cached(session, B.list_query(box), C.CHICAGO_BUS_CACHE, refresh=refresh)
    print(f"  {'saved copy' if old else 'downloaded'}, map data of {listed.get('osm3s', {}).get('timestamp_osm_base', 'unknown date')}")
    relations = B.relations_of(listed)
    operators = B.operator_table(relations)
    print("\nnetworks and operators found (kept = used here)")
    print(plain(operators.to_string(index=False)))
    ids = sorted(r["id"] for r in relations if B.is_ours(r.get("tags") or {}) and B.in_service(r.get("tags") or {}))
    print(f"\n{len(ids)} route relations kept")
    full, ways = [], {}
    chunks = [ids[a:a + C.CHICAGO_BUS_CHUNK] for a in range(0, len(ids), C.CHICAGO_BUS_CHUNK)]
    for k, part in enumerate(chunks):
        d, old = B.cached(session, B.detail_query(part), C.CHICAGO_BUS_CACHE, refresh=refresh)
        full += B.relations_of(d)
        ways.update(B.ways_of(d))
        print(f"  part {k + 1} of {len(chunks)}: {'saved copy' if old else 'downloaded'}, {len(ways):,} ways so far")
        if not old and k < len(chunks) - 1:
            time.sleep(C.CHICAGO_BUS_PAUSE_S)
    check({r["id"] for r in full} == set(ids), f"all {len(ids)} kept relations came back")
    return listed, operators, full, ways


def from_map_file(refresh):
    import requests
    try:
        import osmium
    except ImportError:
        sys.exit("STOP: the map reader is missing. Run this once, then run the script again:\n  .\\.venv\\Scripts\\python.exe -m pip install osmium")
    print("getting the OpenStreetMap file of Illinois from Geofabrik (about 370 MB, once) ...", flush=True)
    try:
        path, source, old = M.download(requests.Session(), C.CHICAGO_BUS_MAP_URL, C.CHICAGO_BUS_CACHE, refresh=refresh)
    except (M.MapFileError, requests.RequestException) as e:
        sys.exit(f"STOP: {e}")
    stamp = M.map_time(path)
    print(f"  {'saved copy' if old else 'downloaded and checked'}, {source['url'].rsplit('/', 1)[-1]}, map data of {stamp}")
    print("reading the bus routes from it, a few minutes ...", flush=True)
    listed, full, ways = M.routes(path)
    operators = B.operator_table(listed)
    print("\nnetworks and operators found in Illinois (kept = used here)")
    print(plain(operators.to_string(index=False)))
    print(f"\n{len(full)} route relations kept, {len(ways):,} ways read")
    check(len(full) > 0 and len(ways) > 0, "the map file holds CTA bus routes with their roads")
    return dict(osm3s=dict(timestamp_osm_base=stamp), saved_on=source["saved_on"], map_file=source["url"], map_md5=source["md5"]), operators, full, ways


def class_table(pieces, on):
    rows = []
    for col in ("feature_class", "road_class"):
        for name, g in pieces.assign(on=on).groupby(col):
            km, hit = g["length_m"].sum() / 1000.0, g.loc[g["on"], "length_m"].sum() / 1000.0
            rows.append(dict(kind=col, road=name, road_km=km, km_on_route=hit, share=T.share(hit, km)))
    return pd.DataFrame(rows)


def truth_on_routes(cov, pieces):
    if not C.CHICAGO_TRUTH_FILE.exists():
        return []
    table = T.load_truth()
    order = pd.Series(np.arange(len(pieces)), index=pieces["piece_id"].to_numpy())
    if not bool((order.reindex(table["piece_id"]).to_numpy() == table["piece_idx"].to_numpy()).all()):
        raise ValueError("the truth table was made with other road pieces")
    route = cov["N"].sum(axis=0) > 0
    out = []
    for y in range(C.VAL_YEAR, C.TEST_YEARS[1] + 1):
        for case in T.CASES:
            tr = T.year_truth(table, y, case)
            idx = tr["piece_idx"].to_numpy()
            seen = cov["f"][idx].max(axis=1) > 0
            k = T.key_shares(T.year_counts(tr, cov["piece_cell"][idx], y, len(cov["cells"])), route)
            out.append(dict(year=y, case=case, potholes=len(tr), on_route_share=T.share(seen.sum(), len(tr)), on_route_and_road_tie_share=T.share((seen & table["road_tie"].to_numpy(bool)[tr["row"]]).sum(), seen.sum()),
                            route_cells=k["cells"], route_cells_ever_share=k["cells_ever"], route_cell_days_share=k["cell_days"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--overpass", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    import geopandas as gpd
    from pyproj import Transformer
    from scipy.spatial import cKDTree
    boundary = gpd.read_file(FOLDER / "chicago_boundary.geojson")
    pieces = pd.read_csv(FOLDER / "road_pieces_chicago.csv.gz")
    west, south, east, north = boundary.total_bounds
    to_utm = Transformer.from_crs(4326, C.UTM_CHICAGO, always_xy=True)
    to_ll = Transformer.from_crs(C.UTM_CHICAGO, 4326, always_xy=True)
    area = boundary.to_crs(C.UTM_CHICAGO).geometry.union_all()

    listed, operators, relations, ways = download((south, west, north, east), args.refresh) if args.overpass else from_map_file(args.refresh)
    shapes, broken, dropped = B.route_shapes(relations, ways)
    refs = sorted(shapes.loc[shapes["has_ref"], "ref"].unique())
    if shapes.empty:
        sys.exit("STOP: no CTA bus route was found; look at the table of networks and operators above")
    info, lines = B.shape_lines(shapes, ways, area, to_utm)
    outside = info[info["km_city"] <= 0]
    if not float(info["km_city"].sum()) > 0:
        sys.exit(f"STOP: none of the {len(info)} route shapes lies inside the city outline; look at the table of networks and operators above")
    info = B.add_trips(info)
    cells = B.shape_cells(info["shape_id"], lines, C.H3_RESOLUTION, to_ll)
    check(abs(cells["length_m"].sum() / 1000.0 - info["km_city"].sum()) <= 1e-6 * info["km_city"].sum(), f"route lengths per cell add up to {info['km_city'].sum():,.1f} km")
    tables = B.coverage_tables(info, lines, cells, pieces, to_utm)
    near = float((cKDTree(np.column_stack(to_utm.transform(pieces["lon"].to_numpy(), pieces["lat"].to_numpy()))).query(tables["points"])[0] <= NEAR_ROAD_M).mean())
    check(near >= MIN_NEAR_ROAD, f"{near:.1%} of the route points lie within {NEAR_ROAD_M:g} m of a road piece (need {MIN_NEAR_ROAD:.0%})")

    C.CHICAGO_BUS_DIR.mkdir(parents=True, exist_ok=True)
    C.CHICAGO_BUS_RESULTS.mkdir(parents=True, exist_ok=True)
    res, sd = C.H3_RESOLUTION, C.SIM_GPS_SD_M
    info.to_csv(C.CHICAGO_BUS_DIR / "route_shapes_56.csv", index=False)
    cells.assign(length_m=cells["length_m"].round(2)).to_csv(C.CHICAGO_BUS_DIR / f"shape_cells_res{res}.csv.gz", index=False)
    tables["piece_trips"].to_csv(C.CHICAGO_BUS_DIR / "piece_trips.csv.gz", index=False)
    tables["cover_cells"].to_csv(C.CHICAGO_BUS_DIR / f"cover_cells_res{res}.csv.gz", index=False)
    tables["jitter"].to_csv(C.CHICAGO_BUS_DIR / f"jitter_res{res}_sd{sd:g}.csv.gz", index=False)

    cov = B.load_coverage(pieces)
    route = cov["N"].sum(axis=0) > 0
    on = tables["piece_trips"][["T_wd", "T_sat", "T_sun"]].to_numpy().sum(axis=1) > 0
    cap = B.capped_pieces(tables["piece_trips"], cov)
    if not cap["covered"]:
        sys.exit(f"STOP: no road piece lies within {C.SIM_ROUTE_BUFFER_M:g} m of a route")
    check(cap["capped_share"] <= C.CHICAGO_BUS_MAX_CAPPED, f"{cap['capped_share']:.1%} of the covered road pieces have more passes than their cell and are capped (limit {C.CHICAGO_BUS_MAX_CAPPED:.0%}, as script 20)")
    check(cap["passes_lost_share"] <= C.CHICAGO_BUS_MAX_LOST, f"{cap['passes_lost_share']:.2%} of all passes over road pieces are lost by this (limit {C.CHICAGO_BUS_MAX_LOST:.0%}); {cap['no_cell_share']:.2%} of the covered pieces lie in a cell without a route line")
    truth = pd.DataFrame({"piece_idx": np.flatnonzero(on)[:200], "appear_day": 0, "repair_day": 14})
    trial = P.simulate_passes(1, truth, cov, share=B.equipped_share(C.CHICAGO_BUS_PASSES), start_date=f"{C.VAL_YEAR}-01-01", days=14)
    want = float(cov["N"][0].sum() * B.equipped_share(C.CHICAGO_BUS_PASSES) * 14)
    got = float(trial["n_pass"].sum() - trial["diag"]["spilled"])
    check(want > 0 and abs(got / want - 1) <= 0.03, f"trial of 14 days with made-up potholes: {got:,.0f} camera passes through cells, {want:,.0f} expected")

    by_class = class_table(pieces, on)
    slots = cov["N"][0][route]
    passes = pd.DataFrame([dict(passes_per_route_per_day=n, share=B.equipped_share(n), median_passes_per_cell_per_day=float(np.median(slots) * B.equipped_share(n)),
                                cells_under_1_per_day=float((slots * B.equipped_share(n) < 1).mean())) for n in C.CHICAGO_BUS_PASSES_SWEEP])
    real = pd.DataFrame(truth_on_routes(cov, pieces))
    out = C.CHICAGO_BUS_RESULTS
    operators.to_csv(out / "operators_56.csv", index=False)
    broken.to_csv(out / "broken_relations_56.csv", index=False)
    by_class.to_csv(out / "road_classes_56.csv", index=False)
    passes.to_csv(out / "passes_56.csv", index=False)
    real.to_csv(out / "truth_on_routes_56.csv", index=False)
    pd.DataFrame({"ref": refs}).to_csv(out / "refs_56.csv", index=False)
    apart = int((info["groups_apart"] > 1).sum())
    enough = len(refs) >= C.CHICAGO_BUS_MIN_REFS
    km_all, km_on = float(pieces["length_m"].sum() / 1000.0), float(pieces.loc[on, "length_m"].sum() / 1000.0)
    summary = dict(script="56", osm_time=listed.get("osm3s", {}).get("timestamp_osm_base"), downloaded=listed.get("saved_on"), map_file=listed.get("map_file"), map_md5=listed.get("map_md5"), relations_listed=int(operators["relations"].sum()), relations_kept=len(relations),
                   distinct_refs=len(refs), relations_without_ref=int(shapes.loc[~shapes["has_ref"], "relation_id"].nunique()), enough_routes=enough, same_relation_twice=len(dropped), relations_with_missing_ways=int((broken["members_without_line"] > 0).sum()),
                   shapes=len(info), shapes_with_gaps=apart, shapes_outside_city=len(outside), route_km_in_city=float(info["km_city"].sum()), road_km=km_all, road_km_on_route=km_on, road_km_on_route_share=T.share(km_on, km_all),
                   by_class=by_class.to_dict("records"), route_cells=int(route.sum()), passes=passes.to_dict("records"), real_potholes=real.to_dict("records"), points_near_road=near, capped=cap, buffer_m=C.SIM_ROUTE_BUFFER_M, gps_sd_m=sd, problems=problems,
                   labels="routes Measured (OpenStreetMap contributors, ODbL); passes per route and day, their even split over directions and branches, buffer and GPS error Assumed; real_potholes are data counts, no method was run")
    (out / "summary_56.json").write_text(json.dumps(summary, indent=2, default=lambda v: v.item() if hasattr(v, "item") else str(v)))

    print("\nSUMMARY (56)  CTA bus routes from OpenStreetMap  [routes Measured; camera passes Assumed]")
    print(f"map data of {summary['osm_time']}; {len(relations)} relations kept, {len(refs)} distinct route numbers (the CTA runs about {C.CHICAGO_BUS_EXPECTED_REFS[0]} to {C.CHICAGO_BUS_EXPECTED_REFS[1]} bus routes)")
    print("route numbers: " + plain(" ".join(refs)))
    print(f"{summary['relations_without_ref']} relations without a number, {len(dropped)} dropped as copies, {summary['relations_with_missing_ways']} with missing ways, {apart} of {len(info)} shapes with a gap, {len(outside)} outside the city")
    print(f"road within {C.SIM_ROUTE_BUFFER_M:g} m of a route: {km_on:,.0f} of {km_all:,.0f} km ({pct(T.share(km_on, km_all))}); route cells {int(route.sum()):,}")
    print(f"capped road pieces {pct(cap['capped_share'])}, passes lost {cap['passes_lost_share']:.2%}")
    print(by_class.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\ncamera passes per cell and day")
    print(passes.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    if len(real):
        print("\nreal potholes on the routes (counts only; cap_90 is the main case; Bengaluru simulated has 83.7% of route cell-days)")
        print(real.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n{'enough routes' if enough else 'STOP: only ' + str(len(refs)) + ' distinct route numbers, fewer than ' + str(C.CHICAGO_BUS_MIN_REFS) + '; do not go on to script 57'}")
    print(f"minutes {(time.time() - t0) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems and enough else "RESULT: look at the STOP and PROBLEM lines")


if __name__ == "__main__":
    main()

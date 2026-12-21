import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import demo as D
from irat import geo

CACHE_DIR = C.RAW / "osm_cache"
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def drive_box(lats, lons, margin_deg):
    lats, lons = np.asarray(lats, dtype=float), np.asarray(lons, dtype=float)
    if len(lats) == 0 or len(lats) != len(lons):
        raise ValueError("need the same number of latitudes and longitudes, at least one")
    if margin_deg < 0:
        raise ValueError("margin must not be negative")
    return (float(lons.min() - margin_deg), float(lats.min() - margin_deg), float(lons.max() + margin_deg), float(lats.max() + margin_deg))


def edge_pieces(geoms, highways, step_m):
    import shapely
    geoms = list(geoms)
    cols = ["lat", "lon", "length_m", "highway", "road_class", "edge"]
    if not geoms:
        return pd.DataFrame(columns=cols)
    lengths = np.array([geo.haversine_path_m(np.asarray(g.coords)[:, 1], np.asarray(g.coords)[:, 0]) for g in geoms], dtype=float)
    idx, mid, plen = geo.piece_positions(lengths, step_m)
    if len(idx) == 0:
        return pd.DataFrame(columns=cols)
    arr = np.empty(len(geoms), dtype=object)
    arr[:] = geoms
    pts = shapely.line_interpolate_point(arr[idx], mid / lengths[idx], normalized=True)
    cls = [geo.highway_class(h) for h in highways]
    return pd.DataFrame({"lat": shapely.get_y(pts), "lon": shapely.get_x(pts), "length_m": plen,
                         "highway": [cls[i][0] for i in idx], "road_class": [cls[i][1] for i in idx], "edge": idx})


def share_near(lat, lon, road_lat, road_lon, within_m):
    from scipy.spatial import cKDTree
    lat0, lon0 = float(np.mean(road_lat)), float(np.mean(road_lon))
    dist, _ = cKDTree(D.local_xy_m(road_lat, road_lon, lat0, lon0)).query(D.local_xy_m(lat, lon, lat0, lon0))
    return float((dist <= within_m).mean())


def download_edges(box):
    import osmnx as ox
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(CACHE_DIR)
    ox.settings.requests_timeout = 600
    ox.settings.log_console = False
    g = ox.graph_from_bbox(box, network_type="drive", simplify=True, retain_all=True, truncate_by_edge=True)
    e = ox.graph_to_gdfs(ox.convert.to_undirected(g), nodes=False).reset_index()
    return e, ox.__version__


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    t_all = time.time()
    drives = (C.DEMO_DRIVE,) + tuple(C.DEMO_EXTRA_DRIVES)
    fixes = {d: C.DEMO_DIR / f"pvs{d}_track.csv.gz" for d in drives}
    missing = [str(p) for p in fixes.values() if not p.exists()]
    if missing:
        sys.exit("Missing files (script 42 writes them): " + ", ".join(missing))
    fx = pd.concat([pd.read_csv(p, usecols=["lat", "lon"]) for p in fixes.values()])
    box = drive_box(fx["lat"], fx["lon"], C.DEMO_OSM_MARGIN_DEG)
    print(f"query box from the GPS fixes of drives {list(drives)} plus {C.DEMO_OSM_MARGIN_DEG} degrees: west {box[0]:.5f} south {box[1]:.5f} east {box[2]:.5f} north {box[3]:.5f}")

    if C.DEMO_ROADS.exists() and C.DEMO_ROADS_META.exists() and not args.refresh:
        pieces = pd.read_csv(C.DEMO_ROADS)
        meta = json.loads(C.DEMO_ROADS_META.read_text())
        print(f"saved roads from {meta['download_date']} (osmnx {meta['osmnx']}); use --refresh to download again")
    else:
        edges, version = download_edges(box)
        pieces = edge_pieces(edges["geometry"], edges["highway"], C.SIM_STEP_M)
        pieces.to_csv(C.DEMO_ROADS, index=False, compression="gzip")
        meta = dict(download_date=date.today().isoformat(), osmnx=version, network_type="drive", box=list(box), edges=int(len(edges)),
                    pieces=int(len(pieces)), road_km=float(pieces["length_m"].sum() / 1000.0),
                    labels="OSM geometry Measured (OpenStreetMap, ODbL); road class mapped from the OSM highway tag [Assumed]; piece step [Assumed]")
        D.write_json(C.DEMO_ROADS_META, meta)
        print(f"downloaded {len(edges):,} roads, saved {len(pieces):,} pieces to {C.DEMO_ROADS}")

    check(len(pieces) > 0, f"{len(pieces):,} road pieces")
    check(bool((pieces["length_m"] > 0).all()), "every piece has a positive length")
    check(set(pieces["road_class"]) <= set(C.TIER4_ROAD_VALUE), f"road classes are {sorted(set(pieces['road_class']))}")
    inside = pieces["lon"].between(box[0], box[2]) & pieces["lat"].between(box[1], box[3])
    check(float(inside.mean()) >= 0.9, f"{inside.mean():.1%} of the pieces lie inside the query box (roads that cross its edge are kept whole)")
    share = share_near(fx["lat"].to_numpy(), fx["lon"].to_numpy(), pieces["lat"].to_numpy(), pieces["lon"].to_numpy(), C.TIER4_SNAP_MAX_M)
    check(share >= C.DEMO_ROUTE_SHARE, f"{share:.1%} of the GPS fixes of the three drives lie within {C.TIER4_SNAP_MAX_M:g} m of a road piece (need {C.DEMO_ROUTE_SHARE:.0%})")

    km = pieces.groupby("road_class")["length_m"].sum() / 1000.0
    print("\nSUMMARY (45a)  OSM drive network around the PVS route  [OSM geometry Measured, road class Assumed]")
    print(f"downloaded {meta['download_date']}, osmnx {meta['osmnx']}, {len(pieces):,} pieces of about {C.SIM_STEP_M:g} m, {pieces['length_m'].sum() / 1000.0:.1f} km")
    for k, v in km.sort_values(ascending=False).items():
        print(f"  {k:<13} {v:7.1f} km")
    print(f"GPS fixes within {C.TIER4_SNAP_MAX_M:g} m of a road piece: {share:.1%}")
    print(f"\nminutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

"""
IRAT major project | Phase 4 | geometry helpers shared by the road and bus-route scripts.

Roads and bus shapes are cut into pieces of about config.SIM_STEP_M; each piece counts at its midpoint
(H3 cell, ward) with its own length, so lengths add up exactly to the line length.
"""
import math

import numpy as np


def haversine_path_m(lat, lon):
    """Length in metres of the path through the points (arrays)."""
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    if len(la) < 2:
        return 0.0
    a = np.sin(np.diff(la) / 2) ** 2 + np.cos(la[:-1]) * np.cos(la[1:]) * np.sin(np.diff(lo) / 2) ** 2
    return float((2 * 6371008.8 * np.arcsin(np.sqrt(np.minimum(1.0, a)))).sum())


def n_pieces(lengths, step):
    """Number of pieces each line is cut into: ceil(length / step), at least 1 for a line with length."""
    if step <= 0:
        raise ValueError("step must be positive")
    L = np.asarray(lengths, float)
    return np.where(L > 0, np.maximum(1, np.ceil(L / step - 1e-9)), 0).astype(int)


def piece_positions(lengths, step):
    """For lines of the given lengths: (line index, distance along the line of the piece midpoint, piece length)
    for every piece. Pieces of one line are equal; their lengths add up to the line length."""
    L = np.asarray(lengths, float)
    n = n_pieces(L, step)
    idx = np.repeat(np.arange(len(L)), n)
    start = np.repeat(np.cumsum(n) - n, n)
    within = np.arange(n.sum()) - start
    plen = np.repeat(np.divide(L, n, out=np.zeros_like(L), where=n > 0), n)
    return idx, (within + 0.5) * plen, plen


def hex_cells(lat, lon, res):
    """H3 cell (string) of every point."""
    import h3
    return [h3.latlng_to_cell(float(a), float(b), res) for a, b in zip(lat, lon)]


def assign_wards(lat, lon, wards_ll):
    """Ward number of every point (-1 = outside every ward). wards_ll: GeoDataFrame(ward_no, geometry) in
    EPSG:4326. A point on a shared border gets one ward only."""
    import geopandas as gpd
    pts = gpd.GeoDataFrame({"i": np.arange(len(lat))}, geometry=gpd.points_from_xy(lon, lat), crs=4326)
    hit = gpd.sjoin(pts, wards_ll[["ward_no", "geometry"]], how="left", predicate="within")
    hit = hit[~hit.index.duplicated()]
    w = hit["ward_no"].to_numpy()
    return np.where(np.isnan(w), -1, w).astype(int)


def highway_class(tag):
    """Simplified OSM 'highway' value. osmnx gives a list when parallel ways were merged: the most important
    one is kept. Returns (hw, road_class) with road_class in arterial / sub_arterial / other, the three classes
    of Fix My Street (Arterial, Sub-Arterial, Others) [Assumed mapping, OSM to BBMP]."""
    rank = ["motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary",
            "secondary_link", "tertiary", "tertiary_link", "unclassified", "residential", "living_street", "service"]
    tags = list(tag) if isinstance(tag, (list, tuple, set)) else [tag]
    tags = [str(t) for t in tags if t is not None and not (isinstance(t, float) and math.isnan(t))]
    known = [t for t in tags if t in rank]
    hw = min(known, key=rank.index) if known else (tags[0] if tags else "other")
    base = hw.replace("_link", "")
    if base in ("motorway", "trunk", "primary"):
        return hw, "arterial"
    if base in ("secondary", "tertiary"):
        return hw, "sub_arterial"
    return hw, "other"

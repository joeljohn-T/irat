import json

import numpy as np
import pandas as pd
import shapely

from irat import config as C
from irat import sim_passes as P
from irat.geo import highway_class, piece_positions

CLASSES = ("arterial", "sub_arterial", "other")
GROUPS = CLASSES + ("all",)
SUM_COLUMNS = tuple(f"{g}_{k}" for g in GROUPS for k in ("km", "covered_km"))


def haversine_m(lat1, lon1, lat2, lon2):
    la1, la2 = np.radians(np.asarray(lat1, float)), np.radians(np.asarray(lat2, float))
    dl = np.radians(np.asarray(lon2, float) - np.asarray(lon1, float))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin(dl / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(np.minimum(1.0, a)))


def lock_diff(old, new):
    a = json.loads(json.dumps(old))
    b = json.loads(json.dumps(new))
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def gtfs_pairs(stop_times, stops):
    st = stop_times[["trip_id", "stop_id", "stop_sequence"]]
    if st.duplicated(["trip_id", "stop_sequence"]).any():
        raise ValueError("a trip has two stops with the same stop_sequence")
    if not st["stop_id"].isin(stops["stop_id"]).all():
        raise ValueError("stop_times has a stop that is not in stops")
    if not stops["stop_id"].is_unique:
        raise ValueError("stop_id is not unique in stops")
    st = st.sort_values(["trip_id", "stop_sequence"], kind="stable")
    t, s = st["trip_id"].to_numpy(), st["stop_id"].to_numpy()
    same_trip = t[:-1] == t[1:]
    a, b = s[:-1][same_trip], s[1:][same_trip]
    same_stop = a == b
    pairs = pd.DataFrame({"stop_a": a[~same_stop], "stop_b": b[~same_stop]}).drop_duplicates().reset_index(drop=True)
    return pairs, dict(consecutive=int(len(a)), same_stop=int(same_stop.sum()), unique=int(len(pairs)), trips=int(len(np.unique(t))))


def pair_table(pairs, stops):
    c = stops.set_index("stop_id")[["stop_lat", "stop_lon"]]
    a, b = c.loc[pairs["stop_a"]], c.loc[pairs["stop_b"]]
    out = pairs.copy()
    out["lat_a"], out["lon_a"] = a["stop_lat"].to_numpy(), a["stop_lon"].to_numpy()
    out["lat_b"], out["lon_b"] = b["stop_lat"].to_numpy(), b["stop_lon"].to_numpy()
    out["straight_m"] = haversine_m(out["lat_a"], out["lon_a"], out["lat_b"], out["lon_b"])
    return out


def snap_to_nodes(node_x, node_y, x, y):
    from scipy.spatial import cKDTree
    d, i = cKDTree(np.column_stack([node_x, node_y])).query(np.column_stack([x, y]))
    return i.astype(np.int64), d


def road_edges(G):
    import osmnx as ox
    Gu = ox.convert.to_undirected(G)
    e = ox.graph_to_gdfs(Gu, nodes=False).reset_index()
    e = e[e.geometry.notna()].copy().reset_index(drop=True)
    e["road_class"] = [highway_class(h)[1] for h in e["highway"]]
    return e[["u", "v", "road_class", "geometry"]]


def directed_edges(G):
    import osmnx as ox
    nodes, edges = ox.graph_to_gdfs(G)
    edges = edges.reset_index()
    edges = edges[edges.geometry.notna()].reset_index(drop=True)
    return nodes, edges[["u", "v", "key", "length", "geometry"]]


def routing_graph(node_ids, u, v, w):
    from scipy.sparse import csr_matrix
    n = len(node_ids)
    index = pd.Index(node_ids)
    ui, vi = index.get_indexer(u), index.get_indexer(v)
    if (ui < 0).any() or (vi < 0).any():
        raise ValueError("an edge has an end that is not a node")
    w = np.maximum(np.asarray(w, float), 1e-3)
    order = np.argsort(w, kind="stable")
    key = ui.astype(np.int64) * n + vi
    _, first = np.unique(key[order], return_index=True)
    rows = order[first]
    rows = rows[ui[rows] != vi[rows]]
    mat = csr_matrix((w[rows], (ui[rows], vi[rows])), shape=(n, n))
    lookup = dict(zip((ui[rows].astype(np.int64) * n + vi[rows]).tolist(), rows.tolist()))
    return mat, lookup


def route_pairs(mat, src, dst, limits):
    from scipy.sparse.csgraph import dijkstra
    src, dst, limits = np.asarray(src, np.int64), np.asarray(dst, np.int64), np.asarray(limits, float)
    n = mat.shape[0]
    length = np.full(len(src), np.nan)
    paths = [None] * len(src)
    order = np.argsort(src, kind="stable")
    sorted_src = src[order]
    cuts = np.flatnonzero(np.r_[True, sorted_src[1:] != sorted_src[:-1], True])
    for a, b in zip(cuts[:-1], cuts[1:]):
        group = order[a:b]
        s = int(sorted_src[a])
        dist, pred = dijkstra(mat, directed=True, indices=s, return_predecessors=True, limit=float(limits[group].max()))
        for j in group:
            d = dist[dst[j]]
            if not np.isfinite(d) or d > limits[j]:
                continue
            nodes, cur = [int(dst[j])], int(dst[j])
            while cur != s and len(nodes) <= n:
                cur = int(pred[cur])
                nodes.append(cur)
            paths[j] = np.array(nodes[::-1], dtype=np.int64)
            length[j] = d
    return paths, length


def path_rows(path, lookup, n_nodes):
    if path is None or len(path) < 2:
        return np.zeros(0, np.int64)
    keys = path[:-1].astype(np.int64) * n_nodes + path[1:]
    return np.array([lookup[int(k)] for k in keys], dtype=np.int64)


def pair_status(snap_a, snap_b, straight_m, path_m, snap_limit, cap, add_m):
    snap_a, snap_b = np.asarray(snap_a, float), np.asarray(snap_b, float)
    straight_m, path_m = np.asarray(straight_m, float), np.asarray(path_m, float)
    status = np.full(len(snap_a), "routed", dtype=object)
    too_long = path_m > cap * straight_m + add_m
    status[np.isnan(path_m)] = "no path"
    status[too_long & ~np.isnan(path_m)] = "too winding"
    status[(snap_a > snap_limit) | (snap_b > snap_limit)] = "stop off network"
    return status


def used_rows(rows_per_pair, keep):
    chosen = [r for r, k in zip(rows_per_pair, keep) if k and len(r)]
    return np.unique(np.concatenate(chosen)) if chosen else np.zeros(0, np.int64)


def edge_points(geoms_utm, rows, spacing=P.SPACING_M):
    if len(rows) == 0:
        return np.zeros(0), np.zeros(0)
    xy, idx = shapely.get_coordinates(np.asarray(geoms_utm, dtype=object)[rows], return_index=True)
    px, py, _ = P.resample_lines(xy[:, 0], xy[:, 1], idx, spacing)
    return px, py


def covered_pieces(px, py, ox, oy, buffer_m, chunk=200000):
    from scipy.spatial import cKDTree
    ox, oy = np.asarray(ox, float), np.asarray(oy, float)
    if len(px) == 0:
        return np.zeros(len(ox), bool)
    tree = cKDTree(np.column_stack([px, py]))
    out = np.zeros(len(ox), bool)
    for a in range(0, len(ox), chunk):
        out[a:a + chunk] = tree.query_ball_point(np.column_stack([ox[a:a + chunk], oy[a:a + chunk]]), r=buffer_m, return_length=True) > 0
    return out


def make_pieces(geoms_utm, road_class, step):
    geoms = np.asarray(geoms_utm, dtype=object)
    length = shapely.length(geoms)
    good = length > 0
    geoms, cls, length = geoms[good], np.asarray(road_class, dtype=object)[good], length[good]
    idx, along, plen = piece_positions(length, step)
    mids = shapely.line_interpolate_point(geoms[idx], along)
    x, y = shapely.get_coordinates(mids).T
    return pd.DataFrame({"x": x, "y": y, "road_class": cls[idx], "length_m": plen})


def group_masks(road_class):
    rc = np.asarray(road_class, dtype=object)
    return {**{c: rc == c for c in CLASSES}, "all": np.ones(len(rc), bool)}


def class_table(road_class, length_m, covered):
    length_m, covered = np.asarray(length_m, float), np.asarray(covered, bool)
    rows = []
    for g, m in group_masks(road_class).items():
        km = length_m[m].sum() / 1000.0
        cov = length_m[m & covered].sum() / 1000.0
        rows.append(dict(group=g, road_km=km, covered_km=cov, share=cov / km if km > 0 else np.nan))
    return pd.DataFrame(rows)


def cell_matrix(cell, road_class, length_m, covered):
    codes, uniq = pd.factorize(pd.Series(np.asarray(cell, dtype=object)))
    length_m, covered = np.asarray(length_m, float), np.asarray(covered, bool)
    M = np.zeros((len(uniq), len(SUM_COLUMNS)))
    for k, (g, m) in enumerate(group_masks(road_class).items()):
        M[:, 2 * k] = np.bincount(codes[m], weights=length_m[m], minlength=len(uniq)) / 1000.0
        M[:, 2 * k + 1] = np.bincount(codes[m & covered], weights=length_m[m & covered], minlength=len(uniq)) / 1000.0
    return M


def cell_bootstrap(M, n_boot, seed):
    n = M.shape[0]
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=n_boot)
    return counts @ M


def shares_from_sums(S):
    S = np.asarray(S, float)
    S = S if S.ndim == 2 else S[None, :]
    km, cov = S[:, 0::2], S[:, 1::2]
    return np.divide(cov, km, out=np.full(km.shape, np.nan), where=km > 0)


def contrasts(shares):
    a, s, o = shares[:, 0], shares[:, 1], shares[:, 2]
    return {"arterial_minus_sub_arterial": a - s, "sub_arterial_minus_other": s - o, "arterial_minus_other": a - o}


def class_pattern(d_as, d_so):
    if any(np.isnan(v) for v in (*d_as[:2], *d_so[:2])):
        return "NOT COMPUTED"
    if d_as[0] > 0 and d_so[0] > 0:
        return "FALLS WITH ROAD CLASS"
    if d_as[1] < 0 and d_so[1] < 0:
        return "RISES WITH ROAD CLASS"
    return "MIXED"


def city_verdict(ref_pattern, other_pattern):
    if ref_pattern != "FALLS WITH ROAD CLASS":
        return "NO REFERENCE PATTERN"
    if other_pattern == "FALLS WITH ROAD CLASS":
        return "HOLDS"
    if other_pattern == "NOT COMPUTED":
        return "NOT COMPUTED"
    return "DOES NOT HOLD"


def bengaluru_pieces(pieces, trips):
    if len(pieces) != len(trips) or not (pieces["piece_id"].to_numpy() == trips["piece_id"].to_numpy()).all():
        raise ValueError("road pieces and piece_trips are in a different order")
    on = (trips[["T_wd", "T_sat", "T_sun"]].to_numpy(float).sum(axis=1) > 0)
    return pd.DataFrame({"cell": pieces["cell_res8"].to_numpy(), "road_class": pieces["road_class"].to_numpy(),
                         "length_m": pieces["length_m"].to_numpy(float), "covered": on})


def circuity(path_m, straight_m, routed):
    path_m, straight_m, routed = np.asarray(path_m, float), np.asarray(straight_m, float), np.asarray(routed, bool)
    m = routed & (straight_m > 0)
    return path_m[m] / straight_m[m]

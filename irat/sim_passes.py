"""
IRAT major project | Phase 4 | virtual bus passes: which potholes a bus can see, how many equipped buses pass a
cell each day, and what the camera reports. Plain functions of their inputs and a seed (script 20 builds and
checks the tables, scripts 21 and 22 call simulate_passes).

Model (every choice is written down in scripts/20_sim_passes.py):
  - a trip is equipped with probability `share`, independently [Assumed]; passes through a cell = Binomial(trips, share)
  - a pothole is seen by a pass if the pass's shape lies within the buffer of the pothole's road piece; the share of
    the cell's passes that cover pothole j is T_j / N_c (trips covering the piece over trips crossing the cell)
  - each covered pass detects the pothole with probability d; a detection is reported in the cell of the pothole's
    position plus GPS error (stay probability, or the most likely other cell)
  - a pass also raises a false alarm with probability q = 1 - exp(-r x L), L = mean length of route in the cell
"""
import itertools

import numpy as np
import pandas as pd

from irat import config as C

SPACING_M = 12.5            # shape points are placed this far apart; with a 15 m buffer a pass is never missed along the road
JITTER_K = 16               # GPS error samples per road piece


def day_types(start_date, days):
    """0 = weekday, 1 = Saturday, 2 = Sunday for every simulated day."""
    dow = pd.date_range(start_date, periods=days, freq="D").day_of_week.to_numpy()
    return np.where(dow < 5, 0, np.where(dow == 5, 1, 2))


def resample_lines(x, y, line_key, spacing=SPACING_M):
    """Points along polylines, at most `spacing` apart. x, y: vertices in metres; line_key: id of the line of each vertex
    (vertices of one line are consecutive). Every vertex of a segment start is kept; the last vertex of each line is added.
    Returns (px, py, point_line_key)."""
    x, y, k = np.asarray(x, float), np.asarray(y, float), np.asarray(line_key)
    same = k[:-1] == k[1:]
    sx, sy, ex, ey, sk = x[:-1][same], y[:-1][same], x[1:][same], y[1:][same], k[:-1][same]
    n = np.maximum(1, np.ceil(np.hypot(ex - sx, ey - sy) / spacing - 1e-9)).astype(int)
    seg = np.repeat(np.arange(len(n)), n)
    frac = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n, n)
    px = sx[seg] + frac * (ex - sx)[seg]
    py = sy[seg] + frac * (ey - sy)[seg]
    last = np.r_[k[1:] != k[:-1], True]
    return np.r_[px, x[last]], np.r_[py, y[last]], np.r_[sk[seg], k[last]]


def piece_trips(px, py, shape_code, trips, ox, oy, buffer_m, chunk=20000, return_pairs=False):
    """Trips per day type of the distinct shapes that pass within buffer_m of each road piece midpoint.
    px, py, shape_code: shape points (code = row in trips); trips: (n_shapes, 3); ox, oy: piece midpoints."""
    from scipy.spatial import cKDTree
    tree = cKDTree(np.column_stack([px, py]))
    n_shapes = trips.shape[0]
    T = np.zeros((len(ox), 3))
    pair_p, pair_s = [], []
    for a in range(0, len(ox), chunk):
        hits = tree.query_ball_point(np.column_stack([ox[a:a + chunk], oy[a:a + chunk]]), r=buffer_m)
        lens = np.fromiter((len(h) for h in hits), int, len(hits))
        if lens.sum() == 0:
            continue
        flat = np.fromiter(itertools.chain.from_iterable(hits), int, int(lens.sum()))
        local = np.repeat(np.arange(len(hits)), lens)
        key = np.unique(local.astype(np.int64) * n_shapes + shape_code[flat])      # one row per (piece, shape)
        pl, sh = key // n_shapes, key % n_shapes
        for j in range(3):
            T[a:a + len(hits), j] = np.bincount(pl, weights=trips[sh, j], minlength=len(hits))
        pair_p.append(pl + a)
        pair_s.append(sh)
    if return_pairs:
        return T, (np.concatenate(pair_p) if pair_p else np.zeros(0, np.int64)), (np.concatenate(pair_s) if pair_s else np.zeros(0, np.int64))
    return T


def cell_passes(shape_cells, shape_trips, extra_pairs=None):
    """Per cell: trips per day type that cross it (each shape once) and the trip-weighted mean length of route in the
    cell. shape_cells: shape_id, cell, length_m (rows per ward are summed); shape_trips: shape_id, trips_weekday/sat/sun.
    extra_pairs: optional DataFrame(shape_id, cell) of shapes that pass within the buffer of a road piece of the cell
    without a route point in it (a bus close to the cell edge); they count as passes of the cell and have no length of
    their own, so Lbar uses only the shapes with length. Cells that only have such shapes get Lbar = nan."""
    sc = shape_cells.groupby(["shape_id", "cell"], as_index=False)["length_m"].sum()
    if extra_pairs is not None and len(extra_pairs):
        ex = extra_pairs[["shape_id", "cell"]].drop_duplicates().merge(sc[["shape_id", "cell"]], how="left", on=["shape_id", "cell"], indicator=True)
        ex = ex[ex["_merge"] == "left_only"][["shape_id", "cell"]]
        sc = pd.concat([sc, ex.assign(length_m=np.nan)], ignore_index=True)
    sc = sc.merge(shape_trips[["shape_id", "trips_weekday", "trips_sat", "trips_sun"]], on="shape_id", how="inner")
    sc["w"] = sc["trips_weekday"] + sc["trips_sat"] + sc["trips_sun"]
    sc["wl"] = sc["w"] * sc["length_m"]
    sc["w_len"] = np.where(sc["length_m"].notna(), sc["w"], 0.0)
    g = sc.groupby("cell").agg(N_wd=("trips_weekday", "sum"), N_sat=("trips_sat", "sum"), N_sun=("trips_sun", "sum"),
                               w=("w_len", "sum"), wl=("wl", "sum"), l_mean=("length_m", "mean"))
    g["Lbar_m"] = np.where(g["w"] > 0, g["wl"] / g["w"].where(g["w"] > 0, 1), g["l_mean"])
    out = g[["N_wd", "N_sat", "N_sun", "Lbar_m"]].reset_index()
    for c in ("N_wd", "N_sat", "N_sun"):
        out[c] = out[c].round().astype(int)
    return out


def jitter_stay(lat, lon, own_cell, sd_m, res, utm_epsg, k=JITTER_K, seed=7):
    """GPS error: for each piece the share of k noisy positions that stay in the piece's own cell, and the cell that
    takes most of the others (None when all stay). sd_m: standard deviation per axis in metres."""
    from pyproj import Transformer
    from irat.geo import hex_cells
    n = len(lat)
    if sd_m <= 0 or n == 0:
        return np.ones(n), np.array([None] * n, dtype=object)
    to_utm = Transformer.from_crs(4326, utm_epsg, always_xy=True)
    to_ll = Transformer.from_crs(utm_epsg, 4326, always_xy=True)
    x, y = to_utm.transform(np.asarray(lon, float), np.asarray(lat, float))
    rng = np.random.default_rng(seed)
    xs = np.repeat(x, k) + rng.normal(0, sd_m, n * k)
    ys = np.repeat(y, k) + rng.normal(0, sd_m, n * k)
    lo, la = to_ll.transform(xs, ys)
    cells = np.array(hex_cells(la, lo, res), dtype=object).reshape(n, k)
    own = np.asarray(own_cell, dtype=object)[:, None]
    stay = (cells == own).mean(axis=1)
    alt = np.array([None] * n, dtype=object)
    for i in np.flatnonzero(stay < 1.0):
        other = [c for c in cells[i] if c != own[i, 0]]
        alt[i] = max(set(other), key=other.count)
    return stay, alt


def build_coverage(res, piece_cell, piece_T, cell_table, stay, alt_cell):
    """Everything simulate_passes needs for one resolution. piece_cell: cell of each road piece; piece_T: (n, 3) trips
    covering each piece; cell_table: output of cell_passes; stay/alt_cell: output of jitter_stay."""
    cells = pd.Index(pd.unique(np.concatenate([cell_table["cell"].to_numpy(dtype=object), np.asarray(piece_cell, dtype=object),
                                               np.asarray([a for a in alt_cell if a is not None], dtype=object)])))
    ct = cell_table.set_index("cell").reindex(cells)
    N = np.nan_to_num(ct[["N_wd", "N_sat", "N_sun"]].to_numpy(float)).T.astype(np.int64)        # (3, ncell)
    Lbar = np.nan_to_num(ct["Lbar_m"].to_numpy(float))
    pc = cells.get_indexer(np.asarray(piece_cell, dtype=object))
    ac = np.where(pd.isna(alt_cell), -1, cells.get_indexer(np.asarray(alt_cell, dtype=object)))
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(N[:, pc].T > 0, np.minimum(1.0, piece_T / np.maximum(N[:, pc].T, 1)), 0.0)    # (npieces, 3)
    return dict(res=res, cells=cells, N=N, Lbar_m=Lbar, piece_cell=pc, f=f, stay=np.asarray(stay, float), alt=ac.astype(int))


def simulate_passes(seed, truth, cov, share=None, d=None, fa_per_km=None, repeat_share=None, repeat_p=None,
                    start_date=None, days=None, d_each=None, fa_by_day=None):
    """One simulated year of passes over the potholes in `truth` (output of sim_truth.make_truth).
    Returns dict: n_pass, n_seen, n_events (days x cells int32) and diagnostics.
      n_pass   equipped passes through the cell (plus passes whose detection was reported here because of GPS error)
      n_seen   of these, passes with at least one detection (real or false) reported in the cell
      n_events detections reported in the cell (what the minor project's method counts)"""
    share = C.SIM_EQUIPPED_SHARE if share is None else share
    d = C.SIM_DETECT_PER_PASS if d is None else d
    fa = C.SIM_FA_PER_KM if fa_per_km is None else fa_per_km
    rep_s = C.SIM_REPEAT_FA_SHARE if repeat_share is None else repeat_share
    rep_p = C.SIM_REPEAT_FA_P if repeat_p is None else repeat_p
    start = C.SIM_START_DATE if start_date is None else start_date
    days = C.SIM_DAYS if days is None else days
    rng = np.random.default_rng([seed, 20])
    ncell = len(cov["cells"])
    dtype = day_types(start, days)
    q = 1.0 - np.exp(-fa * cov["Lbar_m"] / 1000.0)
    rep = (rng.random(ncell) < rep_s) & (cov["N"].sum(axis=0) > 0)
    qeff = 1.0 - (1.0 - q) * (1.0 - rep_p * rep)

    pc = cov["piece_cell"][truth["piece_idx"].to_numpy()]
    fall = cov["f"][truth["piece_idx"].to_numpy()]
    on = fall.max(axis=1) > 0
    appear, repair = truth["appear_day"].to_numpy()[on], truth["repair_day"].to_numpy()[on]
    pc, fall = pc[on], fall[on]
    stay, alt = cov["stay"][truth["piece_idx"].to_numpy()][on], cov["alt"][truth["piece_idx"].to_numpy()][on]

    if d_each is not None:
        d_each = np.asarray(d_each, float)
        if d_each.shape != (len(truth),) or not ((d_each >= 0) & (d_each <= 1)).all():
            raise ValueError("d_each needs one chance between 0 and 1 per pothole")
        d_each = d_each[on]
    if fa_by_day is not None and (np.shape(fa_by_day) != (days, ncell) or not (np.asarray(fa_by_day) >= 0).all()):
        raise ValueError("fa_by_day needs one rate of at least 0 per day and cell")

    n_pass = np.zeros((days, ncell), np.int32)
    n_seen = np.zeros((days, ncell), np.int32)
    n_events = np.zeros((days, ncell), np.int32)
    diag = dict(pothole_passes=0, pothole_detections=0, false_events=0, spilled=0, on_route_potholes=int(on.sum()), potholes=len(truth))
    for t in range(days):
        k = dtype[t]
        n = rng.binomial(cov["N"][k], share)
        ex = np.flatnonzero((appear <= t) & (repair > t))
        cj = pc[ex]
        nj = rng.binomial(n[cj], fall[ex, k]) if len(ex) else np.zeros(0, int)
        det = rng.binomial(nj, d if d_each is None else d_each[ex]) if len(ex) else np.zeros(0, int)
        spill = rng.binomial(det, 1.0 - stay[ex]) if len(ex) else np.zeros(0, int)
        has_alt = alt[ex] >= 0
        spill = np.where(has_alt, spill, 0)
        D = np.bincount(cj, weights=det - spill, minlength=ncell).astype(np.int64)
        with np.errstate(divide="ignore", invalid="ignore"):
            p_occ = np.where(n > 0, 1.0 - (1.0 - 1.0 / np.maximum(n, 1)) ** D, 0.0)
        real_seen = np.clip(rng.binomial(n, p_occ), np.minimum(D, 1), np.minimum(D, n))
        if fa_by_day is not None:
            q_day = 1.0 - np.exp(-fa_by_day[t] * cov["Lbar_m"] / 1000.0)
            qeff = 1.0 - (1.0 - q_day) * (1.0 - rep_p * rep)
        fe = rng.binomial(n, qeff)
        ff = np.zeros(ncell, np.int64)
        m = fe > 0                                                       # false events on passes without a real detection
        ff[m] = rng.hypergeometric(n[m] - real_seen[m], real_seen[m], fe[m])
        seen, events, npass = real_seen + ff, D + fe, n.astype(np.int64)
        if spill.sum():
            sp = np.bincount(alt[ex][has_alt], weights=spill[has_alt], minlength=ncell).astype(np.int64)
            seen, events, npass = seen + sp, events + sp, npass + sp
        n_pass[t], n_seen[t], n_events[t] = npass, seen, events
        diag["pothole_passes"] += int(nj.sum())
        diag["pothole_detections"] += int(det.sum())
        diag["false_events"] += int(fe.sum())
        diag["spilled"] += int(spill.sum())
    return dict(n_pass=n_pass, n_seen=n_seen, n_events=n_events, q=q, qeff=qeff, repeat_cells=rep, diag=diag)


def load_coverage(res, sd, pieces, sim_dir):
    """Coverage of one resolution from the tables script 20 saved. pieces: road_pieces table (piece_id, cell_res{res})."""
    from pathlib import Path
    sim_dir = Path(sim_dir)
    T = pd.read_csv(sim_dir / "piece_trips.csv.gz")
    assert (T["piece_id"].to_numpy() == pieces["piece_id"].to_numpy()).all(), "piece order differs from piece_trips"
    ct = pd.read_csv(sim_dir / f"cover_cells_res{res}.csv.gz")
    ct["Lbar_m"] = ct["Lbar_m"].fillna(float(ct["Lbar_m"].median()))
    jit = pd.read_csv(sim_dir / f"jitter_res{res}_sd{sd:g}.csv.gz")
    stay = np.ones(len(pieces))
    alt = np.array([None] * len(pieces), dtype=object)
    pos = pd.Series(np.arange(len(pieces)), index=pieces["piece_id"].to_numpy()).reindex(jit["piece_id"]).to_numpy()
    stay[pos] = jit["stay"].to_numpy()
    alt[pos] = jit["alt_cell"].to_numpy(dtype=object)
    alt = np.where(pd.isna(alt), None, alt)
    return build_coverage(res, pieces[f"cell_res{res}"].to_numpy(dtype=object), T[["T_wd", "T_sat", "T_sun"]].to_numpy(float), ct, stay, alt)

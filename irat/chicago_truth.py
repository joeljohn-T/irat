from pathlib import Path

import numpy as np
import pandas as pd

from irat import config as C
from irat import sim_map as M
from irat.geo import hex_cells

RAW_COLUMNS = ["sr_number", "created_date", "closed_date", "status", "origin", "duplicate", "latitude", "longitude"]
PATCH_COLUMNS = ["request_date", "completion_date", "number_of_potholes_filled_on_block", "latitude", "longitude"]
KEPT = "kept"
REASONS = ("no_created_date", "canceled", "never_closed", "other_status", "flagged_duplicate", "completed_without_closing_date", "closed_before_created",
           "exact_duplicate", "no_coordinates", "outside_box", "closed_within_1_day", "no_road_cell", KEPT)
DAY_S = 86400.0
MAIN_CASE = "cap_90"
CASES = {MAIN_CASE: C.CHICAGO_LONG_OPEN_DAYS, "as_recorded": None, "cap_30": C.CHICAGO_SHORT_CAP_DAYS}
MAIN_ROADS = ("primary", "secondary", "tertiary")


def share(a, b):
    return None if not b else float(a) / float(b)


def month_list(first, last):
    return [str(p) for p in pd.period_range(first, last, freq="M")]


def read_months(folder, months, columns):
    frames, gone = [], []
    for m in months:
        path = Path(folder) / f"{m}.csv.gz"
        if not path.exists():
            gone.append(m)
            continue
        frames.append(pd.read_csv(path, dtype=str, usecols=columns).assign(file_month=m))
    if not frames:
        return pd.DataFrame(columns=columns + ["file_month"]), gone
    return pd.concat(frames, ignore_index=True), gone


def dates(text):
    return pd.to_datetime(text, format="ISO8601", errors="coerce")


def parse_reports(raw):
    out = pd.DataFrame({"sr_number": raw["sr_number"], "origin": raw["origin"], "status": raw["status"].astype("string").str.strip().fillna(""),
                        "flagged": raw["duplicate"].astype("string").str.strip().str.lower().eq("true").fillna(False).to_numpy(bool),
                        "created": dates(raw["created_date"]), "closed": dates(raw["closed_date"]),
                        "lat": pd.to_numeric(raw["latitude"], errors="coerce"), "lon": pd.to_numeric(raw["longitude"], errors="coerce")})
    out["open_days"] = (out["closed"] - out["created"]).dt.total_seconds() / DAY_S
    out["year"] = out["created"].dt.year
    return out


def usable_coordinates(lat, lon):
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    return np.isfinite(lat) & np.isfinite(lon) & (lat != 0) & (lon != 0)


def inside_box(lat, lon, box):
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    return (lat >= box[0]) & (lat <= box[1]) & (lon >= box[2]) & (lon <= box[3])


def drop_reasons(rep, road_cells, box=C.CHICAGO_BOX, min_open_days=C.CHICAGO_TRUTH_MIN_OPEN_DAYS, res=C.H3_RESOLUTION):
    reason = np.full(len(rep), "", dtype=object)

    def put(mask, name):
        reason[(reason == "") & np.asarray(mask, bool)] = name

    put(rep["created"].isna(), "no_created_date")
    put(rep["status"] == "Canceled", "canceled")
    put(rep["status"] == "Open", "never_closed")
    put(rep["status"] != "Completed", "other_status")
    put(rep["flagged"], "flagged_duplicate")
    put(rep["closed"].isna(), "completed_without_closing_date")
    put(rep["open_days"] < 0, "closed_before_created")
    left = reason == ""
    twice = np.zeros(len(rep), bool)
    sub = rep[left]
    twice[left] = (sub["sr_number"].duplicated() | sub.duplicated(["created", "closed", "lat", "lon"])).to_numpy()
    put(twice, "exact_duplicate")
    good = usable_coordinates(rep["lat"], rep["lon"])
    put(~good, "no_coordinates")
    put(~inside_box(rep["lat"], rep["lon"], box), "outside_box")
    put(rep["open_days"] <= min_open_days, "closed_within_1_day")
    cell = np.array([None] * len(rep), dtype=object)
    left = np.flatnonzero(reason == "")
    cell[left] = hex_cells(rep["lat"].to_numpy()[left], rep["lon"].to_numpy()[left], res)
    known = set(road_cells)
    put([c not in known for c in cell], "no_road_cell")
    put(np.ones(len(rep), bool), KEPT)
    return reason, cell


def drop_table(year, reason, years):
    t = pd.crosstab(pd.Series(np.asarray(year), name="year"), pd.Series(np.asarray(reason), name="reason"))
    t = t.reindex(index=list(years), columns=list(REASONS), fill_value=0)
    t.insert(0, "reports", t.sum(axis=1))
    return t.reset_index()


def to_metres(lat, lon, epsg=C.UTM_CHICAGO):
    from pyproj import Transformer
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.column_stack([x, y])


def nearest_piece(lat, lon, piece_lat, piece_lon, epsg=C.UTM_CHICAGO):
    from scipy.spatial import cKDTree
    if len(piece_lat) == 0:
        raise ValueError("no road pieces")
    if len(lat) == 0:
        return np.zeros(0, int), np.zeros(0)
    dist, idx = cKDTree(to_metres(piece_lat, piece_lon, epsg)).query(to_metres(lat, lon, epsg))
    return idx.astype(int), dist


def road_gap(lat, lon, pieces, epsg=C.UTM_CHICAGO, classes=MAIN_ROADS):
    main = pieces["feature_class"].isin(classes).to_numpy()
    out = []
    for m in (main, ~main):
        p = pieces[m]
        out.append(nearest_piece(lat, lon, p["lat"], p["lon"], epsg)[1] if len(p) else np.full(len(lat), np.inf))
    return out[0], out[1]


def capped_date(created, closed, days):
    created, closed = pd.to_datetime(pd.Series(np.asarray(created))), pd.to_datetime(pd.Series(np.asarray(closed)))
    if days is None:
        return closed
    if days < 1 or days != int(days):
        raise ValueError("the cap must be a whole number of days, at least 1")
    return closed.where(closed <= created + pd.Timedelta(days=int(days)), created + pd.Timedelta(days=int(days)))


def repair_dates(table, case=MAIN_CASE):
    return capped_date(table["created_date"], table["closed_date"], CASES[case])


def closing_months(closed, open_days, last_day, long_days=C.CHICAGO_LONG_OPEN_DAYS):
    d = pd.DataFrame({"day": pd.to_datetime(pd.Series(np.asarray(closed))), "long": np.asarray(open_days, float) > long_days})
    end = pd.Timestamp(last_day) + pd.Timedelta(days=int(long_days))
    d = d[d["day"] <= end]
    g = d.groupby(d["day"].dt.strftime("%Y-%m")).agg(closings=("long", "size"), long_closings=("long", "sum")).rename_axis("month").reset_index()
    g["all_closings_complete"] = g["month"] <= pd.Timestamp(last_day).strftime("%Y-%m")
    g["long_share"] = np.where(g["all_closings_complete"], g["long_closings"] / g["closings"], np.nan)
    return g


def share_by_open_time(open_days, hit, bins=C.CHICAGO_PATCH_BINS):
    x, h = np.asarray(open_days, float), np.asarray(hit, bool)
    rows = []
    for lo, hi in zip(bins, tuple(bins[1:]) + (np.inf,)):
        m = (x > lo) & (x <= hi)
        rows.append(dict(open_days=f"{lo:g} to {hi:g}" if np.isfinite(hi) else f"over {lo:g}", from_days=lo, potholes=int(m.sum()), patch_record_share=share(h[m].sum(), m.sum())))
    return pd.DataFrame(rows)


def first_drop(table, part=C.CHICAGO_PATCH_DROP):
    base = table["patch_record_share"].iloc[0]
    if base is None or not np.isfinite(base) or base <= 0:
        return None
    low = table[table["patch_record_share"].astype(float) < part * base]
    return None if low.empty else float(low["from_days"].iloc[0])


def closing_days(closed, open_days, last_day, window=C.CHICAGO_BATCH_WINDOW, long_days=C.CHICAGO_LONG_OPEN_DAYS):
    d = pd.DataFrame({"day": pd.to_datetime(pd.Series(np.asarray(closed))).dt.normalize(), "open": np.asarray(open_days, float)})
    d = d[d["day"] <= pd.Timestamp(last_day)]
    if d.empty:
        return pd.DataFrame(columns=["day", "closings", "median_open_days", "long_share", "usual", "ratio"])
    g = d.assign(long=d["open"] > long_days).groupby("day").agg(closings=("open", "size"), median_open_days=("open", "median"), long_share=("long", "mean"))
    g["usual"] = g["closings"].rolling(window, center=True, min_periods=1).median()
    g["ratio"] = g["closings"] / g["usual"]
    return g.reset_index()


def batch_days(table, ratio=C.CHICAGO_BATCH_RATIO, min_closings=C.CHICAGO_BATCH_MIN_CLOSINGS, long_share=C.CHICAGO_BATCH_LONG_SHARE):
    hit = (table["ratio"] >= ratio) & (table["closings"] >= min_closings) & (table["long_share"] >= long_share)
    return table[hit].reset_index(drop=True)


def overlap_share(group, start, end):
    d = pd.DataFrame({"g": np.asarray(group), "a": np.asarray(start), "b": np.asarray(end)}).sort_values(["g", "a", "b"], kind="stable")
    if d.empty:
        return None
    latest = d.groupby("g")["b"].cummax().groupby(d["g"]).shift()
    return float((d["a"] < latest).mean())


def year_days(year):
    return 366 if pd.Timestamp(f"{year}-01-01").is_leap_year else 365


def year_truth(table, year, case=MAIN_CASE, repair=None):
    first = pd.Timestamp(f"{year}-01-01")
    a = (pd.to_datetime(table["created_date"]) - first).dt.days.to_numpy()
    end = repair_dates(table, case) if repair is None else pd.to_datetime(pd.Series(np.asarray(repair)))
    b = (end - first).dt.days.to_numpy()
    on = (a < year_days(year)) & (b > 0) & (b > a)
    return pd.DataFrame({"piece_idx": table["piece_idx"].to_numpy()[on], "appear_day": np.maximum(a[on], 0), "repair_day": b[on],
                         "initial": a[on] < 0, "row": np.flatnonzero(on)})


def year_counts(truth, cell_idx, year, ncell):
    return M.cell_counts(truth["appear_day"].to_numpy(), truth["repair_day"].to_numpy(), np.asarray(cell_idx), year_days(year), ncell)


def key_shares(count, cells=None):
    c = count if cells is None else count[:, np.asarray(cells, bool)]
    if c.size == 0:
        return dict(cells=c.shape[1], cells_ever=None, cell_days=None, standing_per_day=None)
    held = c > 0
    return dict(cells=int(c.shape[1]), cells_ever=float(held.any(axis=0).mean()), cell_days=float(held.mean()), standing_per_day=float(c.sum(axis=1).mean()))


def quantiles(x, qs=(0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    out = dict(n=int(len(x)))
    for q in qs:
        out[f"p{round(q * 100):02d}"] = float(np.quantile(x, q)) if len(x) else None
    out["max"] = float(x.max()) if len(x) else None
    return out


def parse_patched(raw):
    out = pd.DataFrame({"done": dates(raw["completion_date"]), "holes": pd.to_numeric(raw["number_of_potholes_filled_on_block"], errors="coerce"),
                        "lat": pd.to_numeric(raw["latitude"], errors="coerce"), "lon": pd.to_numeric(raw["longitude"], errors="coerce")})
    return out[usable_coordinates(out["lat"], out["lon"]) & out["done"].notna()].reset_index(drop=True)


def seconds(t):
    return (pd.to_datetime(pd.Series(np.asarray(t))) - pd.Timestamp("2000-01-01")).dt.total_seconds().to_numpy(float)


def patch_match(xy, closed, patch_xy, done, within_m=C.CHICAGO_PATCH_WITHIN_M, within_days=C.CHICAGO_PATCH_WITHIN_DAYS):
    from scipy.spatial import cKDTree
    gap = np.full(len(xy), np.inf)
    if len(xy) == 0 or len(patch_xy) == 0:
        return np.zeros(len(xy), bool), gap
    s, p = seconds(closed), seconds(done)
    hits = cKDTree(patch_xy).query_ball_point(xy, r=within_m)
    for i, h in enumerate(hits):
        if h:
            gap[i] = np.abs(p[h] - s[i]).min()
    return gap <= within_days * DAY_S, gap


def load_truth(path=C.CHICAGO_TRUTH_FILE):
    t = pd.read_csv(path, low_memory=False)
    return t.assign(created_date=dates(t["created_date"]), closed_date=dates(t["closed_date"]))

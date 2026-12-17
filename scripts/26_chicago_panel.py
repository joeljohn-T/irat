# ---------------------------------------------------------------------------
# IRAT major project | Phase 5 (prediction) | Tier 3 | script 26
#
# WHAT IT DOES
#   Builds the Chicago prediction panel (one row per road cell and month) that the baselines (script 27) and
#   the graph model (script 28) use (Phase 5 design sections 3, 4, 5 and 15). Nothing is modelled here.
#   1. Reports. Saved 311 files of script 23, read and parsed with script 23's functions. Dropped: old-file
#      "- Dup" statuses, then old-file exact duplicate rows, then repeated request numbers (first kept), new-file
#      duplicates and Canceled. Stitched at the last old day with script 24's stitched_reports (which also drops
#      reports without usable coordinates). Every dropped report is counted by rule and by year.
#   2. Cells: all road cells of script 24. Reports in cells without a road are dropped and counted. The panel
#      starts at config.CHICAGO_PANEL_FIRST_MONTH. Gap months (config.CHICAGO_GAP_MONTHS) are EMPTY, not zero,
#      in the history and are never a target.
#   3. Features of a row use months up to t only:
#        history      count in t, t-1, t-2; mean of the last 3 and 12 months (months that exist); count in t-11
#                     (the same calendar month as the target, one year before); months since the last report
#        neighbours   the same seven, averaged over the cells linked to this one in the script 24 graph
#        weather      rain, heavy-rain days and freeze-thaw days in month t (script 25)
#        road         km per class in the cell (six classes; OSM's drive network holds no alleys)
#        calendar     month of year of t
#      Target: y_count = reports in month t+1, y_any = 1 if y_count is at least 1.
#   4. Split by the TARGET month: train 2012 to config.TRAIN_END, val config.VAL_YEAR, test config.TEST_YEARS,
#      held_back after that. in_report_universe marks the cells with a report in 2012-2020; it is used to report
#      base rates and is NOT a feature.
#   5. Leakage check on the real data: every count and weather value after a cut month is replaced by a planted
#      value and the features up to the cut month must not change.
#   Writes data/processed/chicago/panel_res9_monthly.csv.gz (not in Git) and results/phase5_26_panel/:
#     summary_26.json, split_stats_26.csv, report_waterfall_26.csv
#
# HOW TO RUN (laptop, D:\irat-major, inside .venv)
#   Scripts 23, 24 and 25 must have run. No internet needed.
#   python scripts\26_chicago_panel.py              about 3 to 6 minutes [Assumed]
#   python -m pytest tests\test_chicago_panel.py -q
#
# EXPECTED
#   5,329 cells; train 106 target months (564,874 rows), val 12 (63,948), test 36 (191,844), held_back 23
#   (122,567); the yearly report counts add up to script 23's stitched series once every dropped report is put
#   back; no feature changes when later months are changed; then ALL CHECKS PASSED.
#
# PASTE BACK
#   Everything from "SUMMARY (26)" to the end.
# ---------------------------------------------------------------------------
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C  # noqa: E402
from irat.geo import hex_cells  # noqa: E402


def load_script(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


m23 = load_script("chicago23", "23_chicago_data_check.py")
m24 = load_script("roads24", "24_chicago_roads_cells.py")

OUT_DIR = C.PROCESSED / "chicago"
RES_DIR = C.RESULTS / "phase5_26_panel"
PANEL_PATH = OUT_DIR / f"panel_res{C.H3_RESOLUTION}_monthly.csv.gz"
ROAD_CLASSES = ("motorway_trunk", "primary", "secondary", "tertiary", "residential", "other")
HISTORY = ("n_t", "n_t1", "n_t2", "mean3", "mean12", "same_month_ly", "months_since")
NEIGHBOUR = tuple(f"nb_{h}" for h in HISTORY)
WEATHER = ("rain_mm", "heavy_rain_days", "freeze_thaw_days")
ROAD = tuple(f"km_{c}" for c in ROAD_CLASSES)
FEATURES = HISTORY + NEIGHBOUR + WEATHER + ROAD + ("month_of_year",)
ID_COLUMNS = ("cell", "month", "target_month", "split", "in_report_universe")
TARGETS = ("y_count", "y_any")
SPLITS = ("train", "val", "test", "held_back")
LEAK_CUTS = ("2018-11", "2020-12", "2021-12")      # features up to these months must not depend on later data
PLANTED = 999.0
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def share(a, b):
    """a / b, or None when b is 0 (no division by zero)."""
    return None if not b else a / b


def fmt(x):
    return "n/a" if x is None else f"{x:.4f}"


# ---------------- pure functions (tested in tests/test_chicago_panel.py) ----------------
def split_of(month, gap=C.CHICAGO_GAP_MONTHS):
    """Split of a TARGET month 'YYYY-MM': gap, history (before the training years), train, val, test or held_back."""
    y = int(month[:4])
    if month in gap:
        return "gap"
    if y < C.CHICAGO_UNIVERSE_YEARS[0]:
        return "history"
    if month <= C.TRAIN_END:
        return "train"
    if y == C.VAL_YEAR:
        return "val"
    if C.TEST_YEARS[0] <= y <= C.TEST_YEARS[1]:
        return "test"
    if y > C.TEST_YEARS[1]:
        return "held_back"
    raise ValueError(f"month {month} falls in no split")


def clean_old(raw, parsed):
    """Old 311 rows without '- Dup' statuses, then without exact duplicate rows, then without repeated request
    numbers (the first one is kept; rows without a number are all kept). raw: rows as saved; parsed: the same rows
    through script 23's parser. Returns (kept parsed rows, {rule: dropped parsed rows})."""
    r, p = raw.reset_index(drop=True), parsed.reset_index(drop=True)
    dup = p["dup"].astype(bool)
    keep = ~dup
    exact = pd.Series(False, index=p.index)
    exact.loc[keep] = r.loc[keep].duplicated().to_numpy()
    keep &= ~exact
    repeated = pd.Series(False, index=p.index)
    ids = p.loc[keep, "id"]
    repeated.loc[keep] = (ids.notna() & ids.duplicated()).to_numpy()
    keep &= ~repeated
    return p[keep], {"status_dup": p[dup], "exact_duplicate": p[exact], "repeated_id": p[repeated]}


def count_matrix(cell, ym, cells, months, gap=C.CHICAGO_GAP_MONTHS):
    """Reports per cell (rows) and month (columns). 0 where there are none, NaN in gap months. Reports outside
    `cells` or `months` are not counted."""
    i = pd.Index(cells).get_indexer(pd.Index(cell))
    j = pd.Index(months).get_indexer(pd.Index(ym))
    ok = (i >= 0) & (j >= 0)
    M = np.zeros((len(cells), len(months)))
    np.add.at(M, (i[ok], j[ok]), 1.0)
    for g in gap:
        if g in months:
            M[:, list(months).index(g)] = np.nan
    return M


def lag(M, k):
    """Value k months earlier; NaN before the first month."""
    if k < 0:
        raise ValueError("a negative lag would read the future")
    out = np.full(M.shape, np.nan)
    if k < M.shape[1]:
        out[:, k:] = M[:, :M.shape[1] - k]
    return out


def rolling_mean(M, window):
    """Mean of the last `window` months up to and including each month, over the months that exist (not NaN).
    NaN where none exists."""
    ok = np.isfinite(M)
    zero = np.zeros((M.shape[0], 1))
    total = np.hstack([zero, np.cumsum(np.where(ok, M, 0.0), axis=1)])
    count = np.hstack([zero, np.cumsum(ok, axis=1)])
    hi = np.arange(1, M.shape[1] + 1)
    lo = np.maximum(0, hi - window)
    s, n = total[:, hi] - total[:, lo], count[:, hi] - count[:, lo]
    return np.divide(s, n, out=np.full(M.shape, np.nan), where=n > 0)


def months_since_report(M):
    """Calendar months since the last month with a report (0 = this month). NaN if there has been none yet. Gap
    months count as time passed but never as a report."""
    last = np.full(M.shape[0], -1)
    out = np.full(M.shape, np.nan)
    for j in range(M.shape[1]):
        last[M[:, j] > 0] = j
        seen = last >= 0
        out[seen, j] = j - last[seen]
    return out


def history_features(M):
    return {"n_t": M.copy(), "n_t1": lag(M, 1), "n_t2": lag(M, 2), "mean3": rolling_mean(M, 3),
            "mean12": rolling_mean(M, 12), "same_month_ly": lag(M, 11), "months_since": months_since_report(M)}


def adjacency(cells, links):
    """Symmetric 0/1 matrix of the cell graph, in the order of `cells`."""
    idx = pd.Index(cells)
    a, b = idx.get_indexer(links["cell_a"]), idx.get_indexer(links["cell_b"])
    if (a < 0).any() or (b < 0).any():
        raise ValueError("a link names a cell that is not a road cell")
    if (a == b).any():
        raise ValueError("a cell is linked to itself")
    A = sparse.coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(len(cells), len(cells))).tocsr()
    A.data[:] = 1.0                      # a pair listed twice still counts once
    return A


def neighbour_mean(A, X):
    """Mean of X over the linked cells that have a value; NaN for a cell with none."""
    ok = np.isfinite(X)
    total = A @ np.where(ok, X, 0.0)
    count = A @ ok.astype(float)
    return np.divide(total, count, out=np.full(X.shape, np.nan), where=count > 0)


def all_features(M, weather, road_km, months, A):
    """Every feature as an array cells x months. M: counts; weather: months x len(WEATHER); road_km: cells x
    len(ROAD_CLASSES). Column j of every array uses data up to month j only."""
    shape = M.shape
    F = history_features(M)
    F.update({f"nb_{h}": neighbour_mean(A, F[h]) for h in HISTORY})
    for k, name in enumerate(WEATHER):
        F[name] = np.broadcast_to(weather[:, k], shape)
    for k, name in enumerate(ROAD):
        F[name] = np.broadcast_to(road_km[:, k][:, None], shape)
    F["month_of_year"] = np.broadcast_to(np.array([int(m[5:]) for m in months]), shape)
    return F


def build_panel(F, M, cells, months, universe):
    """One row per cell and month t whose target month t+1 is in a split. universe: 0/1 per cell."""
    t = [j for j in range(len(months) - 1) if split_of(months[j + 1]) in SPLITS]
    n = len(cells)
    y = M[:, [j + 1 for j in t]].T.ravel()
    if not np.isfinite(y).all():
        raise ValueError("a target month has no counts")
    data = {"cell": np.tile(np.asarray(cells), len(t)),
            "month": np.repeat([months[j] for j in t], n),
            "target_month": np.repeat([months[j + 1] for j in t], n),
            "split": np.repeat([split_of(months[j + 1]) for j in t], n),
            "in_report_universe": np.tile(np.asarray(universe, int), len(t))}
    for name in FEATURES:
        data[name] = F[name][:, t].T.ravel()
    data["y_count"] = y.astype(int)
    data["y_any"] = (y >= 1).astype(int)
    return pd.DataFrame(data)


def leaking_features(M, weather, road_km, months, A, cut, planted=PLANTED):
    """Names of features whose values up to column `cut` change when every later count and weather value is
    replaced by `planted`. An empty list means no feature reads the future."""
    M2, W2 = M.copy(), np.array(weather, float)
    M2[:, cut + 1:] = planted
    W2[cut + 1:] = planted
    a = all_features(M, weather, road_km, months, A)
    b = all_features(M2, W2, road_km, months, A)
    return [k for k in FEATURES if not np.array_equal(a[k][:, :cut + 1], b[k][:, :cut + 1], equal_nan=True)]


def split_stats(panel):
    """Rows, target months, reports and base rates per split, for all road cells and for report cells only."""
    rows = []
    for s in SPLITS:
        d = panel[panel["split"] == s]
        u = d[d["in_report_universe"] == 1]
        rows.append(dict(split=s, target_months=int(d["target_month"].nunique()), rows=int(len(d)),
                         reports=int(d["y_count"].sum()), positive_all=share(int(d["y_any"].sum()), len(d)),
                         positive_report_cells=share(int(u["y_any"].sum()), len(u)),
                         mean_count_all=share(int(d["y_count"].sum()), len(d))))
    return pd.DataFrame(rows)


def by_year(months_of_rows, years):
    """Rows per year, 0 where there are none. months_of_rows: 'YYYY-MM' strings."""
    y = pd.Series(list(months_of_rows), dtype="object").str[:4]
    y = y.dropna().astype(int)
    return y.value_counts().reindex(years, fill_value=0).astype(int)


def month_of(dates):
    return pd.to_datetime(dates).dt.strftime("%Y-%m").to_numpy()


# ---------------- loading ----------------
def load_reports():
    """Stitched report points after every rule, plus what each rule dropped."""
    man = m23.load_manifest(C.CHICAGO_RAW)
    raw, parsed = {}, {}
    for name in ("311_old", "311_new"):
        raw[name], bad = m23.read_months(C.CHICAGO_RAW, name, m23.months_for(name, False), man)
        check(not bad, f"{name}: {len(raw[name]):,} saved rows read, all months match the manifest"
              + ("" if not bad else f" (problems: {bad[:4]})"))
        parsed[name] = m23.PARSERS[name](raw[name])
    old, new = parsed["311_old"], parsed["311_new"]
    old_kept, dropped = clean_old(raw["311_old"], old)
    switch = old["date"].max()
    check(str(switch)[:10] == str(old_kept["date"].max())[:10] == "2018-12-18",
          f"the old file ends {str(switch)[:10]} before and after the duplicate rules (expected 2018-12-18)")
    sw = pd.Timestamp(switch).normalize()
    new_nd = new[~new["dup"] & ~new["canceled"]]
    pts = m24.stitched_reports(old_kept, new)
    with_dates = m23.stitch_dates(old_kept["date"], new_nd["date"], switch)
    info = dict(rows_old=len(old), rows_new=len(new),
                status_dup=len(dropped["status_dup"]), exact_duplicate=len(dropped["exact_duplicate"]),
                repeated_id=len(dropped["repeated_id"]), new_duplicate=int(new["dup"].sum()),
                new_canceled=int((new["canceled"] & ~new["dup"]).sum()),
                new_before_switch=int((new_nd["date"].dt.normalize() <= sw).sum()),
                no_coordinates=int(len(with_dates) - len(pts)))
    return pts, with_dates, dropped, info


def load_cells():
    s24 = json.loads((C.RESULTS / "phase5_24_chicago_roads" / "summary_24.json").read_text())
    rc = pd.read_csv(OUT_DIR / f"road_cells_res{C.H3_RESOLUTION}.csv.gz", dtype={"cell": str})
    links = pd.read_csv(OUT_DIR / f"cell_graph_res{C.H3_RESOLUTION}.csv.gz", dtype={"cell_a": str, "cell_b": str})
    check(len(rc) == s24["road_cells"] and rc["cell"].is_unique, f"{len(rc):,} road cells, each once (script 24: {s24['road_cells']:,})")
    check(len(links) == s24["links"], f"{len(links):,} graph links (script 24: {s24['links']:,})")
    km = np.column_stack([rc[f"m_{c}"].to_numpy(float) / 1000.0 for c in ROAD_CLASSES])
    want = np.array([s24["km_by_feature_class"][c] for c in ROAD_CLASSES])
    check(bool(np.all(np.abs(km.sum(axis=0) - want) <= 0.2)) and float(rc["m_alley"].sum()) == 0.0,
          f"road km per class equal script 24 ({km.sum():,.0f} km in the six classes, alley 0)")
    return rc, links, km


def load_weather(months):
    w = pd.read_csv(OUT_DIR.parent / "weather" / "chicago_weather_monthly.csv", dtype={"month": str})
    once = w["month"].is_unique
    w = w.drop_duplicates("month").set_index("month").reindex(months)
    complete = bool(once and w[list(WEATHER)].notna().all().all())
    check(complete, f"weather: one value of each kind for every month {months[0]} to {months[-1]}")
    return w[list(WEATHER)].to_numpy(float)


# ---------------- main ----------------
def main():
    t0 = time.time()
    months = m23.month_list(C.CHICAGO_PANEL_FIRST_MONTH, C.CHICAGO_MONTHS["311_new"][1])
    years = sorted({int(m[:4]) for m in months})

    # 1. inputs
    pts, with_dates, dropped, info = load_reports()
    rc, links, road_km = load_cells()
    cells = rc["cell"].to_numpy()
    weather = load_weather(months)

    # 2. reports per cell and month
    pts["cell"] = hex_cells(pts["lat"], pts["lon"], C.H3_RESOLUTION)
    in_months = pts["ym"].isin(set(months))
    in_gap = in_months & pts["ym"].isin(set(C.CHICAGO_GAP_MONTHS))
    on_road = pts["cell"].isin(set(cells))
    used = in_months & ~in_gap & on_road
    no_road = in_months & ~in_gap & ~on_road
    M = count_matrix(pts["cell"], pts["ym"], cells, months)
    check(int(np.nansum(M)) == int(used.sum()), f"count table holds {int(np.nansum(M)):,} reports (expected {int(used.sum()):,})")

    info.update(outside_months=int((~in_months).sum()), gap_months=int(in_gap.sum()), no_road=int(no_road.sum()), counted=int(used.sum()))
    drop_rules = ("status_dup", "exact_duplicate", "repeated_id", "new_duplicate", "new_canceled", "new_before_switch",
                  "no_coordinates", "outside_months", "gap_months", "no_road")
    left = info["rows_old"] + info["rows_new"] - sum(info[k] for k in drop_rules)
    check(left == info["counted"], f"rows in both files minus every dropped row = {left:,} = reports counted {info['counted']:,}")

    # yearly reconciliation with script 23's stitched series
    s23 = json.loads((C.RESULTS / "phase5_23_chicago" / "summary_23.json").read_text())
    dated = by_year(month_of(with_dates), years)
    kept_coords = by_year(pts.loc[in_months, "ym"], years)
    water = pd.DataFrame({"year": years,
                          "script23_stitched": [s23["yearly"][str(y)]["stitched_311"] for y in years],
                          "exact_duplicate": by_year(month_of(dropped["exact_duplicate"]["date"]), years).to_numpy(),
                          "repeated_id": by_year(month_of(dropped["repeated_id"]["date"]), years).to_numpy(),
                          "no_coordinates": (dated - kept_coords).to_numpy(),
                          "gap_months": by_year(pts.loc[in_gap, "ym"], years).to_numpy(),
                          "no_road": by_year(pts.loc[no_road, "ym"], years).to_numpy(),
                          "counted": by_year(pts.loc[used, "ym"], years).to_numpy()})
    parts = ["exact_duplicate", "repeated_id", "no_coordinates", "gap_months", "no_road", "counted"]
    water["difference"] = water["script23_stitched"] - water[parts].sum(axis=1)
    off = water[water["difference"] != 0]
    check(off.empty, f"every year {years[0]}-{years[-1]}: script 23's stitched total = counted + dropped"
          + ("" if off.empty else f" (differs in {dict(zip(off['year'], off['difference']))})"))

    # 3. cells with a report in the training years
    y0, y1 = C.CHICAGO_UNIVERSE_YEARS
    universe = rc["in_report_universe"].to_numpy(int)
    train_cols = [j for j, m in enumerate(months) if y0 <= int(m[:4]) <= y1 and m not in C.CHICAGO_GAP_MONTHS]
    again = (np.nansum(M[:, train_cols], axis=1) > 0).astype(int)
    check(bool(np.all(again <= universe)), f"report cells: {int(universe.sum()):,} (script 24), {int(again.sum()):,} after the two extra old-file rules; none is new")

    # 4. features and panel
    A = adjacency(cells, links)
    F = all_features(M, weather, road_km, months, A)
    check(all(np.isnan(F["n_t"][:, months.index(g)]).all() for g in C.CHICAGO_GAP_MONTHS), "gap months are empty (not zero) in the history")
    check(not any(np.isinf(F[k]).any() for k in FEATURES), "no feature is infinite (no division by zero)")
    panel = build_panel(F, M, cells, months, universe)
    check(not panel["target_month"].isin(C.CHICAGO_GAP_MONTHS).any(), "no gap month is a target")
    tm = {s: panel.loc[panel["split"] == s, "target_month"] for s in SPLITS}
    check(tm["train"].max() <= C.TRAIN_END, f"no training row has a target after {C.TRAIN_END} (last: {tm['train'].max()})")
    check(set(tm["val"].str[:4]) == {str(C.VAL_YEAR)} and tm["test"].min()[:4] == str(C.TEST_YEARS[0])
          and tm["test"].max()[:4] == str(C.TEST_YEARS[1]) and tm["val"].max() < tm["test"].min() < tm["held_back"].min(),
          f"val targets are {C.VAL_YEAR}, test targets {C.TEST_YEARS[0]}-{C.TEST_YEARS[1]}, held_back later")
    check(not panel.duplicated(["cell", "target_month"]).any(), "each cell and target month appears once")
    st = split_stats(panel)
    check(bool((st["rows"] == st["target_months"] * len(cells)).all()), "every split holds all road cells in every target month")
    check(not panel[list(WEATHER + ROAD + ("month_of_year",))].isna().any().any(), "weather, road and calendar features have no empty value")

    # 5. independent checks: joins against the report list, and leakage
    per = pts.loc[used].groupby(["cell", "ym"]).size().rename("n").reset_index()
    for side, column in (("target_month", "y_count"), ("month", "n_t")):
        got = panel[["cell", side, column]].merge(per, how="left", left_on=["cell", side], right_on=["cell", "ym"])
        has = got[column].notna()
        gap_row = got[side].isin(C.CHICAGO_GAP_MONTHS)
        check(len(got) == len(panel) and bool((has == ~gap_row).all()) and bool((got.loc[has, column] == got.loc[has, "n"].fillna(0)).all()),
              f"{column} equals a separate count of the report list for every row")
    for cut in LEAK_CUTS:
        leaks = leaking_features(M, weather, road_km, months, A, months.index(cut))
        check(not leaks, f"leakage: features up to {cut} unchanged when every later month is replaced" + ("" if not leaks else f" (CHANGED: {leaks})"))

    # 6. write
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"writing {len(panel):,} rows to {PANEL_PATH.name} (takes a few minutes) ...")
    panel.to_csv(PANEL_PATH, index=False, float_format="%.6g", compression={"method": "gzip", "compresslevel": 4, "mtime": 0})
    back = pd.read_csv(PANEL_PATH, usecols=["y_count"])
    check(len(back) == len(panel) and int(back["y_count"].sum()) == int(panel["y_count"].sum()), "saved file read back: same rows and reports")
    st.to_csv(RES_DIR / "split_stats_26.csv", index=False)
    water.to_csv(RES_DIR / "report_waterfall_26.csv", index=False)
    no_road_train = int(water.loc[water["year"].between(y0, y1), "no_road"].sum())
    summary = dict(script="26", cells=len(cells), report_cells=int(universe.sum()), report_cells_after_extra_rules=int(again.sum()),
                   first_month=months[0], last_month=months[-1], rows=len(panel), features=list(FEATURES),
                   id_columns=list(ID_COLUMNS), targets=list(TARGETS), splits=st.to_dict(orient="records"),
                   reports=info, no_road_reports_train_years=no_road_train, leak_cuts=list(LEAK_CUTS), problems=problems,
                   labels="report counts, weather and road km Measured (Chicago Data Portal; Open-Meteo ERA5; OpenStreetMap ODbL); "
                          "road classes mapped from OSM highway and the heavy-rain threshold [Assumed]")
    (RES_DIR / "summary_26.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\nSUMMARY (26)  Chicago prediction panel  [Chicago 311, Open-Meteo ERA5, OpenStreetMap; Measured]")
    print(f"{len(cells):,} road cells ({int(universe.sum()):,} with a report in {y0}-{y1}); months {months[0]} to {months[-1]}; "
          f"{len(panel):,} rows; {len(FEATURES)} features")
    print("split      months      rows   reports  positive_all  positive_report_cells  mean_count")
    for r in st.itertuples():
        print(f"{r.split:<9}  {r.target_months:>6}  {r.rows:>8,}  {r.reports:>8,}  {fmt(r.positive_all):>12}  "
              f"{fmt(r.positive_report_cells):>21}  {fmt(r.mean_count_all):>10}")
    print("reports dropped by rule (in this order):")
    print(f"  old file {info['rows_old']:,} rows: '- Dup' status {info['status_dup']:,}; exact duplicate rows {info['exact_duplicate']:,}; "
          f"repeated request numbers {info['repeated_id']:,}")
    print(f"  new file {info['rows_new']:,} rows: flagged duplicate {info['new_duplicate']:,}; Canceled {info['new_canceled']:,}; "
          f"dated up to the last old day {info['new_before_switch']:,}")
    print(f"  stitched: no usable coordinates {info['no_coordinates']:,}; outside the panel months {info['outside_months']:,}; "
          f"gap months {info['gap_months']:,}; cell with no road {info['no_road']:,} ({no_road_train:,} of them in {y0}-{y1})")
    print(f"  counted in the panel months: {info['counted']:,}")
    print(f"panel file {PANEL_PATH.stat().st_size / 1e6:.1f} MB; minutes {(time.time() - t0) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

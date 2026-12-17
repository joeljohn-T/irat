# ---------------------------------------------------------------------------
# IRAT major project | Phase 5 (prediction) | Tier 3 | script 23
#
# WHAT IT DOES
#   Downloads the three Chicago pothole datasets month by month (Chicago Data Portal, SODA 2) and checks
#   them before any model uses them (Phase 5 design, 17 Dec 2026). Nothing is modelled here.
#     patched   Potholes Patched                  wqdh-9gek  (request date, completion date, potholes filled)
#     311_old   311 Pot Holes Reported, to 2018   7as2-ds3y  (duplicates are marked in the status text)
#     311_new   311 Service Requests, code PHF    v6vf-nfxy  (has a duplicate flag and a closed date)
#   1. For every month the script asks the server for the row count first, then pages through the month
#      (5,000 rows per request, retries with waiting), and stops that month with a MISMATCH line if the rows
#      received differ from the count. Finished months are saved in data/raw/chicago/<dataset>/<YYYY-MM>.csv.gz
#      with a manifest, so after a stop or a time-out the same command carries on where it stopped.
#      Only dates, status, ward, coordinates and ids are kept; no street addresses are saved.
#   2. Checks: months complete, rows inside the planned months, dates readable, coordinates missing or outside
#      the city box, exact duplicate rows, duplicate ids, status values, days to complete or close.
#   3. The source switch: the old 311 dataset ends on 2018-12-18 and the new one starts filling later. The
#      script prints counts per month around the switch, stitches one series (old rows up to the last old
#      day, new rows after it) and flags months with far fewer reports than the months before them
#      (config.CHICAGO_LOW_MONTH_RATIO). Flagged months are NOT dropped here; the design decides that.
#   4. Panel size: H3 resolution 9 cells with at least one report, per year, and the share of cell-months
#      with a report (the base rate every model has to beat).
#   Writes results/phase5_23_chicago/: summary_23.json, monthly_counts_23.csv, status_counts_23.csv,
#   cell_stats_23.csv.
#
# HOW TO RUN (laptop, D:\irat-major, inside .venv)
#   pip install requests                          (once; also in requirements.txt)
#   python scripts\23_chicago_data_check.py --trial    first, about 1 minute: 2 months of each dataset
#   python scripts\23_chicago_data_check.py            full download, about 20 to 40 minutes [Assumed]
#   python scripts\23_chicago_data_check.py --check-only   checks the saved files again, no internet
#   Optional: a free app token raises the rate limit; set it for the session with
#   $env:CHICAGO_APP_TOKEN = "..."   (never put it in a file).
#
# EXPECTED
#   Every month has rows equal to the server's count, all three datasets cover their planned months,
#   under 5% of 311 rows (2% of patched rows) without coordinates, under 0.5% outside the city box, no empty
#   month in the stitched series from config.CHICAGO_PANEL_FIRST_MONTH on, then ALL CHECKS PASSED.
#   Flagged low months are information, not problems.
#
# PASTE BACK
#   Everything from "SUMMARY (23)" to the end.
# ---------------------------------------------------------------------------
import argparse
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C  # noqa: E402

RES_DIR = C.RESULTS / "phase5_23_chicago"
MISSING_COORD_MAX = {"311_old": 0.05, "311_new": 0.05, "patched": 0.02}     # [Assumed] sanity limits
OUTSIDE_BOX_MAX = 0.005                                                      # [Assumed] sanity limit
OLD_STATUS = {"Completed", "Completed - Dup", "Open", "Open - Dup"}          # [Measured, API aggregate 17 Dec 2026]
NEW_STATUS = {"Canceled", "Completed", "Open"}                               # [Measured, API aggregate 17 Dec 2026]

DATASETS = {
    "311_old": dict(date_col="creation_date", id_col="service_request_number", where="",
                    columns=["service_request_number", "creation_date", "status", "ward", "community_area",
                             "latitude", "longitude"]),
    "311_new": dict(date_col="created_date", id_col="sr_number", where=f"sr_short_code='{C.CHICAGO_311_NEW_CODE}'",
                    columns=["sr_number", "created_date", "closed_date", "status", "origin", "duplicate",
                             "legacy_record", "ward", "community_area", "latitude", "longitude"]),
    "patched": dict(date_col="request_date", id_col=None, where="",
                    columns=["request_date", "completion_date", "number_of_potholes_filled_on_block",
                             "latitude", "longitude"]),
}
for _n, _s in DATASETS.items():
    _s["name"], _s["resource"] = _n, C.CHICAGO_IDS[_n]


class Checks:
    """Collects PROBLEM lines; OK lines are printed as they come."""

    def __init__(self):
        self.problems = []

    def check(self, ok, text):
        print(("OK       " if ok else "PROBLEM  ") + text)
        if not ok:
            self.problems.append(text)
        return ok


class ApiError(RuntimeError):
    pass


# ---------------- pure helpers (tested in tests/test_chicago_data_check.py) ----------------
def share(a, b):
    """a / b, or None when b is 0 (no division by zero)."""
    return None if not b else a / b


def to_dt(x):
    """Dates as timestamps. Any ISO form is read ('2018-12-18', '2018-12-18T00:00:00.000', with or without seconds);
    anything else becomes empty and is counted by the checks."""
    return pd.to_datetime(pd.Series(x).reset_index(drop=True), format="ISO8601", errors="coerce")


def pct(x):
    """Share as text; 'n/a' when there is none."""
    return "n/a" if x is None or pd.isna(x) else f"{x * 100:.2f}%"


def month_list(first, last):
    """['YYYY-MM', ...] from first to last, both included."""
    return [str(p) for p in pd.period_range(first, last, freq="M")]


def month_bounds(month):
    """('YYYY-MM-01T00:00:00', start of the next month) for the server's where clause."""
    p = pd.Period(month, freq="M")
    return p.start_time.strftime("%Y-%m-%dT%H:%M:%S"), (p + 1).start_time.strftime("%Y-%m-%dT%H:%M:%S")


def build_where(spec, month):
    lo, hi = month_bounds(month)
    w = f"{spec['date_col']} >= '{lo}' AND {spec['date_col']} < '{hi}'"
    return f"{spec['where']} AND {w}" if spec["where"] else w


def is_dup_old(status):
    """Old 311 data marks duplicates in the status text: 'Completed - Dup', 'Open - Dup'."""
    return status.astype("string").str.strip().str.endswith("Dup").fillna(False).to_numpy(bool)


def is_dup_new(flag):
    """New 311 data has a true/false duplicate column (stored as text in the saved files)."""
    return flag.astype("string").str.strip().str.lower().eq("true").fillna(False).to_numpy(bool)


def coord_stats(lat, lon, box):
    """Rows, rows without usable coordinates (missing or 0), rows with coordinates outside the box."""
    la, lo = pd.to_numeric(pd.Series(lat), errors="coerce"), pd.to_numeric(pd.Series(lon), errors="coerce")
    bad = la.isna() | lo.isna() | (la == 0) | (lo == 0)
    inside = (la >= box[0]) & (la <= box[1]) & (lo >= box[2]) & (lo <= box[3])
    return dict(n=int(len(la)), missing=int(bad.sum()), outside=int((~bad & ~inside).sum()))


def monthly_counts(dates, months):
    """Rows per month (index 'YYYY-MM' for every month in `months`, 0 where there are none)."""
    d = to_dt(dates).dropna()
    c = d.dt.to_period("M").astype(str).value_counts()
    return c.reindex(months, fill_value=0).astype(int)


def lag_stats(start, end):
    """Days from start to end: rows, rows without an end date, rows where end is before start, median, 90th percentile."""
    s, e = to_dt(start), to_dt(end)
    days = (e - s).dt.total_seconds() / 86400.0
    ok = days.dropna()
    return dict(n=int(len(s)), no_end=int(e.isna().sum()), negative=int((ok < 0).sum()),
                median=None if ok.empty else round(float(ok.median()), 2),
                p90=None if ok.empty else round(float(ok.quantile(0.9)), 2))


def stitch_dates(old_dates, new_dates, switch):
    """One series of report dates: old rows up to and including the switch day, new rows after it.
    switch None (no old data) keeps all new rows."""
    od = to_dt(old_dates).dropna()
    nd = to_dt(new_dates).dropna()
    if switch is None:
        return nd.reset_index(drop=True)
    sw = pd.Timestamp(switch).normalize()
    return pd.concat([od[od.dt.normalize() <= sw], nd[nd.dt.normalize() > sw]], ignore_index=True)


def flag_low_months(counts, ratio, window=12, min_prior=6):
    """Months whose count is below `ratio` x the median of the previous `window` UNFLAGGED months.
    A month with fewer than `min_prior` earlier unflagged months is never flagged. A zero median flags nothing."""
    flagged, kept = [], []
    for m, v in counts.items():
        prior = kept[-window:]
        med = float(np.median(prior)) if len(prior) >= min_prior else None
        if med is not None and med > 0 and v < ratio * med:
            flagged.append(m)
        else:
            kept.append(v)
    return flagged


def daily_overlap(old_dates, new_dates, last_day):
    """Rows per day in both datasets for the days up to last_day: how many days, old total, new total, new / old."""
    od = to_dt(old_dates).dropna().dt.normalize()
    nd = to_dt(new_dates).dropna().dt.normalize()
    od, nd = od[od <= last_day], nd[nd <= last_day]
    days = od.value_counts().index.intersection(nd.value_counts().index)
    o, n = int(od.isin(days).sum()), int(nd.isin(days).sum())
    return dict(days=int(len(days)), old=o, new=n, ratio=share(n, o))


def panel_stats(cm, months, exclude, universe_years):
    """cm: DataFrame(cell, ym) with one row per report. Per year: cells with a report, cell-months with a report and
    the base rate = cell-months with a report / (universe cells x months), where the universe is every cell with a
    report in the universe years. Months in `exclude` are left out everywhere. Returns (DataFrame, universe size)."""
    clean = [m for m in months if m not in set(exclude)]
    d = cm[cm["ym"].isin(clean)].drop_duplicates(["cell", "ym"]).copy()
    d["year"] = d["ym"].str[:4].astype(int)
    y0, y1 = universe_years
    uni = set(d.loc[d["year"].between(y0, y1), "cell"])
    rows = []
    for y in sorted({int(m[:4]) for m in clean}):
        n_months = sum(1 for m in clean if int(m[:4]) == y)
        sub = d[d["year"] == y]
        rows.append(dict(year=y, months=n_months, cells_reported=int(sub["cell"].nunique()),
                         cell_months_positive=int(len(sub)), universe_cells=len(uni),
                         base_rate=share(int(sub["cell"].isin(uni).sum()), len(uni) * n_months)))
    return pd.DataFrame(rows), len(uni)


# ---------------- parsing of the saved files ----------------
def parse_311_old(df):
    return pd.DataFrame({"date": to_dt(df["creation_date"]).set_axis(df.index),
                         "lat": pd.to_numeric(df["latitude"], errors="coerce"),
                         "lon": pd.to_numeric(df["longitude"], errors="coerce"),
                         "status": df["status"], "dup": is_dup_old(df["status"]),
                         "canceled": False, "end": pd.NaT, "id": df["service_request_number"]})


def parse_311_new(df):
    return pd.DataFrame({"date": to_dt(df["created_date"]).set_axis(df.index),
                         "lat": pd.to_numeric(df["latitude"], errors="coerce"),
                         "lon": pd.to_numeric(df["longitude"], errors="coerce"),
                         "status": df["status"], "dup": is_dup_new(df["duplicate"]),
                         "canceled": df["status"].astype("string").str.strip().eq("Canceled").fillna(False).to_numpy(bool),
                         "end": to_dt(df["closed_date"]).set_axis(df.index), "id": df["sr_number"],
                         "legacy": df["legacy_record"].astype("string").str.strip().str.lower().eq("true").fillna(False).to_numpy(bool)})


def parse_patched(df):
    return pd.DataFrame({"date": to_dt(df["request_date"]).set_axis(df.index),
                         "lat": pd.to_numeric(df["latitude"], errors="coerce"),
                         "lon": pd.to_numeric(df["longitude"], errors="coerce"),
                         "status": "patched", "dup": False, "canceled": False,
                         "end": to_dt(df["completion_date"]).set_axis(df.index),
                         "holes": pd.to_numeric(df["number_of_potholes_filled_on_block"], errors="coerce"),
                         "id": pd.Series([None] * len(df), dtype="object")})


PARSERS = {"311_old": parse_311_old, "311_new": parse_311_new, "patched": parse_patched}


# ---------------- download ----------------
def http_get_json(session, url, params, headers=None, tries=6, sleep=time.sleep):
    """GET with retries (time-outs, 429 and 5xx wait and try again; other 4xx stop at once)."""
    wait, last = 2.0, ""
    for attempt in range(1, tries + 1):
        try:
            r = session.get(url, params=params, headers=headers, timeout=C.CHICAGO_TIMEOUT_S)
        except Exception as e:                                   # time-out, connection reset, ...
            last = f"{type(e).__name__}: {e}"
        else:
            if r.status_code == 200:
                try:
                    return r.json()
                except ValueError:
                    last = "answer was not JSON"
            elif r.status_code in (429, 500, 502, 503, 504):
                last = f"HTTP {r.status_code}"
            else:
                raise ApiError(f"HTTP {r.status_code} for {params}: {r.text[:300]}")
        if attempt < tries:
            print(f"    retry {attempt}/{tries - 1} after {last}; waiting {wait:.0f} s")
            sleep(wait)
            wait = min(wait * 2, 60.0)
    raise ApiError(f"gave up after {tries} tries: {last}")


def api_url(spec):
    return f"{C.CHICAGO_API}{spec['resource']}.json"


def fetch_count(session, spec, where, headers=None, sleep=time.sleep):
    rows = http_get_json(session, api_url(spec), {"$select": "count(*)", "$where": where}, headers, sleep=sleep)
    return int(rows[0].get("count", 0)) if rows else 0


def fetch_rows(session, spec, where, headers=None, sleep=time.sleep, page=None):
    """All rows of a where clause, page by page. Ordered by the row id (:id) so pages never overlap; if the server
    refuses that, by date and coordinates (the row count check then tells whether that was enough)."""
    page = page or C.CHICAGO_PAGE_ROWS
    order = ":id"
    out, offset = [], 0
    while True:
        params = {"$select": ",".join(spec["columns"]), "$where": where, "$order": order, "$limit": page, "$offset": offset}
        try:
            rows = http_get_json(session, api_url(spec), params, headers, sleep=sleep)
        except ApiError as e:
            if order == ":id" and offset == 0 and str(e).startswith("HTTP 400"):
                order = ",".join([spec["date_col"], spec["id_col"] or "latitude", "longitude"])
                print(f"    NOTE: server refused ordering by :id, ordering by {order}")
                continue
            raise
        out.extend(rows)
        if len(rows) < page:
            return out
        offset += page


def frame_from_rows(rows, columns):
    """Rows as a table with exactly these columns (a key missing in a row becomes empty)."""
    return pd.DataFrame(rows, columns=columns) if not rows else pd.DataFrame(rows).reindex(columns=columns)


def month_path(out_dir, name, month):
    return Path(out_dir) / name / f"{month}.csv.gz"


def load_manifest(out_dir):
    p = Path(out_dir) / "manifest_23.csv"
    if not p.exists():
        return {}
    m = pd.read_csv(p, dtype={"dataset": str, "month": str, "downloaded_on": str})
    return {(r.dataset, r.month): dict(rows=int(r.rows), expected=int(r.expected), downloaded_on=r.downloaded_on)
            for r in m.itertuples()}


def save_manifest(out_dir, manifest):
    p = Path(out_dir) / "manifest_23.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    rows = [dict(dataset=k[0], month=k[1], **v) for k, v in sorted(manifest.items())]
    pd.DataFrame(rows, columns=["dataset", "month", "rows", "expected", "downloaded_on"]).to_csv(p, index=False)


def download_month(session, name, month, out_dir, manifest, headers=None, sleep=time.sleep, page=None):
    """One month of one dataset. Returns (status, rows): 'cached', 'ok' or 'MISMATCH' (rows received differ from the server's count)."""
    spec, path = DATASETS[name], month_path(out_dir, name, month)
    done = manifest.get((name, month))
    if done and done["rows"] == done["expected"] and path.exists():
        return "cached", done["rows"]
    where = build_where(spec, month)
    expected = fetch_count(session, spec, where, headers, sleep)
    df = frame_from_rows(fetch_rows(session, spec, where, headers, sleep, page), spec["columns"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    df.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(path)
    manifest[(name, month)] = dict(rows=int(len(df)), expected=int(expected), downloaded_on=date.today().isoformat())
    save_manifest(out_dir, manifest)
    return ("ok" if len(df) == expected else "MISMATCH"), len(df)


def outside_range_counts(session, name, headers=None, sleep=time.sleep):
    """Rows before the first planned month and after the last one (count queries only)."""
    spec = DATASETS[name]
    first, last = C.CHICAGO_MONTHS[name]
    lo, _ = month_bounds(first)
    _, hi = month_bounds(last)
    base = f"{spec['where']} AND " if spec["where"] else ""
    before = fetch_count(session, spec, f"{base}{spec['date_col']} < '{lo}'", headers, sleep)
    after = fetch_count(session, spec, f"{base}{spec['date_col']} >= '{hi}'", headers, sleep)
    return dict(before=before, after=after)


# ---------------- reading back and checking ----------------
def read_months(out_dir, name, months, manifest):
    """All saved months of a dataset as one table, plus the months that are missing or whose saved rows differ
    from the manifest or from the server's count."""
    frames, bad = [], []
    for m in months:
        p, rec = month_path(out_dir, name, m), manifest.get((name, m))
        if rec is None or not p.exists():
            bad.append(f"{m} missing")
            continue
        df = pd.read_csv(p, dtype=str)
        if not (len(df) == rec["rows"] == rec["expected"]):
            bad.append(f"{m} file {len(df)} manifest {rec['rows']} server {rec['expected']}")
        frames.append(df)
    cols = DATASETS[name]["columns"]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
    return out.reindex(columns=cols), bad


def dataset_report(name, p, raw_rows, checks, months_bad, ranges):
    """Checks and numbers for one parsed dataset."""
    rep = dict(rows=int(len(p)))
    first, last = C.CHICAGO_MONTHS[name]
    checks.check(not months_bad, f"{name}: all {len(month_list(first, last))} months saved and equal to the server's count"
                 + ("" if not months_bad else f" (problems: {'; '.join(months_bad[:6])})"))
    bad_dates = int(p["date"].isna().sum())
    checks.check(bad_dates == 0, f"{name}: {bad_dates} rows without a readable date")
    d0, d1 = p["date"].min(), p["date"].max()
    rep.update(date_min=None if pd.isna(d0) else str(d0)[:10], date_max=None if pd.isna(d1) else str(d1)[:10])
    cs = coord_stats(p["lat"], p["lon"], C.CHICAGO_BOX)
    ms, os_ = share(cs["missing"], cs["n"]), share(cs["outside"], cs["n"] - cs["missing"])
    rep.update(missing_coords=cs["missing"], missing_coords_share=ms, outside_box=cs["outside"], outside_box_share=os_)
    checks.check(ms is None or ms <= MISSING_COORD_MAX[name],
                 f"{name}: {cs['missing']:,} rows without coordinates ({pct(ms)}; limit {MISSING_COORD_MAX[name] * 100:.0f}%)")
    checks.check(os_ is None or os_ <= OUTSIDE_BOX_MAX,
                 f"{name}: {cs['outside']:,} rows with coordinates outside the city box ({pct(os_)}; limit {OUTSIDE_BOX_MAX * 100:.1f}%)")
    rep["exact_duplicate_rows"] = int(raw_rows.duplicated().sum())
    ids = p["id"].dropna()
    rep["duplicate_ids"] = int(ids.duplicated().sum()) if len(ids) else None
    if name in ranges:
        r = ranges[name]
        rep.update(rows_before_first_month=r["before"], rows_after_last_month=r["after"])
        checks.check(r["before"] == 0, f"{name}: {r['before']:,} rows dated before the first planned month")
        if name == "311_old":
            checks.check(r["after"] == 0, f"{name}: {r['after']:,} rows dated after the last planned month (the old dataset must end)")
    st = p["status"].value_counts(dropna=False)
    rep["status"] = {str(k): int(v) for k, v in st.items()}
    known = {"311_old": OLD_STATUS, "311_new": NEW_STATUS}.get(name)
    if known is not None:
        unknown = sorted(set(map(str, st.index)) - known)
        checks.check(not unknown, f"{name}: status values all known ({', '.join(sorted(known))})" + ("" if not unknown else f"; NEW: {unknown}"))
    rep["duplicates_flagged"] = int(p["dup"].sum())
    rep["canceled"] = int(p["canceled"].sum())
    if name == "311_new":
        rep["legacy_records"] = int(p["legacy"].sum())
        rep["legacy_by_month"] = {k: int(v) for k, v in p.loc[p["legacy"], "date"].dt.to_period("M").astype(str).value_counts().sort_index().items()}
    if name != "311_old":
        rep["lag_days"] = lag_stats(p["date"], p["end"])
    return rep


def analyse(raw, bad_months, ranges, checks):
    """Everything after the download. raw: name -> table as saved (text); returns (summary dict, monthly table, status table,
    cell table, text lines)."""
    parsed = {n: PARSERS[n](raw[n]) for n in DATASETS}
    S = dict(datasets={n: dataset_report(n, parsed[n], raw[n], checks, bad_months.get(n, []), ranges) for n in DATASETS})

    old, new, pat = parsed["311_old"], parsed["311_new"], parsed["patched"]
    old_nd, new_nd = old[~old["dup"]], new[~new["dup"] & ~new["canceled"]]
    switch = old["date"].max()
    S["switch_day"] = None if pd.isna(switch) else str(switch)[:10]
    months = month_list(min(C.CHICAGO_MONTHS[n][0] for n in DATASETS), max(C.CHICAGO_MONTHS[n][1] for n in DATASETS))
    stitched = stitch_dates(old_nd["date"], new_nd["date"], None if pd.isna(switch) else switch)
    stitched_m = monthly_counts(stitched, months)
    st_months = [m for m in months if m >= C.CHICAGO_PANEL_FIRST_MONTH]
    stitched_m = stitched_m.reindex(st_months, fill_value=0)
    empty = [m for m in st_months if stitched_m[m] == 0]
    checks.check(not empty, f"stitched 311 series: {len(empty)} empty months" + ("" if not empty else f" ({empty[:8]})"))
    flagged = flag_low_months(stitched_m, C.CHICAGO_LOW_MONTH_RATIO)
    S["low_months"] = flagged

    tab = pd.DataFrame({"old_all": monthly_counts(old["date"], months), "old_nondup": monthly_counts(old_nd["date"], months),
                        "new_all": monthly_counts(new["date"], months), "new_nondup_not_canceled": monthly_counts(new_nd["date"], months),
                        "patched_rows": monthly_counts(pat["date"], months)}, index=months)
    holes = pat.dropna(subset=["date"]).assign(m=lambda d: d["date"].dt.to_period("M").astype(str)).groupby("m")["holes"].sum()
    tab["patched_potholes_filled"] = holes.reindex(months, fill_value=0).astype(int)
    tab["stitched_311"] = stitched_m.reindex(months, fill_value=0).astype(int)
    tab["low_month_flag"] = [int(m in set(flagged)) for m in months]
    tab.index.name = "month"

    ov = daily_overlap(old_nd["date"], new_nd["date"], switch) if not pd.isna(switch) else dict(days=0, old=0, new=0, ratio=None)
    S["overlap"] = ov
    yearly = tab.assign(year=[int(m[:4]) for m in tab.index]).groupby("year")[
        ["old_nondup", "new_nondup_not_canceled", "stitched_311", "patched_rows", "patched_potholes_filled"]].sum()
    S["yearly"] = {int(y): {k: int(v) for k, v in r.items()} for y, r in yearly.iterrows()}

    # cells with a report (H3 resolution C.H3_RESOLUTION), stitched series, usable coordinates only
    from irat.geo import hex_cells
    sw = pd.Timestamp(switch).normalize() if not pd.isna(switch) else None
    parts = [old_nd[old_nd["date"].dt.normalize() <= sw] if sw is not None else old_nd.iloc[0:0],
             new_nd[new_nd["date"].dt.normalize() > sw] if sw is not None else new_nd]
    pts = pd.concat([x[["date", "lat", "lon"]] for x in parts], ignore_index=True).dropna()
    box = C.CHICAGO_BOX
    pts = pts[(pts["lat"].between(box[0], box[1])) & (pts["lon"].between(box[2], box[3])) & (pts["lat"] != 0) & (pts["lon"] != 0)]
    cm = pd.DataFrame({"cell": hex_cells(pts["lat"], pts["lon"], C.H3_RESOLUTION),
                       "ym": pts["date"].dt.to_period("M").astype(str).to_numpy()})
    gap = [m for m in C.CHICAGO_GAP_MONTHS if m in st_months]
    S["gap_months"] = {m: int(stitched_m[m]) for m in gap}
    cells, n_uni = panel_stats(cm, st_months, gap, C.CHICAGO_UNIVERSE_YEARS)
    S["cells"] = dict(resolution=C.H3_RESOLUTION, reports_used=int(len(pts)), cells_ever=int(cm["cell"].nunique()),
                      universe_cells=n_uni, universe_years=list(C.CHICAGO_UNIVERSE_YEARS), months_left_out=gap)
    checks.check(n_uni > 0, f"{n_uni:,} cells with at least one report in {C.CHICAGO_UNIVERSE_YEARS[0]}-{C.CHICAGO_UNIVERSE_YEARS[1]} (H3 res {C.H3_RESOLUTION})")

    stat = pd.concat([d["status"].value_counts(dropna=False).rename_axis("status").reset_index(name="rows").assign(dataset=n)
                      for n, d in parsed.items()], ignore_index=True)[["dataset", "status", "rows"]]
    S["labels"] = "all counts Measured (Chicago Data Portal, downloaded by script 23); thresholds in the checks [Assumed]; cell base rates depend on 311 reporting behaviour"
    S["problems"] = checks.problems
    return S, tab, stat, cells


def format_summary(S, tab, cells):
    L = ["SUMMARY (23)  Chicago pothole data check  [Chicago Data Portal; Measured]"]
    for n, r in S["datasets"].items():
        L.append(f"{n}: {r['rows']:,} rows, {r['date_min']} to {r['date_max']}, no coordinates {r['missing_coords']:,} ({pct(r['missing_coords_share'])}), "
                 f"outside city box {r['outside_box']:,}, exact duplicate rows {r['exact_duplicate_rows']:,}, duplicate ids {r['duplicate_ids']}")
        L.append("   status: " + ", ".join(f"{k} {v:,}" for k, v in r["status"].items()) + f"; flagged duplicates {r['duplicates_flagged']:,}, canceled {r['canceled']:,}")
        if "legacy_records" in r:
            by = ", ".join(f"{k} {v:,}" for k, v in list(r["legacy_by_month"].items())[:8])
            L.append(f"   legacy records (copied from the old system) {r['legacy_records']:,}" + (f": {by}" if by else ""))
        if "lag_days" in r:
            g = r["lag_days"]
            L.append(f"   days to complete/close: median {g['median']}, 90th percentile {g['p90']}, no end date {g['no_end']:,}, end before start {g['negative']:,}")
        if "rows_before_first_month" in r:
            L.append(f"   rows before the first planned month {r['rows_before_first_month']:,}; after the last planned month {r['rows_after_last_month']:,} (later data, not used)")
    ov = S["overlap"]
    ratio = "n/a" if ov["ratio"] is None else format(ov["ratio"], ".3f")
    L.append(f"source switch: old 311 ends {S['switch_day']}; days up to then in both datasets {ov['days']}, old non-duplicate rows {ov['old']:,}, "
             f"new {ov['new']:,}, new/old {ratio}")
    L.append("months around the switch (non-duplicate rows; stitched = old to the switch day, new after it):")
    L.append("  month     old_nondup  new_nondup  stitched  patched  flag")
    for m in tab.index:
        if "2018-06" <= m <= "2019-06":
            r = tab.loc[m]
            L.append(f"  {m}  {r['old_nondup']:>10,}  {r['new_nondup_not_canceled']:>10,}  {r['stitched_311']:>8,}  {r['patched_rows']:>7,}  {'LOW' if r['low_month_flag'] else ''}")
    L.append(f"months flagged low by the ratio rule (fewer than {C.CHICAGO_LOW_MONTH_RATIO:.0%} of the median of the previous 12 unflagged months; information only, from {C.CHICAGO_PANEL_FIRST_MONTH}): "
             + (", ".join(S["low_months"]) if S["low_months"] else "none"))
    L.append("gap months left out of the panel (fixed in config): " + (", ".join(f"{m} ({v:,} reports)" for m, v in S["gap_months"].items()) or "none"))
    L.append("per year (stitched 311 non-duplicate | patched rows | potholes filled):")
    for y, r in S["yearly"].items():
        L.append(f"  {y}: {r['stitched_311']:,} | {r['patched_rows']:,} | {r['patched_potholes_filled']:,}")
    c = S["cells"]
    L.append(f"H3 res {c['resolution']}: {c['cells_ever']:,} cells ever with a report; {c['universe_cells']:,} with a report in "
             f"{c['universe_years'][0]}-{c['universe_years'][1]} (gap months left out: {len(c['months_left_out'])})")
    L.append("  year  months  cells_with_report  cell_months_positive  base_rate_in_universe")
    for r in cells.itertuples():
        rate = "n/a" if pd.isna(r.base_rate) else format(r.base_rate, ".4f")
        L.append(f"  {r.year}  {r.months:>6}  {r.cells_reported:>17,}  {r.cell_months_positive:>20,}  {rate}")
    return L


# ---------------- main ----------------
def months_for(name, trial):
    ms = month_list(*C.CHICAGO_MONTHS[name])
    return ms[-2:] if trial else ms


def main():
    ap = argparse.ArgumentParser(description="Download and check the Chicago pothole data (script 23).")
    ap.add_argument("--trial", action="store_true", help="2 months of each dataset into data/raw/chicago_trial, no full checks")
    ap.add_argument("--check-only", action="store_true", help="check the saved files, no internet")
    a = ap.parse_args()
    t0 = time.time()
    out_dir = C.RAW / "chicago_trial" if a.trial else C.CHICAGO_RAW
    manifest = load_manifest(out_dir)
    ranges_path = Path(out_dir) / "range_counts_23.json"
    ranges = json.loads(ranges_path.read_text()) if ranges_path.exists() else {}
    checks = Checks()

    if not a.check_only:
        import requests
        session = requests.Session()
        token = os.environ.get("CHICAGO_APP_TOKEN")
        headers = {"X-App-Token": token} if token else None
        print(f"downloading to {out_dir} ({'trial: last 2 months' if a.trial else 'all months'}; app token {'set' if token else 'not set'})")
        try:
            for name in DATASETS:
                for m in months_for(name, a.trial):
                    status, n = download_month(session, name, m, out_dir, manifest, headers)
                    if status != "cached" or m == months_for(name, a.trial)[0]:
                        print(f"{name:8} {m}: {n:>7,} rows  {status}")
                    time.sleep(0.2 if status != "cached" else 0)
                if not a.trial and name not in ranges:
                    ranges[name] = outside_range_counts(session, name, headers)
                    Path(out_dir).mkdir(parents=True, exist_ok=True)
                    ranges_path.write_text(json.dumps(ranges, indent=2))
        except ApiError as e:
            print(f"\nSTOP: {e}\nFinished months are saved; run the same command again to carry on.")
            sys.exit(1)

    raw, bad = {}, {}
    for name in DATASETS:
        raw[name], bad[name] = read_months(out_dir, name, months_for(name, a.trial), manifest)

    if a.trial:
        print("\nSUMMARY (23, trial)  last 2 months of each dataset")
        for name in DATASETS:
            p = PARSERS[name](raw[name])
            cs = coord_stats(p["lat"], p["lon"], C.CHICAGO_BOX)
            for m in months_for(name, True):
                rec = manifest.get((name, m), {})
                checks.check(rec.get("rows") == rec.get("expected") and rec.get("rows") is not None,
                             f"{name} {m}: {rec.get('rows')} rows saved, server count {rec.get('expected')}")
            print(f"{name}: {len(p):,} rows, {p['date'].min()} to {p['date'].max()}, no coordinates {cs['missing']:,}, "
                  f"outside box {cs['outside']:,}, duplicate flagged {int(p['dup'].sum()):,}, statuses {sorted(map(str, p['status'].dropna().unique()))}")
        print("PROBLEMS: " + ("none" if not checks.problems else "; ".join(checks.problems)))
        print("TRIAL OK, run the full download next" if not checks.problems else "RESULT: look at the PROBLEM lines")
        return

    S, tab, stat, cells = analyse(raw, bad, ranges, checks)
    S["script"], S["download_dates"] = "23", sorted({v["downloaded_on"] for v in manifest.values()})
    RES_DIR.mkdir(parents=True, exist_ok=True)
    (RES_DIR / "summary_23.json").write_text(json.dumps(S, indent=2, default=str))
    tab.to_csv(RES_DIR / "monthly_counts_23.csv")
    stat.to_csv(RES_DIR / "status_counts_23.csv", index=False)
    cells.to_csv(RES_DIR / "cell_stats_23.csv", index=False)
    print()
    for line in format_summary(S, tab, cells):
        print(line)
    print(f"minutes {(time.time() - t0) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not checks.problems else "; ".join(checks.problems)))
    print("ALL CHECKS PASSED" if not checks.problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# IRAT major project | Phase 5 (prediction) | Tier 3 | script 25
#
# WHAT IT DOES
#   Builds the monthly weather features of the Phase 5 design (17 Dec 2026, section 4) for both cities.
#   Only data of the month itself is made here; script 26 shifts it so that month t never sees t+1.
#   1. CHICAGO (Open-Meteo historical archive, model ERA5, one grid point near the Loop, daily values in local time):
#        precip_mm (precipitation_sum, rain plus melted snow), rain_mm (rain_sum), tmax, tmin.
#      Monthly table, config.CHICAGO_PANEL_FIRST_MONTH to the last month of config.CHICAGO_MONTHS (2011-01 to 2026-11):
#        days, rain_mm, precip_mm, heavy_rain_days (rain_sum >= config.HEAVY_RAIN_MM), freeze_thaw_days
#        (tmin < 0 C and tmax > 0 C on the same day). One request per year; finished years are saved in
#        data/raw/weather/chicago/ and are never fetched again, so a rerun gives the same table.
#   2. BENGALURU (IMD 0.25 degree daily gridded rainfall, years config.IMD_YEARS = 2019 to 2024, downloaded with the
#      imdlib package, one file per year in data/raw/imd/rain/). Every grid value is treated as the centre of a
#      0.25 x 0.25 degree square [Assumed]. Each of the 198 wards gets the area-weighted mean of the squares it
#      overlaps (areas in UTM metres, weights add up to 1, joined on ward NUMBER). Monthly table per ward:
#        days, rain_mm, heavy_rain_days (ward-mean rain >= config.HEAVY_RAIN_MM that day).
#      Missing grid values (IMD marks them -999) are never filled: a ward-day that touches one is missing, and the
#      script stops with a PROBLEM line if there is any.
#   Writes data/processed/weather/: chicago_weather_monthly.csv, bengaluru_ward_rain_monthly.csv.gz
#   and results/phase5_25_weather/: summary_25.json, chicago_weather_monthly_25.csv, ward_cell_weights_25.csv,
#     bengaluru_rain_by_year_25.csv
#
# HOW TO RUN (laptop, D:\irat-major, inside .venv)
#   pip install imdlib requests                       (once; also in requirements.txt)
#   python scripts\25_weather.py                      both cities, about 5 to 15 minutes [Assumed]
#   python scripts\25_weather.py --only chicago       or --only imd (if one server is slow, run the other first)
#   Needs internet the first time. IMD files are about 25 MB per year (about 150 MB in all). If the IMD server
#   answers with an error, run the same command again later: finished files are kept.
#   python -m pytest tests\test_weather.py -q
#
# EXPECTED [Assumed sanity limits]
#   Chicago: 5,813 days with no gap, 191 months, yearly precipitation 500 to 1,500 mm (Chicago is about 950 mm),
#   freeze-thaw days in winter and early spring and none in July, a few heavy-rain days in the whole period.
#   Bengaluru: every ward has weights adding up to 1, 198 wards x 72 months, 2,192 days, no missing value, ward-mean
#   yearly rainfall 400 to 2,200 mm (Bengaluru is about 900 mm). Then ALL CHECKS PASSED.
#
# PASTE BACK
#   Everything from "SUMMARY (25)" to the end.
#
# DATA AND CITATIONS (to check before the paper)
#   Weather data by Open-Meteo.com (CC BY 4.0, free for non-commercial use), based on ERA5 reanalysis (Copernicus
#   Climate Change Service; the usual citation is Hersbach et al. 2020, Q. J. R. Meteorol. Soc.). IMD gridded rainfall:
#   India Meteorological Department, Pune; cite Pai et al. 2014 (as in the context file). Check both references.
# ---------------------------------------------------------------------------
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
from irat import config as C  # noqa: E402

RAW_CHI = C.WEATHER_RAW / "chicago"
RAW_IMD = C.IMD_DIR
OUT_DIR = C.PROCESSED / "weather"
RES_DIR = C.RESULTS / "phase5_25_weather"
OM_DAILY = ("precipitation_sum", "rain_sum", "temperature_2m_max", "temperature_2m_min")
OM_NAMES = {"precipitation_sum": "precip_mm", "rain_sum": "rain_mm", "temperature_2m_max": "tmax_c", "temperature_2m_min": "tmin_c"}
IMD_GRID = dict(lat0=6.5, lon0=66.5, step=0.25, nlat=129, nlon=135)    # [Measured: imdlib grid "r025"; IMD 0.25 degree rainfall]
CHI_YEAR_MM = (500.0, 1500.0)           # [Assumed] sanity limits, yearly precipitation in Chicago
CHI_TEMP_C = (-45.0, 48.0)              # [Assumed] sanity limits for daily temperature
BLR_YEAR_MM = (400.0, 2200.0)           # [Assumed] sanity limits, yearly ward-mean rainfall in Bengaluru
BLR_DAY_MAX_MM = 600.0                  # [Assumed] sanity limit for one ward-day
WEIGHT_TOL = 1e-4
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def share(a, b):
    """a / b, or None when b is 0 (no division by zero)."""
    return None if not b else a / b


class WeatherError(Exception):
    pass


# ---------------- pure functions (tested in tests/test_weather.py) ----------------
def month_list(first, last):
    """['YYYY-MM', ...] from first to last, both included."""
    return [str(p) for p in pd.period_range(first, last, freq="M")]


def month_end(month):
    return (pd.Period(month, freq="M") + 1).start_time - pd.Timedelta(days=1)


def freeze_thaw(tmin, tmax):
    """True on days with tmin < 0 C and tmax > 0 C. A missing value gives False (missing days are checked elsewhere)."""
    a, b = np.asarray(tmin, float), np.asarray(tmax, float)
    with np.errstate(invalid="ignore"):
        return (a < 0.0) & (b > 0.0)


def daily_to_monthly(d, heavy_mm):
    """d: DataFrame(date, precip_mm, rain_mm, tmax_c, tmin_c), one row per day. Returns one row per month with
    days, rain_mm, precip_mm, heavy_rain_days, freeze_thaw_days."""
    x = d.copy()
    x["month"] = pd.to_datetime(x["date"]).dt.to_period("M").astype(str)
    x["heavy"] = (x["rain_mm"] >= heavy_mm).astype(int)
    x["ft"] = freeze_thaw(x["tmin_c"], x["tmax_c"]).astype(int)
    g = x.groupby("month")
    out = pd.DataFrame({"days": g.size(), "rain_mm": g["rain_mm"].sum().round(2), "precip_mm": g["precip_mm"].sum().round(2),
                        "heavy_rain_days": g["heavy"].sum(), "freeze_thaw_days": g["ft"].sum()})
    return out.reset_index()


def _col(daily, name, model):
    for k in (name, f"{name}_{model}"):
        if k in daily:
            return daily[k]
    raise WeatherError(f"Open-Meteo answer has no column {name} (columns: {sorted(daily)})")


def parse_open_meteo(js, tz, model):
    """Open-Meteo daily answer -> DataFrame(date, precip_mm, rain_mm, tmax_c, tmin_c). Checks the time zone, the units
    and that every column has one value per day; missing values stay NaN (counted by the checks)."""
    if js.get("timezone") != tz:
        raise WeatherError(f"time zone {js.get('timezone')!r}, expected {tz!r}")
    if "daily" not in js or "time" not in js["daily"]:
        raise WeatherError("Open-Meteo answer has no daily/time")
    daily, units = js["daily"], js.get("daily_units", {})
    for v in ("precipitation_sum", "rain_sum"):
        if units.get(v) != "mm":
            raise WeatherError(f"unit of {v} is {units.get(v)!r}, expected 'mm'")
    for v in ("temperature_2m_max", "temperature_2m_min"):
        if "C" not in str(units.get(v)):
            raise WeatherError(f"unit of {v} is {units.get(v)!r}, expected Celsius")
    t = daily["time"]
    out = {"date": pd.to_datetime(pd.Series(t))}
    for v in OM_DAILY:
        vals = _col(daily, v, model)
        if len(vals) != len(t):
            raise WeatherError(f"{v}: {len(vals)} values for {len(t)} days")
        out[OM_NAMES[v]] = pd.to_numeric(pd.Series(vals, dtype=object), errors="coerce")
    return pd.DataFrame(out)[["date", "precip_mm", "rain_mm", "tmax_c", "tmin_c"]]


def http_get_json(session, url, params, tries=6, sleep=time.sleep, timeout=90):
    """GET with waiting and retries on rate limits and server errors; stops on any other answer."""
    last = "no answer"
    for k in range(tries):
        try:
            r = session.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                js = r.json()
                if isinstance(js, dict) and js.get("error"):
                    reason = str(js.get("reason", "unknown"))
                    hint = " Run the same command again later." if "limit" in reason.lower() else ""
                    raise WeatherError(f"Open-Meteo error: {reason}.{hint}")
                return js
            last = f"HTTP {r.status_code}"
            if r.status_code not in (429, 500, 502, 503, 504):
                raise WeatherError(f"Open-Meteo {last}: {str(r.text)[:200]}")
        except (OSError, ValueError) as e:
            last = f"{type(e).__name__}: {e}"
        sleep(min(60, 2 ** (k + 1)))
    raise WeatherError(f"Open-Meteo did not answer after {tries} tries (last: {last}). Run the same command again later.")


def year_range(year, first_day, last_day):
    """First and last day to fetch in a year, inside [first_day, last_day]; None when the year is outside."""
    a, b = max(pd.Timestamp(year, 1, 1), pd.Timestamp(first_day)), min(pd.Timestamp(year, 12, 31), pd.Timestamp(last_day))
    return None if a > b else (a, b)


# ---- IMD ----
def expected_imd_size(year):
    days = 366 if pd.Timestamp(year, 12, 31).day_of_year == 366 else 365
    return days * IMD_GRID["nlat"] * IMD_GRID["nlon"] * 4


def imd_path(year, imd_dir=RAW_IMD):
    return Path(imd_dir) / "rain" / f"{year}.grd"


def cell_index_range(lo, hi, origin, step=IMD_GRID["step"]):
    """Indices of the grid squares (square i is centred on origin + i x step) that a span lo..hi touches."""
    return int(np.floor((lo - origin) / step + 0.5)), int(np.floor((hi - origin) / step + 0.5))


def ward_cell_weights(wards_ll, utm_crs):
    """Area weights of the 0.25 degree IMD squares for every ward. wards_ll: GeoDataFrame(ward_no, geometry) in
    EPSG:4326. Returns DataFrame(ward_no, lat_idx, lon_idx, lat, lon, w) where w = overlap area / ward area, so
    the weights of one ward add up to 1."""
    import geopandas as gpd
    import shapely
    g = IMD_GRID
    minx, miny, maxx, maxy = wards_ll.total_bounds
    j0, j1 = cell_index_range(minx, maxx, g["lon0"])
    i0, i1 = cell_index_range(miny, maxy, g["lat0"])
    if i0 < 0 or j0 < 0 or i1 >= g["nlat"] or j1 >= g["nlon"]:
        raise ValueError("wards lie outside the IMD grid")
    h = g["step"] / 2.0
    cells = [(i, j, g["lat0"] + i * g["step"], g["lon0"] + j * g["step"]) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1)]
    boxes = gpd.GeoDataFrame({"lat_idx": [c[0] for c in cells], "lon_idx": [c[1] for c in cells],
                              "lat": [c[2] for c in cells], "lon": [c[3] for c in cells]},
                             geometry=[shapely.box(c[3] - h, c[2] - h, c[3] + h, c[2] + h) for c in cells], crs=4326).to_crs(utm_crs)
    wu = wards_ll.to_crs(utm_crs)
    rows = []
    for ward_no, geom in zip(wu["ward_no"], wu.geometry):
        a = geom.area
        if a <= 0:
            raise ValueError(f"ward {ward_no} has no area")
        for b in boxes.itertuples():
            ov = geom.intersection(b.geometry).area
            if ov > 0:
                rows.append((int(ward_no), b.lat_idx, b.lon_idx, b.lat, b.lon, ov / a))
    return pd.DataFrame(rows, columns=["ward_no", "lat_idx", "lon_idx", "lat", "lon", "w"])


def read_imd_window(path, year, i0, i1, j0, j1):
    """Daily rain of the squares lat_idx i0..i1, lon_idx j0..j1 from one IMD year file (little-endian float32,
    days x 129 x 135). Negative values (IMD uses -999) become NaN. Returns array (days, n_lat, n_lon)."""
    if not Path(path).exists():
        raise WeatherError(f"missing IMD file {path}")
    size = Path(path).stat().st_size
    if size != expected_imd_size(year):
        raise WeatherError(f"{path}: {size} bytes, expected {expected_imd_size(year)} (incomplete download?)")
    g = IMD_GRID
    days = size // (4 * g["nlat"] * g["nlon"])
    a = np.memmap(path, dtype="<f4", mode="r", shape=(days, g["nlat"], g["nlon"]))
    w = np.array(a[:, i0:i1 + 1, j0:j1 + 1], dtype=np.float64)
    del a
    w[w < 0] = np.nan
    return w


def ward_daily_values(window, weights, i0, j0):
    """Area-weighted daily value per ward. window: (days, n_lat, n_lon) from read_imd_window (window origin i0, j0 =
    first lat_idx, lon_idx); weights from ward_cell_weights. A ward-day that touches a missing square is NaN.
    Returns (array days x wards, ward numbers in column order)."""
    days, nlat, nlon = window.shape
    wards = sorted(weights["ward_no"].unique())
    pos = {w: k for k, w in enumerate(wards)}
    W = np.zeros((len(wards), nlat * nlon))
    for r in weights.itertuples():
        W[pos[r.ward_no], (r.lat_idx - i0) * nlon + (r.lon_idx - j0)] = r.w
    flat = window.reshape(days, -1)
    miss = np.isnan(flat)
    vals = np.nan_to_num(flat) @ W.T
    bad = (miss.astype(float) @ (W > 0).astype(float).T) > 0
    vals[bad] = np.nan
    return vals, wards


def ward_monthly(daily, dates, wards, heavy_mm):
    """daily: array days x wards; dates: the days. Per ward and month: days, rain_mm (sum), heavy_rain_days, missing_days.
    A month with a missing day has NaN rain and heavy days (never a short sum)."""
    df = pd.DataFrame(daily, index=pd.DatetimeIndex(dates), columns=wards)
    per = df.index.to_period("M")
    days = df.groupby(per).size()
    miss = df.isna().groupby(per).sum()
    rain = df.groupby(per).sum()
    heavy = (df >= heavy_mm).groupby(per).sum().astype(float)
    rain, heavy = rain.where(miss == 0), heavy.where(miss == 0)

    def long(t, name):
        s = t.stack()
        s.index.names = ["month", "ward_no"]
        return s.rename(name)
    out = pd.concat([long(rain, "rain_mm"), long(heavy, "heavy_rain_days"), long(miss, "missing_days")], axis=1).reset_index()
    out["month"] = out["month"].astype(str)
    out["days"] = out["month"].map(days.rename(index=str))
    out["rain_mm"] = out["rain_mm"].round(2)
    return out[["ward_no", "month", "days", "rain_mm", "heavy_rain_days", "missing_days"]].sort_values(["ward_no", "month"]).reset_index(drop=True)


# ---------------- Chicago ----------------
def fetch_chicago(session, first_day, last_day, sleep=time.sleep):
    """Daily weather for the Chicago point, year by year, cached in data/raw/weather/chicago. A note about the download
    (model, point asked and returned, date of each download) is kept in openmeteo_meta.json and survives reruns.
    Returns (daily, meta)."""
    RAW_CHI.mkdir(parents=True, exist_ok=True)
    meta_path = RAW_CHI / "openmeteo_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update(model=C.OPEN_METEO_MODEL, requested_point=list(C.CHICAGO_WEATHER_POINT), timezone=C.CHICAGO_WEATHER_TZ, url=C.OPEN_METEO_URL)
    meta.setdefault("years", {})
    frames = []
    for year in range(first_day.year, last_day.year + 1):
        rng = year_range(year, first_day, last_day)
        if rng is None:
            continue
        a, b = rng
        path = RAW_CHI / f"openmeteo_{year}.csv"
        if path.exists():
            d = pd.read_csv(path, parse_dates=["date"])
            status = "cached"
        else:
            params = {"latitude": C.CHICAGO_WEATHER_POINT[0], "longitude": C.CHICAGO_WEATHER_POINT[1],
                      "start_date": a.strftime("%Y-%m-%d"), "end_date": b.strftime("%Y-%m-%d"), "daily": ",".join(OM_DAILY),
                      "timezone": C.CHICAGO_WEATHER_TZ, "models": C.OPEN_METEO_MODEL,
                      "temperature_unit": "celsius", "precipitation_unit": "mm"}
            js = http_get_json(session, C.OPEN_METEO_URL, params, sleep=sleep)
            d = parse_open_meteo(js, C.CHICAGO_WEATHER_TZ, C.OPEN_METEO_MODEL)
            meta["returned_point"] = [js.get("latitude"), js.get("longitude")]
            tmp = path.with_suffix(".part")
            d.to_csv(tmp, index=False)
            tmp.replace(path)
            meta["years"][str(year)] = dict(rows=int(len(d)), downloaded_on=date.today().isoformat())
            meta_path.write_text(json.dumps(meta, indent=2))
            status = "downloaded"
            sleep(1.0)
        print(f"chicago {year}: {len(d)} days ({status})")
        frames.append(d)
    return pd.concat(frames, ignore_index=True), meta


def check_chicago(daily, monthly, first_month, last_month):
    days = pd.date_range(pd.Timestamp(first_month + "-01"), month_end(last_month))
    dup = int(daily["date"].duplicated().sum())
    missing_days = sorted(set(days) - set(daily["date"]))
    check(dup == 0 and not missing_days and len(daily) == len(days),
          f"{len(daily):,} daily rows for {len(days):,} days {days[0].date()} to {days[-1].date()}; duplicates {dup}, missing days {len(missing_days)}")
    nan = int(daily[["precip_mm", "rain_mm", "tmax_c", "tmin_c"]].isna().sum().sum())
    check(nan == 0, f"{nan} missing weather values")
    check(bool((daily["tmin_c"] <= daily["tmax_c"] + 1e-9).all()), "tmin never above tmax")
    check(bool((daily["rain_mm"] <= daily["precip_mm"] + 0.05).all() and (daily[["precip_mm", "rain_mm"]] >= 0).all().all()),
          "rain never above precipitation, nothing negative")
    lo, hi = float(daily["tmin_c"].min()), float(daily["tmax_c"].max())
    check(CHI_TEMP_C[0] <= lo and hi <= CHI_TEMP_C[1], f"temperatures {lo:.1f} to {hi:.1f} C (limits {CHI_TEMP_C[0]:.0f} to {CHI_TEMP_C[1]:.0f})")
    exp_months = month_list(first_month, last_month)
    check(list(monthly["month"]) == exp_months, f"{len(monthly)} months {monthly['month'].iloc[0]} to {monthly['month'].iloc[-1]} (expected {len(exp_months)})")
    cal = [(month_end(m) - pd.Timestamp(m + "-01")).days + 1 for m in exp_months]
    check(list(monthly["days"]) == cal, "days per month match the calendar")
    yr = monthly.assign(year=monthly["month"].str[:4].astype(int)).groupby("year").agg(n=("month", "size"), p=("precip_mm", "sum"))
    full = yr[yr["n"] == 12]
    bad = full[(full["p"] < CHI_YEAR_MM[0]) | (full["p"] > CHI_YEAR_MM[1])]
    check(bad.empty and len(full) > 0, f"yearly precipitation in {len(full)} full years: {full['p'].min():.0f} to {full['p'].max():.0f} mm, mean {full['p'].mean():.0f} "
          f"(limits {CHI_YEAR_MM[0]:.0f} to {CHI_YEAR_MM[1]:.0f}" + ("" if bad.empty else f"; outside: {dict(bad['p'].round(0))}") + ")")
    moy = monthly.assign(m=monthly["month"].str[5:].astype(int)).groupby("m")["freeze_thaw_days"].mean()
    check(moy.loc[[6, 7, 8]].sum() == 0 and moy.loc[[12, 1, 2, 3]].sum() > 0, "freeze-thaw days occur in winter and early spring and never in June to August")
    check(int(monthly["heavy_rain_days"].sum()) > 0, f"{int(monthly['heavy_rain_days'].sum())} heavy-rain days (rain >= {C.HEAVY_RAIN_MM:g} mm) in the whole period")
    return yr, moy


# ---------------- Bengaluru ----------------
def ensure_imd_files(years):
    import imdlib
    RAW_IMD.mkdir(parents=True, exist_ok=True)
    for y in years:
        p = imd_path(y)
        if p.exists() and p.stat().st_size == expected_imd_size(y):
            print(f"imd {y}: saved file ({p.stat().st_size / 1e6:.1f} MB)")
            continue
        print(f"imd {y}: downloading with imdlib ...")
        imdlib.get_data("rain", y, y, fn_format="yearwise", file_dir=str(RAW_IMD))      # swallows HTTP errors, so check the file
        if not p.exists() or p.stat().st_size != expected_imd_size(y):
            raise WeatherError(f"IMD {y} was not downloaded correctly (file {p}). Run the same command again later; "
                               "if it keeps failing, download the file by hand from imdpune.gov.in and save it there.")


def build_bengaluru():
    import geopandas as gpd
    from irat.wards import load_wards
    wards = load_wards()
    wll = gpd.GeoDataFrame(wards[["ward_no", "geometry"]], crs=4326)
    weights = ward_cell_weights(wll, C.UTM_BENGALURU)
    y0, y1 = C.IMD_YEARS
    years = list(range(y0, y1 + 1))
    ensure_imd_files(years)
    i0, i1 = int(weights["lat_idx"].min()), int(weights["lat_idx"].max())
    j0, j1 = int(weights["lon_idx"].min()), int(weights["lon_idx"].max())
    vals, dates = [], []
    for y in years:
        w = read_imd_window(imd_path(y), y, i0, i1, j0, j1)
        v, order = ward_daily_values(w, weights, i0, j0)
        vals.append(v)
        dates.append(pd.date_range(f"{y}-01-01", periods=len(v)))
        print(f"imd {y}: {len(v)} days read for {len(order)} wards")
    daily, dates = np.vstack(vals), pd.DatetimeIndex(np.concatenate([d.values for d in dates]))
    monthly = ward_monthly(daily, dates, order, C.HEAVY_RAIN_MM)
    return wards, weights, (i0, i1, j0, j1), daily, dates, order, monthly


def check_bengaluru(wards, weights, daily, dates, order, monthly):
    n_w = wards["ward_no"].nunique()
    sums = weights.groupby("ward_no")["w"].sum()
    check(set(sums.index) == set(wards["ward_no"]) and (abs(sums - 1) <= WEIGHT_TOL).all(),
          f"weights of all {len(sums)} wards add up to 1 (largest error {float((sums - 1).abs().max()):.2e}); {weights[['lat_idx', 'lon_idx']].drop_duplicates().shape[0]} "
          f"IMD squares used, {weights.groupby('ward_no').size().mean():.1f} per ward (min {int(weights.groupby('ward_no').size().min())}, max {int(weights.groupby('ward_no').size().max())})")
    y0, y1 = C.IMD_YEARS
    exp_days = (pd.Timestamp(y1, 12, 31) - pd.Timestamp(y0, 1, 1)).days + 1
    check(len(dates) == exp_days and daily.shape == (exp_days, n_w), f"{len(dates):,} days x {daily.shape[1]} wards (expected {exp_days:,} x {n_w})")
    miss = int(np.isnan(daily).sum())
    check(miss == 0, f"{miss} ward-days missing (IMD -999 touched)")
    mx = float(np.nanmax(daily))
    check(mx <= BLR_DAY_MAX_MM, f"largest ward-day rain {mx:.0f} mm (limit {BLR_DAY_MAX_MM:.0f}); heaviest day {dates[int(np.nanargmax(np.nanmax(daily, axis=1)))].date()}")
    check(len(monthly) == n_w * len(month_list(f"{y0}-01", f"{y1}-12")) and monthly["rain_mm"].notna().all(),
          f"{len(monthly):,} ward-months ({n_w} wards x {len(month_list(f'{y0}-01', f'{y1}-12'))} months), none missing")
    byy = monthly.assign(year=monthly["month"].str[:4].astype(int)).groupby(["year", "ward_no"])["rain_mm"].sum().groupby("year").agg(["mean", "min", "max"])
    bad = byy[(byy["mean"] < BLR_YEAR_MM[0]) | (byy["mean"] > BLR_YEAR_MM[1])]
    check(bad.empty, f"yearly ward-mean rainfall {byy['mean'].min():.0f} to {byy['mean'].max():.0f} mm (limits {BLR_YEAR_MM[0]:.0f} to {BLR_YEAR_MM[1]:.0f})")
    return byy


def main():
    ap = argparse.ArgumentParser(description="Monthly weather features for Chicago and Bengaluru (script 25).")
    ap.add_argument("--only", choices=("chicago", "imd"), help="run one part only")
    a = ap.parse_args()
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    S = dict(script="25", heavy_rain_mm=C.HEAVY_RAIN_MM)
    lines = []

    if a.only in (None, "chicago"):
        import requests
        first_m, last_m = C.CHICAGO_PANEL_FIRST_MONTH, C.CHICAGO_MONTHS["311_new"][1]
        first_day, last_day = pd.Timestamp(first_m + "-01"), month_end(last_m)
        try:
            daily, meta = fetch_chicago(requests.Session(), first_day, last_day)
        except WeatherError as e:
            print(f"\nSTOP: {e}\nFinished years are saved; run the same command again to carry on.")
            sys.exit(1)
        daily = daily.sort_values("date").reset_index(drop=True)
        monthly = daily_to_monthly(daily, C.HEAVY_RAIN_MM)
        yr, moy = check_chicago(daily, monthly, first_m, last_m)
        monthly.to_csv(OUT_DIR / "chicago_weather_monthly.csv", index=False)
        monthly.to_csv(RES_DIR / "chicago_weather_monthly_25.csv", index=False)
        S["chicago"] = dict(first_month=first_m, last_month=last_m, days=int(len(daily)), months=int(len(monthly)), requested_point=meta["requested_point"],
                            returned_point=meta.get("returned_point"), download_dates=sorted({v["downloaded_on"] for v in meta["years"].values()}), model=meta["model"], timezone=meta["timezone"],
                            yearly_precip_mean_mm=round(float(yr[yr['n'] == 12]['p'].mean()), 1), heavy_rain_days=int(monthly["heavy_rain_days"].sum()),
                            freeze_thaw_days=int(monthly["freeze_thaw_days"].sum()), freeze_thaw_mean_by_month={int(k): round(float(v), 2) for k, v in moy.items()},
                            share_months_with_heavy_rain=round(float((monthly["heavy_rain_days"] > 0).mean()), 3))
        c = S["chicago"]
        lines += ["CHICAGO  Open-Meteo ERA5, one point, daily -> monthly",
                  f"  point requested {c['requested_point']}, grid point returned {c['returned_point']}; {c['days']:,} days, {c['months']} months {first_m} to {last_m}",
                  f"  precipitation per full year: mean {c['yearly_precip_mean_mm']:.0f} mm; heavy-rain days (rain >= {C.HEAVY_RAIN_MM:g} mm): {c['heavy_rain_days']} "
                  f"in {c['share_months_with_heavy_rain'] * 100:.0f}% of months; freeze-thaw days: {c['freeze_thaw_days']}",
                  "  mean freeze-thaw days per month of year (Jan..Dec): " + ", ".join(f"{moy[m]:.1f}" for m in range(1, 13))]

    if a.only in (None, "imd"):
        try:
            wards, weights, win, daily_b, dates, order, mon_b = build_bengaluru()
        except WeatherError as e:
            print(f"\nSTOP: {e}\nFinished files are saved; run the same command again to carry on.")
            sys.exit(1)
        byy = check_bengaluru(wards, weights, daily_b, dates, order, mon_b)
        mon_b.to_csv(OUT_DIR / "bengaluru_ward_rain_monthly.csv.gz", index=False)
        weights.assign(w=weights["w"].round(6)).to_csv(RES_DIR / "ward_cell_weights_25.csv", index=False)
        byy.round(1).to_csv(RES_DIR / "bengaluru_rain_by_year_25.csv")
        S["bengaluru"] = dict(years=list(C.IMD_YEARS), wards=int(len(order)), ward_months=int(len(mon_b)), days=int(len(dates)),
                              imd_squares=int(weights[["lat_idx", "lon_idx"]].drop_duplicates().shape[0]),
                              squares_per_ward_mean=round(float(weights.groupby("ward_no").size().mean()), 2),
                              ward_mean_rain_by_year_mm={int(k): round(float(v), 1) for k, v in byy["mean"].items()},
                              heavy_ward_days=int((daily_b >= C.HEAVY_RAIN_MM).sum()), heavy_days_any_ward=int((daily_b >= C.HEAVY_RAIN_MM).any(axis=1).sum()))
        b = S["bengaluru"]
        lines += ["BENGALURU  IMD 0.25 degree daily rainfall, area-weighted per ward",
                  f"  {b['wards']} wards, {b['days']:,} days ({C.IMD_YEARS[0]} to {C.IMD_YEARS[1]}), {b['ward_months']:,} ward-months; {b['imd_squares']} IMD squares, "
                  f"{b['squares_per_ward_mean']:.1f} per ward",
                  "  ward-mean rainfall by year (mm): " + ", ".join(f"{k} {v:.0f}" for k, v in b["ward_mean_rain_by_year_mm"].items()),
                  f"  heavy ward-days (>= {C.HEAVY_RAIN_MM:g} mm): {b['heavy_ward_days']:,} in {b['heavy_days_any_ward']} calendar days"]

    S["problems"] = problems
    S["labels"] = ("weather Measured/reanalysis (Open-Meteo ERA5 for Chicago, IMD gridded rainfall for Bengaluru); IMD grid value taken as the centre of a "
                   "0.25 degree square [Assumed]; Chicago one grid point [Assumed]; heavy-rain threshold and all check limits [Assumed]")
    (RES_DIR / "summary_25.json").write_text(json.dumps(S, indent=2, default=str))
    print("\nSUMMARY (25)  monthly weather features")
    for ln in lines:
        print(ln)
    print(f"minutes {(time.time() - t0) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

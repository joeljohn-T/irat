"""Phase 5: script 25 (monthly weather). No internet: hand-made Open-Meteo answers and a small made-up IMD file stand in."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("weather25", ROOT / "scripts" / "25_weather.py")
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
from irat import config as C  # noqa: E402

TZ, MODEL = C.CHICAGO_WEATHER_TZ, C.OPEN_METEO_MODEL


def _answer(n=3, suffix="", tz=TZ, drop=None, short=None):
    t = [f"2020-01-0{i + 1}" for i in range(n)]
    daily = {"time": t,
             f"precipitation_sum{suffix}": [1.0, 30.0, None][:n], f"rain_sum{suffix}": [0.5, 26.0, 0.0][:n],
             f"temperature_2m_max{suffix}": [2.0, 5.0, -1.0][:n], f"temperature_2m_min{suffix}": [-3.0, -6.0, -9.0][:n]}
    if drop:
        daily.pop(drop)
    if short:
        daily[short] = daily[short][:-1]
    return {"timezone": tz, "latitude": 41.9, "longitude": -87.6,
            "daily_units": {"precipitation_sum": "mm", "rain_sum": "mm", "temperature_2m_max": "°C", "temperature_2m_min": "°C"}, "daily": daily}


# ---------------- Open-Meteo answer ----------------
def test_parse_open_meteo_plain_and_suffixed_names():
    for suffix in ("", "_era5"):
        d = w.parse_open_meteo(_answer(suffix=suffix), TZ, MODEL)
        assert list(d.columns) == ["date", "precip_mm", "rain_mm", "tmax_c", "tmin_c"] and len(d) == 3
        assert d["rain_mm"].tolist() == [0.5, 26.0, 0.0] and np.isnan(d["precip_mm"].iloc[2])      # missing stays NaN
        assert d["date"].iloc[0] == pd.Timestamp("2020-01-01")


def test_parse_open_meteo_refuses_bad_answers():
    with pytest.raises(w.WeatherError):
        w.parse_open_meteo(_answer(tz="GMT"), TZ, MODEL)
    with pytest.raises(w.WeatherError):
        w.parse_open_meteo(_answer(drop="rain_sum"), TZ, MODEL)
    with pytest.raises(w.WeatherError):
        w.parse_open_meteo(_answer(short="rain_sum"), TZ, MODEL)
    bad = _answer()
    bad["daily_units"]["rain_sum"] = "inch"
    with pytest.raises(w.WeatherError):
        w.parse_open_meteo(bad, TZ, MODEL)


class _Resp:
    def __init__(self, code, js=None, text=""):
        self.status_code, self._js, self.text = code, js, text

    def json(self):
        return self._js


class _Session:
    def __init__(self, resps):
        self.resps, self.calls = list(resps), 0

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        r = self.resps.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_http_retries_then_succeeds_and_stops_on_errors():
    waits = []
    s = _Session([_Resp(429), OSError("reset"), _Resp(200, {"ok": 1})])
    assert w.http_get_json(s, "u", {}, sleep=waits.append) == {"ok": 1} and s.calls == 3 and len(waits) == 2
    with pytest.raises(w.WeatherError, match="again later"):
        w.http_get_json(_Session([_Resp(200, {"error": True, "reason": "Hourly API request limit exceeded"})]), "u", {}, sleep=lambda x: None)
    with pytest.raises(w.WeatherError):
        w.http_get_json(_Session([_Resp(400, text="bad")]), "u", {}, sleep=lambda x: None)
    with pytest.raises(w.WeatherError, match="did not answer"):
        w.http_get_json(_Session([_Resp(503)] * 2), "u", {}, tries=2, sleep=lambda x: None)


def test_year_range_inside_the_planned_period():
    f, l = pd.Timestamp("2011-01-01"), pd.Timestamp("2026-11-30")
    assert w.year_range(2015, f, l) == (pd.Timestamp("2015-01-01"), pd.Timestamp("2015-12-31"))
    assert w.year_range(2026, f, l) == (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-11-30"))
    assert w.year_range(2027, f, l) is None and w.year_range(2010, f, l) is None


# ---------------- daily -> monthly ----------------
def test_freeze_thaw_definition():
    got = w.freeze_thaw([-1, 0, -5, -5, np.nan, 1], [1, 5, 0, -1, 3, 3])
    assert got.tolist() == [True, False, False, False, False, False]


def test_daily_to_monthly_known_numbers():
    dates = pd.date_range("2020-01-30", "2020-03-01")          # 2 January days, 29 February days (leap year), 1 March day
    d = pd.DataFrame({"date": dates, "precip_mm": 2.0, "rain_mm": 1.0, "tmax_c": 5.0, "tmin_c": -2.0})
    d.loc[d["date"] == "2020-02-10", "rain_mm"] = 25.0             # exactly the threshold counts
    d.loc[d["date"] == "2020-02-11", "rain_mm"] = 24.99
    d.loc[d["date"] == "2020-01-31", ["tmin_c", "tmax_c"]] = [1.0, 8.0]      # no freeze that day
    m = w.daily_to_monthly(d, 25.0).set_index("month")
    assert list(m.index) == ["2020-01", "2020-02", "2020-03"] and m["days"].tolist() == [2, 29, 1]
    assert m.loc["2020-02", "heavy_rain_days"] == 1 and m.loc["2020-01", "heavy_rain_days"] == 0
    assert m.loc["2020-02", "rain_mm"] == pytest.approx(27 * 1.0 + 25.0 + 24.99)          # 29 days: 27 at 1 mm, the 10th and the 11th
    assert m.loc["2020-02", "freeze_thaw_days"] == 29 and m.loc["2020-01", "freeze_thaw_days"] == 1
    assert m["precip_mm"].sum() == pytest.approx(32 * 2.0)


def test_month_helpers():
    assert w.month_list("2018-11", "2019-02") == ["2018-11", "2018-12", "2019-01", "2019-02"]
    assert w.month_end("2020-02") == pd.Timestamp("2020-02-29") and w.month_end("2026-11") == pd.Timestamp("2026-11-30")


def test_share_no_division_by_zero():
    assert w.share(1, 0) is None and w.share(1, 4) == 0.25


def _chicago_daily(first="2011-01-01", last="2026-11-30", seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(first, last)
    doy = dates.day_of_year.to_numpy()
    tmean = 10 + 14 * np.sin((doy - 110) / 365.25 * 2 * np.pi)
    tmax, tmin = tmean + 5 + np.abs(rng.normal(0, 3, len(dates))), tmean - 5 - np.abs(rng.normal(0, 3, len(dates)))
    rain = np.where(rng.random(len(dates)) < 0.35, rng.exponential(7.5, len(dates)), 0.0)
    return pd.DataFrame({"date": dates, "precip_mm": rain * 1.0, "rain_mm": rain, "tmax_c": tmax, "tmin_c": tmin})


def test_check_chicago_passes_on_clean_data_and_flags_a_gap():
    w.problems.clear()
    d = _chicago_daily()
    m = w.daily_to_monthly(d, C.HEAVY_RAIN_MM)
    w.check_chicago(d, m, "2011-01", "2026-11")
    assert not w.problems, w.problems
    w.problems.clear()
    d2 = d[d["date"] != "2015-06-15"]
    w.check_chicago(d2, w.daily_to_monthly(d2, C.HEAVY_RAIN_MM), "2011-01", "2026-11")
    assert any("missing days 1" in p for p in w.problems)
    w.problems.clear()


# ---------------- IMD grid: ward -> square join ----------------
def _wards_gdf(boxes):
    import geopandas as gpd
    import shapely
    return gpd.GeoDataFrame({"ward_no": list(boxes)}, geometry=[shapely.box(*b) for b in boxes.values()], crs=4326)


def test_cell_index_range():
    assert w.cell_index_range(77.45, 77.55, 66.5) == (44, 44)          # square 44 is centred on 77.5 and spans 77.375 to 77.625
    assert w.cell_index_range(77.55, 77.70, 66.5) == (44, 45)
    assert w.cell_index_range(77.62, 77.63, 66.5) == (44, 45)          # the edge at 77.625 splits squares 44 and 45


def test_ward_cell_weights_whole_and_split_wards():
    wards = _wards_gdf({1: (77.45, 12.90, 77.55, 13.00),               # inside the square centred on (13.00, 77.50)
                        2: (77.45, 12.80, 77.55, 12.95)})              # crosses the edge at latitude 12.875: half in two squares
    t = w.ward_cell_weights(wards, C.UTM_BENGALURU)
    one = t[t["ward_no"] == 1]
    assert len(one) == 1 and one["w"].iloc[0] == pytest.approx(1.0, abs=1e-6)
    assert one["lat"].iloc[0] == pytest.approx(13.0) and one["lon"].iloc[0] == pytest.approx(77.5)
    two = t[t["ward_no"] == 2].sort_values("lat_idx")
    assert len(two) == 2 and two["w"].sum() == pytest.approx(1.0, abs=1e-6)
    assert two["w"].tolist() == pytest.approx([0.5, 0.5], rel=2e-3)
    assert two["lat_idx"].tolist() == [25, 26]
    with pytest.raises(ValueError):
        w.ward_cell_weights(_wards_gdf({1: (10.0, 12.9, 10.1, 13.0)}), C.UTM_BENGALURU)       # outside the IMD grid


def test_ward_daily_values_weights_and_missing():
    weights = pd.DataFrame({"ward_no": [1, 1, 2], "lat_idx": [25, 25, 26], "lon_idx": [44, 45, 44], "w": [0.5, 0.5, 1.0]})
    win = np.zeros((3, 2, 2))                                          # window starts at lat_idx 25, lon_idx 44
    win[:, 0, 0], win[:, 0, 1], win[:, 1, 0] = [10, 0, 30], [20, 0, 40], [7, 7, 7]
    v, order = w.ward_daily_values(win, weights, 25, 44)
    assert order == [1, 2] and v[:, 0].tolist() == [15.0, 0.0, 35.0] and v[:, 1].tolist() == [7.0, 7.0, 7.0]
    win[1, 0, 1] = np.nan                                              # a missing square makes that ward-day missing, not smaller
    v, _ = w.ward_daily_values(win, weights, 25, 44)
    assert np.isnan(v[1, 0]) and not np.isnan(v[1, 1]) and v[0, 0] == 15.0


def test_ward_monthly_sums_heavy_days_and_missing():
    dates = pd.date_range("2020-01-30", "2020-03-01")
    daily = np.zeros((len(dates), 2))
    daily[:, 0] = 1.0
    daily[3, 0] = 30.0                                                 # 2020-02-02
    daily[4, 1] = np.nan                                               # 2020-02-03 missing for ward 2
    m = w.ward_monthly(daily, dates, [10, 20], 25.0).set_index(["ward_no", "month"])
    assert m.loc[(10, "2020-02"), "rain_mm"] == pytest.approx(28 * 1.0 + 30.0) and m.loc[(10, "2020-02"), "heavy_rain_days"] == 1
    assert m.loc[(10, "2020-01"), "days"] == 2 and m.loc[(10, "2020-02"), "days"] == 29
    assert np.isnan(m.loc[(20, "2020-02"), "rain_mm"]) and m.loc[(20, "2020-02"), "missing_days"] == 1     # never a short sum
    assert m.loc[(20, "2020-03"), "rain_mm"] == 0.0


# ---------------- IMD file reading ----------------
def test_imd_file_size_and_reading(tmp_path):
    assert w.expected_imd_size(2020) == 366 * 129 * 135 * 4 and w.expected_imd_size(2019) == 365 * 129 * 135 * 4
    p = tmp_path / "rain" / "2019.grd"
    p.parent.mkdir()
    a = np.zeros((365, 129, 135), dtype="<f4")
    a[2, 26, 44] = 7.5
    a[3, 26, 44] = -999.0
    a.tofile(p)
    win = w.read_imd_window(p, 2019, 25, 27, 43, 46)
    assert win.shape == (365, 3, 4) and win[2, 1, 1] == 7.5 and np.isnan(win[3, 1, 1]) and win[0, 1, 1] == 0.0
    p.write_bytes(p.read_bytes()[:-4])
    with pytest.raises(w.WeatherError, match="incomplete"):
        w.read_imd_window(p, 2019, 25, 27, 43, 46)
    with pytest.raises(w.WeatherError, match="missing"):
        w.read_imd_window(tmp_path / "nothing.grd", 2019, 0, 1, 0, 1)


def test_imd_path_layout_matches_imdlib():
    assert w.imd_path(2021, Path("x")) == Path("x") / "rain" / "2021.grd"


# ---------------- constants and saved outputs ----------------
def test_constants_of_the_design():
    assert C.TRAIN_END == "2020-12" and C.VAL_YEAR == 2021 and C.TEST_YEARS == (2022, 2024)
    assert C.TRANSFER_H3_RES == 7 and C.TOP_K == 0.10 and C.HEAVY_RAIN_MM == 25.0 and C.BOOTSTRAP_N == 1000
    assert C.IMD_YEARS == (2019, 2024)
    assert C.VAL_YEAR > int(C.TRAIN_END[:4]) and C.TEST_YEARS[0] > C.VAL_YEAR      # validation and test never overlap training


def test_saved_outputs_when_present():
    d = C.PROCESSED / "weather"
    f = d / "chicago_weather_monthly.csv"
    if not f.exists():
        pytest.skip("run script 25 first")
    m = pd.read_csv(f)
    assert m["month"].is_unique and m["month"].iloc[0] == C.CHICAGO_PANEL_FIRST_MONTH and m["month"].iloc[-1] == C.CHICAGO_MONTHS["311_new"][1]
    assert m[["rain_mm", "precip_mm", "heavy_rain_days", "freeze_thaw_days"]].notna().all().all()
    b = d / "bengaluru_ward_rain_monthly.csv.gz"
    if b.exists():
        r = pd.read_csv(b)
        assert r.groupby("ward_no").size().nunique() == 1 and r["rain_mm"].notna().all() and (r["missing_days"] == 0).all()


def test_fetch_chicago_caches_years_and_keeps_the_note(tmp_path, monkeypatch):
    monkeypatch.setattr(w, "RAW_CHI", tmp_path / "chi")

    class Fake:
        calls = []

        def get(self, url, params=None, timeout=None):
            self.calls.append(params)
            d = pd.date_range(params["start_date"], params["end_date"])
            n = len(d)
            daily = {"time": [x.strftime("%Y-%m-%d") for x in d], "precipitation_sum": [1.0] * n, "rain_sum": [1.0] * n,
                     "temperature_2m_max": [5.0] * n, "temperature_2m_min": [-2.0] * n}
            return _Resp(200, {"timezone": params["timezone"], "latitude": 41.9, "longitude": -87.6, "daily": daily,
                               "daily_units": {"precipitation_sum": "mm", "rain_sum": "mm", "temperature_2m_max": "°C", "temperature_2m_min": "°C"}})
    s = Fake()
    f, l = pd.Timestamp("2019-06-15"), pd.Timestamp("2020-02-10")
    d, meta = w.fetch_chicago(s, f, l, sleep=lambda x: None)
    assert len(s.calls) == 2 and len(d) == (l - f).days + 1 and d["date"].is_monotonic_increasing
    assert s.calls[0]["start_date"] == "2019-06-15" and s.calls[1]["end_date"] == "2020-02-10" and s.calls[0]["models"] == "era5"
    d2, meta2 = w.fetch_chicago(s, f, l, sleep=lambda x: None)               # second run: nothing fetched, note kept
    assert len(s.calls) == 2 and meta2["returned_point"] == [41.9, -87.6] and set(meta2["years"]) == {"2019", "2020"}
    assert len(d2) == len(d)

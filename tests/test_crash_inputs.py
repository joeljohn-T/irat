import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("crash31b", ROOT / "scripts" / "31b_crash_inputs.py")
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
from irat import config as C  # noqa: E402

CSV_A = (
    "Zone,Station,2018 - Fatal,2018 - Killed,2018 - Non-Fatal,2018 - Injured,2018 - Total Cases,2019 - Fatal ,2019 - Killed,2019 - Non-Fatal,2019 - Injured,2019 - Total Cases \n"
    "East,Alpha,2,2,10,11,12,1,1,9,9,10\n"
    "West,Beta  Road,3,4,20,21,23,2,2,18,19,20\n"
    ",Grand Total,5,6,30,32,35,3,3,27,28,30\n"
)

KML = """<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2"><Document>
<Placemark><ExtendedData><SchemaData>
<SimpleData name="PS_BOUNDName">A1 PS</SimpleData><SimpleData name="Traffic_PS">Alpha  Traffic PS</SimpleData>
</SchemaData></ExtendedData>
<Polygon><outerBoundaryIs><LinearRing><coordinates>77.0,12.0,0 77.1,12.0,0 77.1,12.1,0 77.0,12.1,0 77.0,12.0,0</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>
<Placemark><ExtendedData><SchemaData>
<SimpleData name="PS_BOUNDName">A2 PS</SimpleData><SimpleData name="Traffic_PS">Alpha Traffic PS </SimpleData>
</SchemaData></ExtendedData>
<MultiGeometry>
<Polygon><outerBoundaryIs><LinearRing><coordinates>77.1,12.0,0 77.2,12.0,0 77.2,12.1,0 77.1,12.1,0 77.1,12.0,0</coordinates></LinearRing></outerBoundaryIs></Polygon>
<Polygon><outerBoundaryIs><LinearRing><coordinates>77.2,12.0,0 77.3,12.0,0 77.3,12.1,0 77.2,12.1,0 77.2,12.0,0</coordinates></LinearRing></outerBoundaryIs>
<innerBoundaryIs><LinearRing><coordinates>77.22,12.02,0 77.28,12.02,0 77.28,12.08,0 77.22,12.08,0 77.22,12.02,0</coordinates></LinearRing></innerBoundaryIs></Polygon>
</MultiGeometry></Placemark>
<Placemark><ExtendedData><SchemaData>
<SimpleData name="PS_BOUNDName">B PS</SimpleData><SimpleData name="Traffic_PS">Beta Road Traffic PS</SimpleData>
</SchemaData></ExtendedData>
<Polygon><outerBoundaryIs><LinearRing><coordinates>77.0,12.1,0 77.1,12.1,0 77.1,12.2,0 77.0,12.2,0 77.0,12.1,0</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>
</Document></kml>
"""


@pytest.fixture
def kml_file(tmp_path):
    f = tmp_path / "x.kml"
    f.write_text(KML, encoding="utf-8")
    return f


@pytest.fixture
def csv_file(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text(CSV_A)
    return f


def test_clean_station_collapses_spaces():
    assert s.clean_station("  Alpha   Traffic  PS ") == "Alpha Traffic PS"


def test_read_crashes_long_form_and_grand_total(csv_file):
    long, grand = s.read_crashes(csv_file)
    assert set(long["Station"]) == {"Alpha", "Beta Road"}
    assert set(long["year"]) == {2018, 2019} and "Total Cases" in set(long["measure"]) and "Fatal" in set(long["measure"])
    assert len(long) == 2 * 2 * 5
    assert len(grand) == 10 and grand[(grand["year"] == 2018) & (grand["measure"] == "Total Cases")]["value"].iloc[0] == 35


def test_totals_agree_and_disagree(csv_file):
    long, grand = s.read_crashes(csv_file)
    t = s.totals_agree(long, grand)
    assert ((t["sum_of_stations"] - t["grand_total"]).abs() < 0.5).all()
    long2 = long.copy()
    long2.loc[long2.index[0], "value"] += 5
    t2 = s.totals_agree(long2, grand)
    assert ((t2["sum_of_stations"] - t2["grand_total"]).abs() > 0.5).sum() == 1


def test_totals_without_grand_row_gives_nan(csv_file):
    long, _ = s.read_crashes(csv_file)
    t = s.totals_agree(long, pd.DataFrame(columns=["year", "measure", "value"]))
    assert t["grand_total"].isna().all()


def test_station_totals_year_range(csv_file):
    long, _ = s.read_crashes(csv_file)
    assert s.station_totals(long, (2018, 2018), "Total Cases").to_dict() == {"Alpha": 12.0, "Beta Road": 23.0}
    assert s.station_totals(long, (2018, 2019), "Total Cases").to_dict() == {"Alpha": 22.0, "Beta Road": 43.0}
    assert s.station_totals(long, (2030, 2031), "Total Cases").empty


def test_parse_kml_polygons_holes_and_names(kml_file):
    g = s.parse_kml(kml_file)
    assert len(g) == 3 and list(g["traffic_ps"]) == ["Alpha Traffic PS", "Alpha Traffic PS", "Beta Road Traffic PS"]
    multi = g.iloc[1].geometry
    assert multi.area == pytest.approx(0.01 + (0.01 - 0.0036))


def test_dissolve_joins_same_station(kml_file):
    d = s.dissolve_stations(s.parse_kml(kml_file))
    assert sorted(d["traffic_ps"]) == ["Alpha Traffic PS", "Beta Road Traffic PS"]
    alpha = d[d["traffic_ps"] == "Alpha Traffic PS"].geometry.iloc[0]
    assert alpha.area == pytest.approx(0.01 + 0.01 + 0.0064)


def test_assign_station_points(kml_file):
    d = s.dissolve_stations(s.parse_kml(kml_file))
    names, n_multi = s.assign_station(np.array([12.05, 12.15, 12.05, 13.0]), np.array([77.05, 77.05, 77.25, 77.05]), d)
    assert list(names[:2]) == ["Alpha Traffic PS", "Beta Road Traffic PS"]
    assert names[2] is None or pd.isna(names[2])
    assert pd.isna(names[3]) and n_multi == 0


def test_hole_in_polygon_is_outside(kml_file):
    d = s.dissolve_stations(s.parse_kml(kml_file))
    names, _ = s.assign_station(np.array([12.05]), np.array([77.25]), d)
    assert pd.isna(names[0])


def test_road_km_by_station_and_outside_share(kml_file):
    d = s.dissolve_stations(s.parse_kml(kml_file))
    km, outside = s.road_km_by_station([12.05, 12.05, 12.15, 13.0], [77.05, 77.15, 77.05, 77.05], [1000, 500, 2000, 500], d)
    assert km["Alpha Traffic PS"] == pytest.approx(1.5) and km["Beta Road Traffic PS"] == pytest.approx(2.0)
    assert outside == pytest.approx(500 / 4000)


def test_road_km_with_no_roads():
    import geopandas as gpd
    import shapely
    d = gpd.GeoDataFrame({"traffic_ps": ["A"]}, geometry=[shapely.box(0, 0, 1, 1)], crs=4326)
    km, outside = s.road_km_by_station([], [], [], d)
    assert len(km) == 0 and np.isnan(outside)


def test_inside_share():
    import geopandas as gpd
    import shapely
    d = gpd.GeoDataFrame({"traffic_ps": ["A", "B"]}, geometry=[shapely.box(77.0, 12.0, 77.1, 12.1), shapely.box(77.5, 12.0, 77.6, 12.1)], crs=4326)
    union = gpd.GeoSeries([shapely.box(77.0, 12.0, 77.05, 12.1)], crs=4326).to_crs(C.UTM_BENGALURU).iloc[0]
    got = s.inside_share(d, union, C.UTM_BENGALURU)
    assert got[0] == pytest.approx(0.5, abs=0.01) and got[1] == 0.0


def test_per_km_guards_zero_and_missing():
    got = s.per_km([10, 10, 10, 10], [2.0, 0.0, np.nan, -1.0])
    assert got[0] == 5.0 and np.isnan(got[1:]).all()


def test_percentile_rank_ties_and_nan():
    r = s.percentile_rank([1.0, 2.0, 2.0, 4.0, np.nan])
    assert r[0] == pytest.approx(1 / 4) and r[1] == r[2] == pytest.approx(2.5 / 4) and r[3] == 1.0 and np.isnan(r[4])
    assert np.isnan(s.percentile_rank([np.nan, np.nan])).all()
    assert len(s.percentile_rank([])) == 0
    assert s.percentile_rank([7.0])[0] == 1.0


def test_percentile_rank_never_zero():
    r = s.percentile_rank(np.arange(1, 45, dtype=float))
    assert r.min() > 0 and r.max() == 1.0


def test_station_map_validation(tmp_path):
    f = tmp_path / "m.csv"
    f.write_text("crash_station,traffic_ps,basis\nAlpha,Alpha Traffic PS,name\nBeta Road,Beta Road Traffic PS,name\n")
    m = s.load_station_map(f, ["Alpha", "Beta Road"], ["Alpha Traffic PS", "Beta Road Traffic PS"])
    assert len(m) == 2
    with pytest.raises(ValueError):
        s.load_station_map(f, ["Alpha", "Gamma"], ["Alpha Traffic PS", "Beta Road Traffic PS"])
    with pytest.raises(ValueError):
        s.load_station_map(f, ["Alpha", "Beta Road"], ["Alpha Traffic PS"])
    g = tmp_path / "dup.csv"
    g.write_text("crash_station,traffic_ps,basis\nAlpha,Alpha Traffic PS,name\nBeta Road,Alpha Traffic PS,name\n")
    with pytest.raises(ValueError):
        s.load_station_map(g, ["Alpha", "Beta Road"], ["Alpha Traffic PS"])


def test_real_station_map_file_is_one_to_one_with_44_stations():
    m = pd.read_csv(C.BTP_STATION_MAP, dtype=str)
    assert len(m) == 44 and m["crash_station"].is_unique and m["traffic_ps"].is_unique
    assert set(m["basis"]) <= {"name", "judgement", "elimination"}


def test_real_files_if_present():
    crash = [C.BTP_DIR / f for f in C.BTP_CRASH_FILES]
    kml = C.BTP_DIR / C.BTP_KML
    if not all(p.exists() for p in crash + [kml]):
        pytest.skip("crash files not on this machine")
    parts = [s.read_crashes(p) for p in crash]
    long = pd.concat([p[0] for p in parts])
    assert set(parts[0][0]["Station"]) == set(parts[1][0]["Station"]) and len(set(parts[0][0]["Station"])) == 44
    grand = pd.concat([p[1] for p in parts])
    t = s.totals_agree(long, grand)
    assert ((t["sum_of_stations"] - t["grand_total"]).abs() < 0.5).all()
    g = s.parse_kml(kml)
    d = s.dissolve_stations(g)
    m = s.load_station_map(C.BTP_STATION_MAP, set(parts[0][0]["Station"]), set(d["traffic_ps"]))
    assert len(m) == 44


def test_sha256(tmp_path):
    f = tmp_path / "x"
    f.write_bytes(b"abc")
    assert s.sha256(f).startswith("ba7816bf")


def test_constants():
    assert C.CRASH_YEARS == (2018, 2021) and 0 < C.STATION_INSIDE_MIN <= 1 and 0 < C.CRASH_MATCH_MIN <= 1
    assert len(C.BTP_CRASH_FILES) == 2

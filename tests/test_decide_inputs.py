"""Phase 6: script 31 (Decide inputs). Small hand-made tables stand in for the Fix My Street file, the OSM pieces
and the tracks; nothing is downloaded and no real file is needed."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("decide31", ROOT / "scripts" / "31_decide_inputs.py")
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
from irat import config as C  # noqa: E402

FILL = {40: "Repairs with Bituminous concrete depth upto 40mm",
        75: "Repairs with wet mix macadam & Bituminous concrete for depth upto 75mm",
        100: "Repairs with wet mix macadam & Bituminous concrete for depth upto 100mm",
        150: "Repairs with wet mix macadam & Bituminous concrete for depth upto 150mm"}


def _row(**kw):
    r = dict(Latitude=12.97, Longitude=77.59, Length__in=2.0, Width__in=1.0, Area__in_s=2.0, Total_Esti=1000.0, Open_Date="12/05/2022",
             Status_Upd=np.nan, commentdat="15/06/2022", Zone="East", Ward_Name="Test (1)", Is_Road_In="No", Status="Assigned",
             Type_of_Ro="Others", Type_of_Wo="Pothole", Filling_Ty=FILL[40], Is_Work_Or="Yes")
    r.update(kw)
    return r


def _table(rows):
    return pd.DataFrame(rows, columns=s.FMS_COLUMNS)


# ---------------- repair class ----------------
def test_depth_class_from_text():
    for mm, text in FILL.items():
        assert s.depth_class_mm(text) == mm
    assert s.depth_class_mm("repairs DEPTH UP TO 75 mm") == 75
    assert s.depth_class_mm("Road cutting repair") is None
    assert s.depth_class_mm(np.nan) is None and s.depth_class_mm(None) is None


def test_values_in_config_cover_the_four_classes():
    assert set(C.TIER4_SEVERITY_VALUE) == set(FILL) and max(C.TIER4_SEVERITY_VALUE.values()) == 1.0
    assert sorted(C.TIER4_SEVERITY_VALUE.values()) == list(C.TIER4_SEVERITY_VALUE.values())      # deeper repair, higher severity
    assert set(C.FMS_ROAD_CLASS.values()) == set(C.TIER4_ROAD_VALUE)
    assert C.TIER4_ROAD_VALUE["arterial"] > C.TIER4_ROAD_VALUE["sub_arterial"] > C.TIER4_ROAD_VALUE["other"]


# ---------------- cleaning steps ----------------
def test_clean_steps_and_counts():
    rows = [_row(),                                              # kept
            _row(Latitude=12.98),                                # kept
            _row(Type_of_Wo="Road Cutting"),                     # not a pothole
            _row(Type_of_Wo=np.nan),                             # not a pothole
            _row(Status="Rejected", Latitude=12.971),            # rejected
            _row(Status="Transferred", Latitude=12.972),         # transferred
            _row(Latitude=12.98),                                # exact duplicate of the second row
            _row(Total_Esti=0.0, Latitude=12.973),               # no cost
            _row(Area__in_s=np.nan, Latitude=12.974),            # no area
            _row(Longitude=np.nan, Latitude=12.975),             # no coordinates
            _row(Filling_Ty=np.nan, Latitude=12.976),            # no repair class
            _row(Filling_Ty="Repairs depth upto 200mm", Latitude=12.977),    # a class we do not know
            _row(Filling_Ty=FILL[150], Latitude=12.978)]         # kept
    p, steps = s.clean_fms(_table(rows))
    st = dict(steps)
    assert st["rows in file"] == 13 and st["Type_of_Wo = Pothole"] == 11
    assert st["not Rejected or Transferred"] == 9 and st["not an exact duplicate row"] == 8
    assert st["cost and area above zero"] == 6 and st["coordinates present"] == 5
    assert len(p) == 3 and sorted(p["repair_mm"]) == [40, 40, 150]
    assert p["fms_row"].is_unique and list(p["fms_row"]) == [0, 1, 12]
    counts = [n for _, n in steps]
    assert counts == sorted(counts, reverse=True)                      # every step only removes rows


def test_duplicate_means_every_column_equal():
    a = _row(Zone="East")
    b = _row(Zone="West")                                   # differs in one column: not a duplicate
    p, _ = s.clean_fms(_table([a, b, dict(a)]))
    assert len(p) == 2


def test_empty_table_does_not_crash():
    p, steps = s.clean_fms(_table([]))
    assert len(p) == 0 and steps[0] == ("rows in file", 0)


# ---------------- no personal data ----------------
def test_personal_columns_are_found():
    assert s.personal_columns(["Latitude", "Reporter_Phone", "mobile no", "Email", "Contact"]) == ["Reporter_Phone", "mobile no", "Email", "Contact"]
    assert s.personal_columns(s.FMS_COLUMNS) == []


def test_input_is_the_cleaned_file_not_the_kml():
    assert C.FIX_MY_STREET.suffix == ".csv" and "clean" in C.FIX_MY_STREET.name and "kml" not in C.FIX_MY_STREET.name.lower()


# ---------------- nearest road piece ----------------
def _pieces():
    # three pieces 100 m apart along a line (about 0.0009 degrees of latitude per 100 m)
    return pd.DataFrame({"lat": [12.9700, 12.9709, 12.9718], "lon": [77.5900] * 3, "ward_no": [1, 1, 2],
                         "road_class": ["arterial", "other", "sub_arterial"]})


def test_nearest_piece_class_and_distance():
    dist, cls, ward = s.nearest_piece([12.9700, 12.97185], [77.5900, 77.5900], _pieces())
    assert dist[0] == pytest.approx(0.0, abs=0.01) and cls[0] == "arterial" and ward[0] == 1
    assert cls[1] == "sub_arterial" and ward[1] == 2
    assert 5 < dist[1] < 6                                  # 0.00005 degrees of latitude is about 5.5 m past the third piece


def test_nearest_piece_distance_is_in_metres():
    dist, _, _ = s.nearest_piece([12.9700], [77.5900 + 0.0005], _pieces())         # 0.0005 degrees of longitude at 13 N is about 54 m
    assert 50 < dist[0] < 58


def test_nearest_piece_needs_pieces():
    with pytest.raises(ValueError):
        s.nearest_piece([12.97], [77.59], _pieces().iloc[0:0])


# ---------------- agreement share ----------------
def test_share_equal_counts_only_known_pairs():
    share, n = s.share_equal(["a", "b", None, "c"], ["a", "x", "z", np.nan])
    assert n == 2 and share == pytest.approx(0.5)


def test_share_equal_with_nothing_to_compare():
    share, n = s.share_equal([None, np.nan], ["a", "b"])
    assert n == 0 and np.isnan(share)                       # no division by zero
    share, n = s.share_equal([], [])
    assert n == 0 and np.isnan(share)


# ---------------- cost outliers ----------------
def test_cost_outlier_flag():
    cost = np.arange(1, 101, dtype=float)                   # 1 to 100
    flag, cut = s.cost_outlier_flag(cost, 99)
    assert cut == pytest.approx(np.percentile(cost, 99)) and flag.sum() == 1 and flag[-1]
    flag, cut = s.cost_outlier_flag(np.full(10, 5.0), 99)    # all equal: nothing is strictly above the cut
    assert flag.sum() == 0 and cut == 5.0
    flag, cut = s.cost_outlier_flag([], 99)
    assert len(flag) == 0 and np.isnan(cut)


# ---------------- confidence draws ----------------
def test_draw_conf_reproducible_and_in_pool():
    pool = np.array([0.35, 0.50, 0.65, 0.80])
    a = s.draw_conf(pool, 500, (1, 2, 3))
    b = s.draw_conf(pool, 500, (1, 2, 3))
    assert a.equals(b) and list(a.columns) == ["conf_s01", "conf_s02", "conf_s03"]
    assert set(np.unique(a.to_numpy())) <= set(pool)
    assert not a["conf_s01"].equals(a["conf_s02"])         # different seeds, different draws
    assert len(s.draw_conf(pool, 0, (1,))) == 0


def test_draw_conf_needs_a_pool():
    with pytest.raises(ValueError):
        s.draw_conf([], 10, (1,))


def test_draw_conf_is_independent_of_severity():
    n = 6000
    S = pd.Series(np.random.default_rng(0).choice([0.25, 0.5, 0.75, 1.0], n))
    d = s.draw_conf(np.linspace(0.3, 0.9, 60), n, C.CONF_SEEDS)
    assert max(abs(np.corrcoef(d[c], S)[0, 1]) for c in d) < s.MAX_CONF_S_CORR


def test_conf_seeds_are_twenty_and_distinct():
    assert len(C.CONF_SEEDS) == 20 and len(set(C.CONF_SEEDS)) == 20


def test_conf_pool_by_kind():
    t = pd.DataFrame({"kind": ["sure", "sure", "false", "unsure"], "max_conf": [0.6, 0.7, 0.4, np.nan]})
    assert list(s.conf_pool(t, "sure")) == [0.6, 0.7]
    assert sorted(s.conf_pool(t, "all")) == [0.4, 0.6, 0.7]        # a missing score is left out


# ---------------- ward join ----------------
def test_ward_by_coordinates_not_by_name():
    import geopandas as gpd
    import shapely
    from irat.geo import assign_wards
    w = gpd.GeoDataFrame({"ward_no": [1, 2]}, geometry=[shapely.box(77.50, 12.90, 77.60, 13.00), shapely.box(77.60, 12.90, 77.70, 13.00)], crs=4326)
    got = assign_wards(np.array([12.95, 12.95, 12.95]), np.array([77.55, 77.65, 77.90]), w)
    assert list(got) == [1, 2, -1]


# ---------------- hashing ----------------
def test_sha256_of_a_file(tmp_path):
    f = tmp_path / "x.txt"
    f.write_bytes(b"abc")
    assert s.sha256(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

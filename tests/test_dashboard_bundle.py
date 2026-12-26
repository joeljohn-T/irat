import ast
import hashlib
import importlib.util
import io
import json
import tokenize
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import pytest

from irat import bundle as B
from irat import config as C
from irat import sim_eval as E
from irat import sim_run as R

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bundle46", ROOT / "scripts" / "46_dashboard_bundle.py")
s46 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s46)

NEEDED = [C.ROOT / s["src"] for s in B.table_specs()] + [C.ROOT / j[1] for j in B.json_sources()]
NEEDED += [C.RESULTS / "phase4_22_test" / "runs" / "central.csv", C.RESULTS / "phase4_22_test" / "runs" / "central.json", C.RESULTS / "phase4_22_test" / "lock_22.json",
           C.WARD_MAP, C.PROCESSED / "osm" / "osm_roads.gpkg", C.PROCESSED / "osm" / "road_pieces.csv.gz", C.DEMO_ROADS_META, C.PROCESSED / "sim" / "piece_trips.csv.gz",
           C.PROCESSED / "sim" / "cover_cells_res9.csv.gz", C.PROCESSED / "sim" / "jitter_res9_sd5.csv.gz", Path(C.FIX_MY_STREET)]
HAVE_DATA = all(Path(p).exists() for p in NEEDED)
need_data = pytest.mark.skipif(not HAVE_DATA, reason="saved results and data files are not all here")


def toy_spec(**kw):
    base = dict(out="toy.csv", src="x", label="Measured", keys=("id",), cats=("kind",), over={}, note="", geo=None)
    base.update(kw)
    return base


def test_sha256_file_matches_hashlib(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"abc" * 1000)
    assert B.sha256_file(p, block=7) == hashlib.sha256(b"abc" * 1000).hexdigest()


@pytest.mark.parametrize("path", ["data/raw/Fix My Street.kml", "x/ward 24 work orders.csv", "data/raw/ward 98.csv", "data/raw/work_orders_by_ward.csv",
                                  "data/raw/citizen-grievances.csv.gz", "C:\\data\\raw\\boundary.KML"])
def test_forbidden_paths_are_caught(path):
    assert B.forbidden_path(path)


@pytest.mark.parametrize("path", ["data/raw/fix_my_street_clean_v2.csv", "data/raw/work_orders_by_category.csv", "results/phase7_39_test/tests_39.csv"])
def test_allowed_paths_are_not_caught(path):
    assert not B.forbidden_path(path)


def test_reader_refuses_forbidden_files_and_records_the_rest(tmp_path):
    ok = tmp_path / "ok.csv"
    ok.write_text("a,b\n1,2\n")
    bad = tmp_path / "boundary.kml"
    bad.write_text("<kml/>")
    rd = B.Reader()
    assert len(rd.csv(ok)) == 1
    with pytest.raises(PermissionError):
        rd.csv(bad)
    with pytest.raises(PermissionError):
        rd.copy(bad, tmp_path / "x.kml")
    assert rd.opened == [str(ok)]
    assert not (tmp_path / "x.kml").exists()


def test_reader_copy_is_byte_identical(tmp_path):
    src = tmp_path / "s.csv"
    src.write_bytes(b"a,b\n1,2\n")
    rd = B.Reader()
    rd.copy(src, tmp_path / "sub" / "d.csv")
    assert B.sha256_file(src) == B.sha256_file(tmp_path / "sub" / "d.csv")


def test_personal_column_names_are_caught_and_ward_name_is_allowed():
    cols = ["ward_no", "ward_name", "contractor_name", "Phone", "reporter_mobile", "email", "address", "cost_rs", "cell"]
    assert B.forbidden_columns(cols) == ["contractor_name", "Phone", "reporter_mobile", "email", "address"]


def test_phone_like_values():
    vals = ["9876543210", "+91 98765 43210", "080-2345-6789", "(080) 23456789", "2027-04-01", "2027-04-01 12:30:00", "89a8248ce0fffff", "13310", "12.5", "Kempegowda Ward", None]
    assert B.phone_like(vals) == ["9876543210", "+91 98765 43210", "080-2345-6789", "(080) 23456789"]


def test_a_clean_table_has_no_problems():
    df = pd.DataFrame(dict(id=["a", "b"], kind=["x", "y"], value=[1.0, 2.5], flag=[True, False]))
    assert B.spec_problems(toy_spec(), df) == []


def test_an_undeclared_text_column_is_a_problem():
    df = pd.DataFrame(dict(id=["a"], kind=["x"], value=[1.0], note=["free text"]))
    assert any("note" in p and "not declared" in p for p in B.spec_problems(toy_spec(), df))


def test_phone_like_values_in_a_declared_column_are_a_problem():
    df = pd.DataFrame(dict(id=["9876543210"], kind=["x"], value=[1.0]))
    assert any("phone-like" in p for p in B.spec_problems(toy_spec(), df))


def test_personal_looking_column_name_is_a_problem():
    df = pd.DataFrame(dict(id=["a"], kind=["x"], reporter_phone=[1.0]))
    assert any("look personal" in p for p in B.spec_problems(toy_spec(), df))


def test_declared_column_missing_from_the_file_is_a_problem():
    df = pd.DataFrame(dict(id=["a"], value=[1.0]))
    assert any("not in the file" in p for p in B.spec_problems(toy_spec(), df))


def test_label_outside_the_set_is_a_problem():
    df = pd.DataFrame(dict(id=["a"], kind=["x"], value=[1.0]))
    assert any("not one of" in p for p in B.spec_problems(toy_spec(label="Guess"), df))
    assert any("not one of" in p for p in B.spec_problems(toy_spec(over={"value": "Probably"}), df))


def test_column_rows_use_overrides_and_leave_keys_unlabelled():
    rows = pd.DataFrame(B.column_rows(toy_spec(over={"value": "Simulated"}), ["id", "kind", "value", "other"]))
    assert rows.loc[rows["column"] == "id", "role"].item() == "key" and rows.loc[rows["column"] == "id", "label"].item() == ""
    assert rows.loc[rows["column"] == "kind", "label"].item() == "Measured"
    assert rows.loc[rows["column"] == "value", "label"].item() == "Simulated"
    assert rows.loc[rows["column"] == "other", "label"].item() == "Measured"


def test_labels_problems():
    good = pd.DataFrame(dict(file=["a", "a"], column=["id", "v"], role=["key", "metric"], label=["", "Demo"], note=["", ""]))
    assert B.labels_problems(good) == []
    no_label = good.assign(label=["", ""])
    assert B.labels_problems(no_label)
    keyed = good.assign(label=["Measured", "Demo"])
    assert B.labels_problems(keyed)


def test_weakest_label_order():
    assert B.weakest(["Measured", "Simulated"]) == "Simulated"
    assert B.weakest(["Measured", "Assumed", "Demo"]) == "Assumed"
    assert B.weakest(["Measured", "Demo"]) == "Demo"
    assert B.weakest([]) == ""


def test_boxes():
    blr = B.box_from((77.46, 12.83, 77.78, 13.14), 0.02)
    assert blr == pytest.approx((77.44, 12.81, 77.80, 13.16))
    inside = B.inside_box(blr, [77.6, 77.44, 77.81], [13.0, 12.81, 13.0])
    assert inside.tolist() == [True, True, False]


def test_a_campus_or_foreign_point_is_outside_the_bengaluru_box():
    blr = B.box_from((77.46, 12.83, 77.78, 13.14), C.DASH_BOX_MARGIN_DEG)
    assert not B.inside_box(blr, 80.0436, 12.8230)
    assert not B.inside_box(blr, -51.11, -27.70)


def test_overlap_of_boxes():
    a = (0, 0, 1, 1)
    assert B.boxes_overlap(a, (0.5, 0.5, 2, 2))
    assert not B.boxes_overlap(a, (1.5, 0, 2, 1))


def test_geometry_points_for_every_type():
    assert B.geometry_points(dict(type="Point", coordinates=[1, 2])) == [[1, 2]]
    assert len(B.geometry_points(dict(type="LineString", coordinates=[[0, 0], [1, 1]]))) == 2
    assert len(B.geometry_points(dict(type="Polygon", coordinates=[[[0, 0], [1, 0], [1, 1], [0, 0]]]))) == 4
    assert len(B.geometry_points(dict(type="MultiLineString", coordinates=[[[0, 0], [1, 1]], [[2, 2], [3, 3]]]))) == 4
    assert len(B.geometry_points(dict(type="MultiPolygon", coordinates=[[[[0, 0], [1, 0], [1, 1], [0, 0]]], [[[5, 5], [6, 5], [6, 6], [5, 5]]]]))) == 8
    with pytest.raises(ValueError):
        B.geometry_points(dict(type="GeometryCollection", coordinates=[]))


def test_round_nested_and_feature_rounding():
    from shapely.geometry import LineString
    f = B.feature(LineString([(77.123456789, 12.987654321), (77.2, 13.0)]), dict(a=1), nd=5)
    assert f["geometry"]["coordinates"][0] == [77.12346, 12.98765]
    assert B.round_nested([[1.123456, 2], (3.987654,)], 2) == [[1.12, 2], [3.99]]


def toy_wards():
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Polygon
    geoms = [Polygon([(77.5, 12.9), (77.6, 12.9), (77.6, 13.0), (77.55, 13.05), (77.5, 13.0)]), Polygon([(77.6, 12.9), (77.7, 12.9), (77.7, 13.0), (77.6, 13.0)])]
    return gpd.GeoDataFrame(dict(WARD_NO=[1.0, 2.0], WARD_NAME=["A Ward", "B Ward"]), geometry=geoms, crs="EPSG:4326")


def test_ward_features_keep_numbers_and_names_and_stay_polygons():
    fs = B.ward_features(toy_wards())
    assert [f["properties"] for f in fs] == [dict(ward_no=1, ward_name="A Ward"), dict(ward_no=2, ward_name="B Ward")]
    assert all(f["geometry"]["type"] == "Polygon" for f in fs)


def test_road_features_group_by_class_and_drop_empty_lines():
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import LineString
    roads = gpd.GeoDataFrame(dict(road_class=["arterial", "arterial", "other", "sub_arterial"], osm_length_m=[1000.0, 500.0, 300.0, 200.0]),
                             geometry=[LineString([(77.5, 12.9), (77.51, 12.9)]), LineString([(77.5, 12.91), (77.5, 12.91)]), LineString([(77.5, 12.92), (77.51, 12.92)]),
                                       LineString([(77.5, 12.93), (77.51, 12.94)])], crs="EPSG:4326")
    fs = B.road_features(roads, ("arterial", "sub_arterial"))
    assert [f["properties"]["road_class"] for f in fs] == ["arterial", "sub_arterial"]
    assert fs[0]["properties"]["edges"] == 2 and fs[0]["properties"]["km_osm"] == 1.5
    assert len(fs[0]["geometry"]["coordinates"]) == 1


def toy_runs(**over):
    a = dict(seed=101, method="map", param="0.5", fa_cell_days=13310, flagged_cell_days=664315, repair_never=0.152542, repair_median=0.0)
    b = dict(seed=101, method="flag_all", param="0.0", fa_cell_days=249673, flagged_cell_days=1520590, repair_never=1.0, repair_median=np.nan)
    a.update(over)
    return pd.DataFrame([a, b])


def test_compare_saved_accepts_equal_rows_including_nan():
    assert B.compare_saved(toy_runs(), toy_runs(), 101) == []


def test_compare_saved_catches_a_changed_number():
    bad = B.compare_saved(toy_runs(fa_cell_days=13311), toy_runs(), 101)
    assert len(bad) == 1 and "fa_cell_days" in bad[0]
    bad = B.compare_saved(toy_runs(repair_never=0.1526), toy_runs(), 101)
    assert len(bad) == 1


def test_compare_saved_catches_nan_against_a_number_and_missing_rows():
    assert B.compare_saved(toy_runs(repair_median=np.nan), toy_runs(), 101)
    assert B.compare_saved(toy_runs(), toy_runs().assign(seed=102), 101)
    assert B.compare_saved(toy_runs().iloc[:1], toy_runs(), 101)


def toy_arrays(days=6):
    cells = [h3.latlng_to_cell(12.97 + 0.01 * i, 77.59, 9) for i in range(4)]
    route = np.array([True, True, True, False])
    post = np.tile(np.array([0.1, 0.6, 0.9, 0.2], np.float32), (days, 1))
    post[:3, 1] = 0.2
    count = np.zeros((days, 4), int)
    count[:, 2] = 1
    flags = (post >= 0.5) & route[None, :]
    return dict(cells=cells, route=route, post=post, count=count, flags=flags, days=days)


def toy_pieces(cells):
    rows = []
    for i, c in enumerate(cells[:3]):
        for k in range(i + 1):
            rows.append(dict(piece_id=len(rows), ward_no=10 + (k % 2), road_class="arterial" if k == 0 else "other", length_m=100.0 * (k + 1), cell_res9=c))
    return pd.DataFrame(rows)


def test_route_cell_table_numbers():
    arr = toy_arrays()
    cov = pd.DataFrame(dict(cell=arr["cells"][:3], N_wd=[5, 6, 7], N_sat=[1, 2, 3], N_sun=[0, 1, 2], Lbar_m=[300.0, 400.0, 500.0]))
    t = B.route_cell_table(arr, toy_pieces(arr["cells"]), cov)
    assert t["cell"].tolist() == arr["cells"][:3]
    assert t["road_km"].tolist() == pytest.approx([0.1, 0.3, 0.6])
    assert t["ward_no"].tolist() == [10, 10, 10]
    assert t["road_class"].tolist() == ["arterial", "other", "other"]
    assert t["potholes_end"].tolist() == [0, 0, 1]
    assert t["flagged_days"].tolist() == [0, 3, 6]
    assert t["false_alarm_days"].tolist() == [0, 3, 0]
    assert t["first_flag_day"].tolist() == [-1, 3, 0]
    assert t["posterior_end"].tolist() == pytest.approx([0.1, 0.6, 0.9], rel=1e-6)
    ll = np.array([h3.cell_to_latlng(c) for c in arr["cells"][:3]])
    assert t["lat"].tolist() == pytest.approx(ll[:, 0].tolist())


def test_route_cell_table_cell_without_road_gets_ward_minus_one_and_no_division():
    arr = toy_arrays()
    pieces = toy_pieces(arr["cells"])
    pieces = pieces[pieces["cell_res9"] != arr["cells"][0]]
    cov = pd.DataFrame(dict(cell=arr["cells"][:3], N_wd=[5, 6, 7], N_sat=[1, 2, 3], N_sun=[0, 1, 2], Lbar_m=[300.0, 400.0, 500.0]))
    t = B.route_cell_table(arr, pieces, cov)
    first = t.iloc[0]
    assert first["ward_no"] == -1 and first["road_km"] == 0 and first["road_class"] == "none"


def test_wide_table_layout_and_rounding():
    arr = toy_arrays(days=4)
    w = B.wide_table(arr, arr["post"], "2027-04-01", 2)
    assert list(w.columns[:2]) == ["day", "date"] and w.shape == (4, 5)
    assert w["date"].tolist() == ["2027-04-01", "2027-04-02", "2027-04-03", "2027-04-04"]
    assert arr["cells"][3] not in w.columns
    assert w[arr["cells"][1]].tolist() == pytest.approx([0.2, 0.2, 0.2, 0.6])
    c = B.wide_table(arr, arr["count"], "2027-04-01")
    assert c[arr["cells"][2]].tolist() == [1, 1, 1, 1]


def test_flags_summary():
    arr = toy_arrays()
    assert B.flags_summary(arr) == dict(fa_cell_days=3, flagged_cell_days=9)


def test_expected_numbers_check():
    s33 = {"central": {"ranked list": {"repaired": 1536}, "greedy per rupee": {"repaired": 2000}, "OR-Tools CP-SAT": {"repaired": 2000}}}
    rows = [("P2", "T1 rho C0", -0.1626), ("P2", "T1 rho F0", 0.0052), ("P2", "T1 F0 minus C0", 0.1678), ("P2", "T2 rho C0 vs F0", 0.0420),
            ("P1", "T1 rho C0", -0.2430), ("P1", "T1 rho F0", 0.0791), ("P1", "T1 F0 minus C0", 0.3221), ("P1", "T2 rho C0 vs F0", -0.5008)]
    t39 = pd.DataFrame(rows, columns=["placement", "test", "est"])
    assert B.expected_problems(s33, t39) == []
    s33["central"]["ranked list"]["repaired"] = 1500
    assert any("Phase 6" in p for p in B.expected_problems(s33, t39))
    t39.loc[0, "est"] = -0.30
    assert any("Phase 7" in p for p in B.expected_problems(s33, t39))
    assert any("missing" in p for p in B.expected_problems(s33, t39.iloc[1:]))


def test_licence_rows_are_clean_and_none_is_open():
    lic = B.licence_rows()
    sp = [s for s in B.city_specs() if s["out"] == "licences.csv"][0]
    assert B.spec_problems(sp, lic) == []
    assert set(lic["status"]) <= {"Checked", "Reported", "Open"}
    assert not (lic["status"] == "Open").any()
    assert all(lic["dataset"].str.startswith(n).any() for n in ("RDD2022", "PothRGBD", "CARD", "RoadSens-4M", "Chicago", "BMTC"))
    used = lic["dataset"].tolist() + [s["src"] for s in B.table_specs()] + [j[1] for j in B.json_sources()]
    assert not [u for u in used if "chennai" in u.lower()]
    assert not lic["licence"].str.contains("Not recorded").any()
    assert lic["dataset"].is_unique


def test_table_specs_are_well_formed():
    specs = B.table_specs()
    assert len({s["out"] for s in specs}) == len(specs)
    for s in specs:
        assert s["label"] in B.LABELS and set(s["over"].values()) <= set(B.LABELS), s["out"]
        assert not set(s["keys"]) & set(s["cats"]), s["out"]
        assert not B.forbidden_path(s["src"]), s["src"]
        assert s["geo"] in (None, "pvs", "bengaluru")
    assert {s["out"] for s in specs if s["geo"] == "pvs"} == {"demo_tracks_45.csv", "demo_cells_45.csv"}
    assert len({j[0] for j in B.json_sources()}) == len(B.json_sources())
    assert all(j[2] in B.LABELS for j in B.json_sources())


def test_dash_constants():
    assert C.DASH_SEED == 101 and C.DASH_SEED in C.SIM_SEEDS_TEST and C.DASH_SEED not in C.SIM_SEEDS_TUNE
    assert C.DASH_PLACEMENT in C.FAIR_PLACEMENTS
    assert C.DASH_DIR.name == "dashboard" and C.DASH_RESULTS.name == "phase8_46_bundle"


@need_data
def test_every_real_table_passes_its_own_spec():
    for sp in B.table_specs():
        df = pd.read_csv(C.ROOT / sp["src"])
        assert B.spec_problems(sp, df) == [], sp["out"]
        assert len(df) > 0, sp["out"]


@need_data
def test_real_sources_have_no_forbidden_name_and_none_is_a_kml():
    assert not [p for p in NEEDED if B.forbidden_path(p)]


@need_data
def test_seed_101_rerun_equals_script_22s_saved_rows():
    cfg = R.default_cfg(mode=C.DASH_PLACEMENT)
    saved_cfg = json.loads((C.RESULTS / "phase4_22_test" / "runs" / "central.json").read_text())
    assert json.loads(json.dumps(cfg, sort_keys=True)) == saved_cfg["cfg"]
    inp = R.Inputs()
    new = E.label_methods(pd.DataFrame(R.run_seed(C.DASH_SEED, cfg, inp, {"map": saved_cfg["grid"]["map"]})))
    saved = pd.read_csv(C.RESULTS / "phase4_22_test" / "runs" / "central.csv", dtype={"param": str})
    assert B.compare_saved(new, saved, C.DASH_SEED) == []
    arr = B.seed_arrays(C.DASH_SEED, cfg, inp)
    row = new[new["method"] == "map"].iloc[0]
    fs = B.flags_summary(arr)
    assert fs["fa_cell_days"] == row["fa_cell_days"] and fs["flagged_cell_days"] == row["flagged_cell_days"]
    assert arr["post"].shape == (C.SIM_DAYS, len(arr["cells"]))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    if not HAVE_DATA:
        pytest.skip("saved results and data files are not all here")
    base = tmp_path_factory.mktemp("bundle")
    old = (C.DASH_DIR, C.DASH_RESULTS)
    C.DASH_DIR, C.DASH_RESULTS = base / "dashboard", base / "phase8_46_bundle"
    s46.problems.clear()
    try:
        s46.main()
        yield C.DASH_DIR, C.DASH_RESULTS, list(s46.problems)
    finally:
        C.DASH_DIR, C.DASH_RESULTS = old


@need_data
def test_script_runs_clean_and_writes_the_bundle(built):
    out, res, problems = built
    assert problems == []
    for name in ("manifest.json", "labels.csv", "geo/wards.geojson", "geo/roads_main.geojson", "city/map_cells_101_P2.csv", "city/posterior_101_P2.csv.gz",
                 "city/potholes_101_P2.csv.gz", "city/seed101_metrics.csv", "tables/licences.csv", "tables/phase6_summary_33.json"):
        assert (out / name).exists(), name
    assert (res / "summary_46.json").exists() and (res / "labels_46.csv").exists() and (res / "manifest_46.json").exists()


@need_data
def test_every_written_table_column_has_a_label(built):
    out, _, _ = built
    labels = pd.read_csv(out / "labels.csv", keep_default_na=False)
    for f in list((out / "tables").glob("*.csv*")) + [out / "city" / "map_cells_101_P2.csv", out / "city" / "seed101_metrics.csv"]:
        cols = set(pd.read_csv(f, nrows=2).columns)
        have = set(labels.loc[labels["file"] == f.name, "column"])
        assert cols <= have, (f.name, sorted(cols - have))
    metric = labels[labels["role"] == "metric"]
    assert set(metric["label"]) <= set(B.LABELS)
    assert (labels[labels["role"] == "key"]["label"] == "").all()
    for f in ("posterior_101_P2.csv.gz", "potholes_101_P2.csv.gz"):
        assert labels[(labels["file"] == f) & (labels["column"] == "*")]["label"].item() == "Simulated"


@need_data
def test_manifest_hashes_match_the_files(built):
    out, _, _ = built
    m = json.loads((out / "manifest.json").read_text())
    for o in m["outputs"]:
        p = Path(o["path"])
        p = p if p.is_absolute() else ROOT / p
        assert B.sha256_file(p) == o["sha256"] and p.stat().st_size == o["bytes"], o["path"]
    for s in m["sources"]:
        p = Path(s["path"])
        p = p if p.is_absolute() else ROOT / p
        assert B.sha256_file(p) == s["sha256"], s["path"]
    assert len(m["sources"]) >= 50 and len(m["outputs"]) >= 45
    assert m["seed"] == 101 and m["placement"] == "P2" and set(m["label_set"]) == set(B.LABELS)
    assert not [s for s in m["sources"] if B.forbidden_path(s["path"])]


@need_data
def test_copied_tables_equal_their_sources(built):
    out, _, _ = built
    for sp in B.table_specs():
        assert B.sha256_file(out / "tables" / sp["out"]) == B.sha256_file(C.ROOT / sp["src"]), sp["out"]


@need_data
def test_posterior_file_matches_the_run(built):
    out, _, _ = built
    post = pd.read_csv(out / "city" / "posterior_101_P2.csv.gz")
    cells = pd.read_csv(out / "city" / "map_cells_101_P2.csv")
    assert post.shape == (C.SIM_DAYS, 2 + len(cells)) and post["day"].tolist() == list(range(C.SIM_DAYS))
    assert post["date"].iloc[0] == C.SIM_START_DATE
    assert list(post.columns[2:]) == cells["cell"].tolist()
    vals = post.iloc[:, 2:].to_numpy()
    assert vals.min() >= 0 and vals.max() <= 1
    assert np.allclose(vals[-1], cells["posterior_end"].to_numpy(), atol=1e-4)
    flagged = (vals >= C.MATCH_FA_THRESHOLD).sum(axis=0)
    assert np.abs(flagged - cells["flagged_days"].to_numpy()).max() <= 1
    counts = pd.read_csv(out / "city" / "potholes_101_P2.csv.gz")
    assert counts.iloc[:, 2:].to_numpy().min() >= 0
    assert (counts.iloc[-1, 2:].to_numpy() == cells["potholes_end"].to_numpy()).all()


@need_data
def test_geometry_files_cover_all_wards_and_stay_in_the_box(built):
    out, _, _ = built
    wards = json.loads((out / "geo" / "wards.geojson").read_text())
    roads = json.loads((out / "geo" / "roads_main.geojson").read_text())
    assert len(wards["features"]) == 198
    assert sorted(f["properties"]["road_class"] for f in roads["features"]) == ["arterial", "sub_arterial"]
    box = B.box_from(__import__("geopandas").read_file(C.WARD_MAP).total_bounds, C.DASH_BOX_MARGIN_DEG)
    for fc in (wards, roads):
        pts = B.collection_points(fc)
        assert B.inside_box(box, pts[:, 0], pts[:, 1]).all()


@need_data
def test_no_personal_column_or_value_anywhere_in_the_bundle(built):
    out, _, _ = built
    for f in list((out / "tables").glob("*.csv*")) + list((out / "city").glob("map_cells*.csv")) + [out / "labels.csv"]:
        df = pd.read_csv(f)
        assert B.forbidden_columns(df.columns) == [], f.name
        for c in df.columns:
            if not (pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c])):
                assert B.phone_like(df[c]) == [], (f.name, c)
    assert not [f for f in out.rglob("*") if B.forbidden_path(f)]


@need_data
def test_demo_points_stay_off_bengaluru(built):
    out, _, _ = built
    m = json.loads((out / "manifest.json").read_text())
    blr, pvs = m["boxes"]["bengaluru"], m["boxes"]["pvs"]
    assert not B.boxes_overlap(blr, pvs)
    for name in ("demo_tracks_45.csv", "demo_cells_45.csv"):
        df = pd.read_csv(out / "tables" / name)
        assert B.inside_box(pvs, df["lon"], df["lat"]).all()
        assert not B.inside_box(blr, df["lon"], df["lat"]).any()


def test_script_stops_when_the_rerun_differs(monkeypatch):
    if not HAVE_DATA:
        pytest.skip("saved results and data files are not all here")
    monkeypatch.setattr(B, "compare_saved", lambda *a, **k: ["map fa_cell_days: new 1 saved 2"])
    with pytest.raises(SystemExit):
        s46.main()


def test_script_stops_when_a_source_file_is_missing(monkeypatch):
    extra = B.spec("gone.csv", "results/not_here/gone.csv", "Measured", keys=("a",))
    orig = B.table_specs
    monkeypatch.setattr(B, "table_specs", lambda: orig() + [extra])
    with pytest.raises(SystemExit):
        s46.main()


def test_script_stops_on_changed_central_settings(monkeypatch):
    if not HAVE_DATA:
        pytest.skip("saved results and data files are not all here")
    orig = R.default_cfg
    monkeypatch.setattr(R, "default_cfg", lambda **kw: orig(**{**kw, "prior": 0.3}))
    with pytest.raises(SystemExit):
        s46.main()


def test_new_files_have_no_comments_or_docstrings():
    paths = [ROOT / "scripts" / "46_dashboard_bundle.py", ROOT / "irat" / "bundle.py", Path(__file__)]
    for p in paths:
        text = p.read_text()
        assert tokenize.COMMENT not in [t.type for t in tokenize.generate_tokens(io.StringIO(text).readline)], p.name
        assert not [n for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(n)], p.name


def test_new_config_lines_have_no_comments():
    lines = (ROOT / "irat" / "config.py").read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("DASH_DIR"))
    assert all("#" not in l for l in lines[start:])
    assert len(lines[start:]) == 17


def test_new_files_do_not_name_the_assistant_or_its_maker():
    words = ("cla" + "ude", "anthro" + "pic")
    for p in (ROOT / "scripts" / "46_dashboard_bundle.py", ROOT / "irat" / "bundle.py", Path(__file__)):
        low = p.read_text().lower()
        assert not [w for w in words if w in low], p.name

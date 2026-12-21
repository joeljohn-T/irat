import gzip
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from irat import config as C
from irat import fairness as F

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fair35", ROOT / "scripts" / "35_fairness_wards.py")
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)


def test_ratio_has_no_division_by_zero():
    r = F.ratio([1, 2, 3], [2, 0, 4])
    assert r[0] == 0.5 and np.isnan(r[1]) and r[2] == 0.75
    assert not np.isinf(r).any()
    assert np.isnan(F.ratio([0], [0])[0])


def test_road_by_ward_adds_up_and_keeps_all_classes():
    p = pd.DataFrame({"ward_no": [1, 1, 2], "road_class": ["other", "arterial", "other"], "length_m": [500.0, 1500.0, 250.0]})
    r = F.road_by_ward(p).set_index("ward_no")
    assert r.loc[1, "road_km"] == 2.0 and r.loc[2, "road_km"] == 0.25
    assert r.loc[1, "road_km_arterial"] == 1.5 and r.loc[2, "road_km_arterial"] == 0.0 and r.loc[2, "road_km_sub_arterial"] == 0.0
    assert np.allclose(r[["road_km_arterial", "road_km_sub_arterial", "road_km_other"]].sum(axis=1), r["road_km"])


def test_bus_coverage_share_and_length_weighted_trips():
    p = pd.DataFrame({"piece_id": [0, 1, 2, 3], "ward_no": [1, 1, 2, 2], "length_m": [100.0, 300.0, 200.0, 200.0]})
    t = pd.DataFrame({"piece_id": [0, 1, 2, 3], "T_wd": [10.0, 0.0, np.nan, 5.0]})
    b = F.bus_by_ward(p, t, "T_wd").set_index("ward_no")
    assert b.loc[1, "bus_covered_share"] == 0.25 and b.loc[1, "bus_covered_km"] == 0.1
    assert b.loc[1, "bus_trips_mean"] == pytest.approx(10 * 100 / 400)
    assert b.loc[2, "bus_covered_share"] == 0.5 and b.loc[2, "bus_trips_mean"] == pytest.approx(5 * 200 / 400)


def test_bus_coverage_refuses_a_different_piece_order():
    p = pd.DataFrame({"piece_id": [0, 1], "ward_no": [1, 1], "length_m": [10.0, 10.0]})
    with pytest.raises(ValueError):
        F.bus_by_ward(p, pd.DataFrame({"piece_id": [1, 0], "T_wd": [1.0, 1.0]}), "T_wd")
    with pytest.raises(ValueError):
        F.bus_by_ward(p, pd.DataFrame({"piece_id": [0], "T_wd": [1.0]}), "T_wd")


def test_bus_coverage_of_a_ward_without_road_is_blank_not_infinite():
    p = pd.DataFrame({"piece_id": [0], "ward_no": [1], "length_m": [0.0]})
    b = F.bus_by_ward(p, pd.DataFrame({"piece_id": [0], "T_wd": [3.0]}), "T_wd")
    assert b["bus_covered_share"].isna().all() and not np.isinf(b["bus_trips_mean"]).any()


def rows():
    return pd.DataFrame({
        "date": pd.to_datetime(["2020-03-01", "2022-05-01", "2022-06-01", "2024-01-01", "2022-01-01", "2021-01-01"]),
        "ward_no": [1, 1, 1, 2, 2, np.nan],
        "mode": ["Whatsapp", "Whatsapp", "Newspaper", "Sahaaya App", "Sahaaya App", "Whatsapp"]})


def test_complaints_by_year_counts_citizen_channels_with_a_ward_only():
    t = F.complaints_by_year(rows(), {"Whatsapp", "Sahaaya App"}, (2020, 2024), [1, 2, 3]).set_index("ward_no")
    assert list(t.columns) == [f"citizen_{y}" for y in range(2020, 2025)]
    assert t.loc[1, "citizen_2020"] == 1 and t.loc[1, "citizen_2022"] == 1
    assert t.loc[2, "citizen_2022"] == 1 and t.loc[2, "citizen_2024"] == 1
    assert t.loc[3].sum() == 0
    assert t.sum().sum() == 4


def test_mode_table_counts_and_flags():
    m = F.mode_table(rows(), {"Whatsapp"}).set_index("mode")
    assert m.loc["Whatsapp", "complaints"] == 3 and m.loc["Whatsapp", "no_ward"] == 1 and bool(m.loc["Whatsapp", "citizen"])
    assert not bool(m.loc["Newspaper", "citizen"])
    assert m["complaints"].sum() == 6


def test_load_complaint_rows_reads_only_pothole_rows_in_the_years_and_maps_wards(tmp_path):
    f = tmp_path / "g.csv.gz"
    text = ("Sub Category,Grievance Date,Ward Name,Grievance Mode,Officer Name\n"
            "Potholes,2021-03-04,Alpha,Whatsapp,Someone\n"
            "Potholes,2019-03-04,Alpha,Whatsapp,Someone\n"
            "Garbage,2021-03-04,Alpha,Whatsapp,Someone\n"
            "Potholes,2022-03-04,Beta,,Someone\n"
            "Potholes,not a date,Beta,Email,Someone\n"
            "Potholes,2023-03-04,Unknown,Email,Someone\n")
    with gzip.open(f, "wt") as h:
        h.write(text)
    names = tmp_path / "names.csv"
    pd.DataFrame({"complaint_name": ["Alpha", "Beta"], "ward_no": [7, 8]}).to_csv(names, index=False)
    d = F.load_complaint_rows(f, names, (2020, 2024))
    assert list(d.columns) == ["date", "ward_no", "mode"]
    assert len(d) == 3
    assert d["ward_no"].tolist()[:2] == [7, 8] and np.isnan(d["ward_no"].iloc[2])
    assert d["mode"].tolist() == ["Whatsapp", "(blank)", "Email"]


def test_repairs_by_ward_counts_shares_and_wards_without_potholes():
    sel = pd.DataFrame({"ward_no": [1, 1, 1, 2], "a": [1, 0, 1, 0], "b": [1, 1, 1, 1]})
    r = F.repairs_by_ward(sel, ("a", "b"), [1, 2, 3]).set_index("ward_no")
    assert r.loc[1, "kept_potholes_33"] == 3 and r.loc[1, "repaired_a"] == 2 and r.loc[1, "repaired_share_a"] == pytest.approx(2 / 3)
    assert r.loc[2, "repaired_a"] == 0 and r.loc[2, "repaired_share_b"] == 1.0
    assert r.loc[3, "kept_potholes_33"] == 0 and r.loc[3, "repaired_b"] == 0 and np.isnan(r.loc[3, "repaired_share_b"])
    assert r["repaired_b"].sum() == len(sel)


def test_predictions_by_ward_use_only_months_from_the_first_month():
    d = pd.DataFrame({"ward_no": [1, 1, 1, 2], "target_month": ["2022-12", "2023-01", "2023-02", "2023-01"],
                      "Chicago_count": [100.0, 2.0, 4.0, 5.0], "Chicago_score": [0.9, 0.5, 0.7, 0.1], "Bengaluru_count": [9.0, 1.0, 3.0, 2.0],
                      "B1_mean12_count": [7.0, 2.0, 2.0, 1.0], "y_count": [50, 1, 2, 3]})
    p = F.predictions_by_ward(d, "2023-01").set_index("ward_no")
    assert p.loc[1, "pred_months"] == 2 and p.loc[1, "pred_chicago_count"] == 3.0 and p.loc[1, "target_complaints_2023_24"] == 3
    assert p.loc[1, "pred_chicago_score"] == pytest.approx(0.6) and p.loc[2, "pred_bengaluru_count"] == 2.0


def square(x, y, w=10.0):
    return box(x, y, x + w, y + w)


def test_neighbours_edge_corner_gap_and_island():
    geoms = [square(0, 0), square(10, 0), square(20, 10), square(20.5, 0), square(100, 100)]
    nb = F.ward_neighbours(geoms, [1, 2, 3, 4, 5], gap_m=2.0)
    pairs = set(map(tuple, nb.to_numpy()))
    assert (1, 2) in pairs and (2, 1) in pairs
    assert (2, 3) in pairs and (3, 2) in pairs
    assert (2, 4) in pairs
    assert (1, 4) not in pairs and (1, 3) not in pairs
    assert pairs == {(b, a) for a, b in pairs}
    deg = F.neighbour_degree(nb, [1, 2, 3, 4, 5])
    assert deg[5] == 0 and deg[2] == 3 and not any(a == b for a, b in pairs)


def test_neighbours_without_gap_tolerance_miss_a_sliver():
    geoms = [square(0, 0), square(11, 0)]
    assert len(F.ward_neighbours(geoms, [1, 2], gap_m=0.0)) == 0
    assert len(F.ward_neighbours(geoms, [1, 2], gap_m=2.0)) == 2


def base_parts():
    ids = [1, 2]
    table = pd.DataFrame({"ward_no": ids, "complaints_2020_24": [10, 4], "complaints_2022": [3, 2], "road_spend_rs": [1e6, 2e6]})
    road = pd.DataFrame({"ward_no": ids, "road_km": [5.0, 0.0]})
    bus = pd.DataFrame({"ward_no": ids, "bus_covered_share": [0.2, 0.5]})
    weights = pd.DataFrame({"ward_no": ids, "fms_potholes": [6, 0]})
    by_year = pd.DataFrame({"ward_no": ids, "citizen_2022": [3, 2]})
    repairs = pd.DataFrame({"ward_no": ids, "kept_potholes_33": [4, 0]})
    preds = pd.DataFrame({"ward_no": ids, "pred_months": [24, 24]})
    return table, road, bus, weights, by_year, repairs, preds


def test_assemble_derived_measures_and_blanks():
    t = F.assemble(*base_parts()).set_index("ward_no")
    assert t.loc[1, "complaints_per_road_km"] == 2.0 and t.loc[1, "underreport_ratio"] == 0.5 and t.loc[1, "road_spend_per_road_km_rs"] == 2e5
    assert np.isnan(t.loc[2, "complaints_per_road_km"]) and np.isnan(t.loc[2, "underreport_ratio"]) and np.isnan(t.loc[2, "road_spend_per_road_km_rs"])
    assert not np.isinf(t.select_dtypes("number")).any().any()


def test_assemble_refuses_a_duplicate_ward():
    parts = list(base_parts())
    parts[1] = pd.concat([parts[1], parts[1].iloc[[0]]], ignore_index=True)
    with pytest.raises(Exception):
        F.assemble(*parts)


def test_assemble_keeps_one_row_per_ward_when_a_source_misses_one():
    parts = list(base_parts())
    parts[2] = parts[2].iloc[[0]]
    t = F.assemble(*parts)
    assert len(t) == 2 and np.isnan(t.set_index("ward_no").loc[2, "bus_covered_share"])


def test_script_constants_match_config_and_phase_6():
    assert s.N_WARDS == 198 and s.PRED_MONTHS == 24
    assert set(s.CENTRAL_REPAIRS) == set(C.FAIR_SCHEDULERS)
    assert C.FAIR_PRED_FIRST_MONTH == "2023-01" and C.FAIR_BUS_DAY_COLUMN == "T_wd"
    assert C.FAIR_NEIGHBOUR_GAP_M > 0 and C.FAIR_DIR == C.PROCESSED / "fairness"
    assert all(w == w.lower() for w in s.BLOCKED_WORDS)


def test_blocked_column_words_catch_personal_columns():
    cols = ["ward_no", "contractor_phone", "Staff_Name", "road_km"]
    bad = [c for c in cols if any(w in c.lower() for w in s.BLOCKED_WORDS)]
    assert bad == ["contractor_phone", "Staff_Name"]


def test_no_comments_or_docstrings_in_the_new_code():
    import ast
    import io
    import tokenize
    for p in (ROOT / "irat" / "fairness.py", ROOT / "scripts" / "35_fairness_wards.py", Path(__file__)):
        src = p.read_text()
        kinds = [t.type for t in tokenize.generate_tokens(io.StringIO(src).readline)]
        assert tokenize.COMMENT not in kinds
        tree = ast.parse(src)
        docs = [n for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(n)]
        assert not docs

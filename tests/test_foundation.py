"""Phase 1 tests. Run from the irat-major folder:  python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from irat import ahp, config as C
from irat.wards import load_road_spending, load_wards


def test_ahp_weights_match_locked_values():
    w, cr = ahp.weights_and_cr()
    assert np.allclose(w, C.AHP_WEIGHTS, atol=6e-4)
    assert abs(cr) < 0.10


def test_consistency_ratio_detects_bad_judgements():
    _, cr = ahp.weights_and_cr([[1, 9, 1 / 9], [1 / 9, 1, 9], [9, 1 / 9, 1]])
    assert cr > 0.10


def test_minor_project_scores_reproduce():
    zones = pd.read_csv(C.BASELINE / "phase5B_zones_with_traffic.csv")
    old = pd.read_csv(C.BASELINE / "phase5A_zones_scored.csv")
    score = ahp.criteria(zones) @ C.AHP_WEIGHTS
    assert np.allclose(score, old["priority_score"])
    assert [ahp.label(s) for s in score] == old["priority_label"].tolist()


@pytest.mark.parametrize("score,expected", [(0.70, "High"), (0.699, "Medium"), (0.40, "Medium"), (0.399, "Low")])
def test_priority_bands(score, expected):
    assert ahp.label(score) == expected


def test_wards_are_complete_and_areas_are_fixed():
    w = load_wards()
    assert sorted(w["ward_no"]) == list(range(1, 199))
    assert 1.0 < w.set_index("ward_no").loc[164, "area_km2"] < 1.5     # census file says 34,535
    assert w[["sc_st_share", "literate_share", "worker_share"]].to_numpy().max() <= 1


def test_ward_names_map_one_to_one():
    m = pd.read_csv(C.WARD_NAMES)
    assert sorted(m["ward_no"]) == list(range(1, 199))
    assert m["complaint_name"].is_unique


def test_every_ward_has_road_spending():
    s = load_road_spending()
    assert sorted(s.index) == list(range(1, 199)) and (s > 0).all()


def test_pothole_file_has_no_personal_columns():
    cols = pd.read_csv(C.FIX_MY_STREET, nrows=1).columns.str.lower()
    assert not cols.str.contains("phone|complain|commentby|mobile|email").any()

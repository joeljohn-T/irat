import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import dash as D

spec = importlib.util.spec_from_file_location("s70", ROOT / "scripts" / "70_bus_coverage.py")
s70 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s70)
SAVED = C.RESULTS / D.COVERAGE_FILE


def toy():
    pieces = pd.DataFrame(dict(piece_id=range(5), road_class=["arterial", "arterial", "sub_arterial", "other", "other"], length_m=[1000.0, 1000.0, 2000.0, 3000.0, 1000.0],
                               cell_res8=["a", "b", "a", "b", "b"]))
    trips = pd.DataFrame(dict(piece_id=range(5), T_wd=[3, 1, 0, 0, 0], T_sat=[0, 0, 0, 0, 2], T_sun=[0, 0, 0, 0, 0]))
    return pieces, trips


def test_share_is_covered_length_over_road_length():
    t = s70.coverage(*toy(), n_boot=50).set_index("group")
    assert t["share"].round(6).to_dict() == {"arterial": 1.0, "sub_arterial": 0.0, "other": 0.25, "all": 0.375}
    assert t.loc["all", ["road_km", "covered_km"]].tolist() == [8.0, 3.0]


def test_a_road_type_with_no_road_gives_no_share_and_no_error():
    pieces, trips = toy()
    keep = pieces["road_class"] != "sub_arterial"
    t = s70.coverage(pieces[keep].reset_index(drop=True), trips[keep].reset_index(drop=True), n_boot=20).set_index("group")
    assert np.isnan(t.loc["sub_arterial", "share"]) and t.loc["other", "share"] == pytest.approx(0.25)


def test_files_in_a_different_order_are_refused():
    pieces, trips = toy()
    with pytest.raises(ValueError):
        s70.coverage(pieces, trips.iloc[::-1].reset_index(drop=True), n_boot=10)


def test_saved_table_falls_from_main_to_small_roads():
    t = pd.read_csv(SAVED)
    assert t["group"].tolist() == list(D.ROAD_NAMES) and "city" not in t.columns
    assert ((t["lo"] <= t["share"]) & (t["share"] <= t["hi"])).all()
    s = t.set_index("group")
    assert [round(100 * s.loc[g, "share"], 1) for g in D.ROAD_NAMES] == [99.2, 74.9, 8.5, 24.7]
    assert s.loc["arterial", "lo"] > s.loc["sub_arterial", "hi"] and s.loc["sub_arterial", "lo"] > s.loc["other", "hi"]


@pytest.mark.skipif(not (s70.PIECES.exists() and s70.TRIPS.exists()), reason="the road and bus files are not on this computer")
def test_script_gives_the_saved_table_again(tmp_path, monkeypatch):
    monkeypatch.setattr(s70, "OUT", tmp_path / "out" / "coverage_70.csv")
    s70.problems.clear()
    assert s70.main() == 0
    pd.testing.assert_frame_equal(pd.read_csv(s70.OUT), pd.read_csv(SAVED), atol=2e-5)

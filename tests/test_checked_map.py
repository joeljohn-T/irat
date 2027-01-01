import io
import json
import re
import shutil
import sys
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from irat import checked_map as M
from irat import config as C
from irat import dash as D

PAGE = ROOT / "app" / "views" / "city_map.py"
NEW, OLD = "Map with photo checks, ordinary roads", "First map, good roads"


@pytest.fixture(scope="module")
def cells():
    return D.read_table("city/map_cells_101_P2.csv")["cell"].tolist()


@pytest.fixture(scope="module")
def codes(cells):
    return M.from_table(pd.read_csv(M.RESULTS / M.YEAR), cells)


def page():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(PAGE), default_timeout=120).run()


def words(at):
    return " ".join(re.sub("<[^>]+>", " ", m.value) for m in at.markdown)


def numbers(at):
    block = next(m.value for m in at.markdown if "Cells flagged" in m.value and 'class="stat"' in m.value)
    return [int(x.replace(",", "")) for x in re.findall(r">([\d,]+)<", block)[:4]]


def test_pack_and_unpack_by_hand():
    flag, there, seen = np.array([[1, 0, 1, 0, 1, 0]]), np.array([[0, 0, 3, 1, 1, 2]]), np.array([[0, 0, 2, 1, 0, 0]])
    codes = M.pack(flag, there, seen)
    assert codes.tolist() == [[1, 0, 7, 6, 3, 2]]
    assert [x.tolist() for x in M.unpack(codes)] == [(flag > 0).tolist(), (there > 0).tolist(), (seen > 0).tolist()]
    got = M.year_numbers(codes)
    assert got == dict(found_share=0.5, false_share=0.5, fa_cell_days=1, flagged_cell_days=3)
    s = M.day_state(codes, 0)
    assert {k: v.astype(int).tolist() for k, v in s.items()} == dict(flagged=[1, 0, 1, 0, 1, 0], has_pothole=[0, 0, 1, 1, 1, 1], false_alarm=[1, 0, 0, 0, 0, 0], missed=[0, 0, 0, 1, 0, 1], hit=[0, 0, 1, 0, 1, 0], out_of_sight=[0, 0, 0, 0, 0, 1])


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        M.pack([[1]], [[0]], [[1]])
    with pytest.raises(ValueError):
        M.pack([[1, 0]], [[1]], [[1]])
    with pytest.raises(ValueError):
        M.unpack([[8]])
    with pytest.raises(ValueError):
        M.to_table(np.zeros((2, 2), np.uint8), ["a"], ["x", "y"])
    t = M.to_table(np.array([[1, 2]], np.uint8), ["a", "b"], ["x"])
    assert M.from_table(t, ["a", "b"]).tolist() == [[1, 2]]
    with pytest.raises(ValueError):
        M.from_table(t, ["b", "a"])


def test_no_division_by_zero():
    empty, full = M.year_numbers(np.zeros((1, 2), np.uint8)), M.year_numbers(np.full((1, 2), 6, np.uint8))
    assert np.isnan(empty["found_share"]) and empty["false_share"] == 0
    assert np.isnan(full["false_share"]) and full["found_share"] == 0


def test_the_saved_year_gives_the_numbers_of_script_67(codes):
    from irat import worn_roads as W
    row = M.saved_row(pd.read_csv(W.RESULTS / "test_rows_67.csv"))
    got = M.year_numbers(codes)
    assert got["found_share"] == pytest.approx(row["found_share"], abs=1e-9) and got["false_share"] == pytest.approx(row["false_share"], abs=1e-9)
    assert got["fa_cell_days"] == row["fa_cell_days"]
    saved = json.loads((M.RESULTS / M.SUMMARY).read_text())
    assert saved["problems"] == [] and all(saved[k] == pytest.approx(v) for k, v in got.items())
    assert (M.CASE, M.SETTING, M.MISTAKES) == (D.MIXED_CASE, D.MIXED_SETTING, "random")


def test_the_year_shown_is_close_to_the_average_of_all_years(codes):
    mean, got = D.mixed_road_map(D.read_result(D.MIXED_FILE)), M.year_numbers(codes)
    assert abs(got["found_share"] - mean["found_share"]) < 0.01 and abs(got["false_share"] - mean["false_share"]) < 0.01


def test_the_file_covers_every_cell_and_day(codes, cells):
    t = pd.read_csv(M.RESULTS / M.YEAR, usecols=["day", "date"])
    assert codes.shape == (C.SIM_DAYS, len(cells)) and t["day"].tolist() == list(range(C.SIM_DAYS))
    assert t["date"].iloc[0] == str(C.SIM_START_DATE) and t["date"].iloc[-1] == D.date_for_day(C.SIM_DAYS - 1)


def test_the_page_opens_with_the_photo_check_map_and_can_switch(codes):
    at = page()
    assert not at.exception and at.radio(key="which_map").value == NEW
    state = D.day_counts(M.day_state(codes, 120))
    assert numbers(at) == [state["flagged"], state["hit"], state["false_alarm"], state["missed"]]
    assert "does not show that map" not in words(at) and f"Simulated year {M.SEED}" in words(at)
    at.radio(key="which_map").set_value(OLD).run()
    assert not at.exception
    post = D.read_table("city/posterior_101_P2.csv.gz").iloc[:, 2:].to_numpy()
    count = D.read_table("city/potholes_101_P2.csv.gz").iloc[:, 2:].to_numpy()
    old = D.day_counts(D.cell_day_state(post, count, 120))
    assert numbers(at) == [old["flagged"], old["hit"], old["false_alarm"], old["missed"]]
    assert "Every road is a good road" in words(at)


def test_the_first_map_is_never_called_new_on_this_page():
    at = page()
    shown = words(at) + " ".join(str(x) for d in at.dataframe for x in d.value.astype(str).to_numpy().ravel())
    assert "new map" not in shown.lower() and "First map" in shown


def test_the_page_says_when_the_year_is_missing(monkeypatch, tmp_path):
    import streamlit as st
    copy = tmp_path / "results"
    for name in (D.MIXED_FILE, f"{C.FAIR_RESULTS.name}/methods_60.csv", "phase9_65_claim_limits/detect_road_kind_65.csv"):
        (copy / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(C.RESULTS) / name, copy / name)
    monkeypatch.setattr(C, "RESULTS", copy)
    st.cache_resource.clear()
    at = page()
    st.cache_resource.clear()
    assert not at.exception and M.YEAR in words(at) and "not on this computer" in words(at)


def test_the_code_has_no_comments():
    for path in (ROOT / "irat" / "checked_map.py", ROOT / "scripts" / "74_checked_map_year.py", Path(__file__)):
        assert not [t for t in tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline) if t.type == tokenize.COMMENT]

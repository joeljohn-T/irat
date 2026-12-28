import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from irat import bundle as B
from irat import config as C
from irat import dash as D
from irat import visual as V

VIEWS = [p.replace("-", "_") for p in V.PAGES]
TABLES = sorted((D.SHIPPED_DIR / "tables").glob("*"))
WARD_TABLE = "phase7_wards_35.csv"


def forget():
    st.cache_data.clear()
    st.cache_resource.clear()


@pytest.fixture
def fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "DASH_DIR", tmp_path / "not_built")
    monkeypatch.setattr(C, "RS_DEMO_DIR", tmp_path / "no_videos")
    monkeypatch.setattr(C, "RS_DEMO_BOXES", tmp_path / "no_boxes")
    forget()
    yield tmp_path
    forget()


def run(view):
    return AppTest.from_file(str(ROOT / "app" / "views" / f"{view}.py"), default_timeout=120).run()


def words(app):
    return " ".join(re.sub("<[^>]+>", " ", str(m.value)) for m in app.markdown)


def warnings(app):
    return [m.value for m in app.markdown if m.value.startswith('<div class="warn">')]


def copy_shipped(folder, monkeypatch, leave_out):
    target = folder / "copy"
    shutil.copytree(D.SHIPPED_DIR, target)
    (target / leave_out).unlink()
    monkeypatch.setattr(D, "SHIPPED_DIR", target)


def test_the_built_bundle_comes_first_and_the_shipped_one_second(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "DASH_DIR", tmp_path)
    assert D.shipped() and D.bundle_root() == D.SHIPPED_DIR and D.missing_files() == []
    (tmp_path / "manifest.json").write_text("{}")
    assert not D.shipped() and D.bundle_root() == tmp_path
    assert D.bundle_root(tmp_path / "x") == tmp_path / "x" and not D.shipped(tmp_path / "x")


@pytest.mark.parametrize("view", VIEWS)
def test_every_page_runs_from_a_fresh_copy(fresh, view):
    app = run(view)
    assert not app.exception, [e.value for e in app.exception]
    assert app.title[0].value and "chip chip-" in " ".join(str(m.value) for m in app.markdown)
    assert bool(warnings(app)) == (view == "potholes")


def test_the_page_without_its_video_says_so_and_still_shows_the_test(fresh):
    app = run("potholes")
    assert "The video player is off in this copy" in warnings(app)[0] and "T1.mp4" in words(app)
    assert "33 of 68 clear potholes found" in words(app) and len(app.dataframe) == 1
    assert not app.button and not app.selectbox


def test_the_detection_scores_carry_the_limit_of_their_test_images(fresh):
    text = words(run("compare"))
    assert "45.57% to 45.76%" in text and "at least 63% of the test images (487 of 772) show a stretch of road that is also in training" in text


def test_a_missing_table_gives_a_message_and_not_an_error(fresh, monkeypatch):
    copy_shipped(fresh, monkeypatch, "tables/phase7_gaps_36.csv")
    app = run("fairness")
    assert not app.exception and "phase7_gaps_36.csv" in warnings(app)[0] and "not in this copy" in warnings(app)[0]


def test_a_missing_main_file_gives_a_message_and_not_an_error(fresh, monkeypatch):
    copy_shipped(fresh, monkeypatch, "geo/wards.geojson")
    app = run("overview")
    assert not app.exception and "geo/wards.geojson" in warnings(app)[0] and "not complete" in warnings(app)[0]


def test_missing_scores_give_a_message_on_the_clip_page(fresh, monkeypatch):
    monkeypatch.setattr(C, "RESULTS", fresh / "no_results")
    app = run("potholes")
    assert not app.exception and "clips_06.csv" in warnings(app)[0]


def same_table(a, b):
    return pd.read_csv(a, keep_default_na=False, dtype=str).equals(pd.read_csv(b, keep_default_na=False, dtype=str))


def same_labels(path, table):
    return pd.read_csv(path, dtype=str).equals(table.astype(str).reset_index(drop=True))


def test_shipped_tables_equal_the_saved_results():
    sources = {s["out"]: ROOT / s["src"] for s in B.table_specs() if s["src"].startswith("results/")}
    summaries = {out: ROOT / src for out, src, _ in B.json_sources()}
    compared = set()
    for path in TABLES:
        if path.name in sources:
            assert same_table(path, sources[path.name]), path.name
            compared.add(path.name)
        elif path.name in summaries:
            assert json.loads(path.read_text()) == json.loads(summaries[path.name].read_text()), path.name
            compared.add(path.name)
    assert {p.name for p in TABLES} - compared == {"licences.csv", "phase5_transfer_predictions_30.csv.gz", "phase6_selected_33.csv.gz", WARD_TABLE}
    assert same_labels(D.SHIPPED_DIR / "tables" / "licences.csv", B.licence_rows())
    assert same_table(D.SHIPPED_DIR / "labels.csv", C.DASH_RESULTS / "labels_46.csv")
    assert D.read_json("manifest.json", D.SHIPPED_DIR) == json.loads((C.DASH_RESULTS / "manifest_46.json").read_text())


def test_the_ward_table_holds_only_public_census_columns():
    wards = pd.read_csv(D.SHIPPED_DIR / "tables" / WARD_TABLE)
    assert wards.columns.tolist() == ["ward_no", "ward_name", "sc_st_share"] and wards["ward_no"].is_unique and len(wards) == 198
    census = pd.DataFrame([f["properties"] for f in json.loads((ROOT / "data" / "raw" / "bbmp_wards_198.geojson").read_text())["features"]])
    assert (census["POP_TOTAL"] > 0).all()
    both = wards.merge(census, left_on="ward_no", right_on="WARD_NO", validate="one_to_one")
    assert len(both) == 198 and (both["ward_name"] == both["WARD_NAME"]).all()
    assert np.allclose(both["sc_st_share"], (both["POP_SC"] + both["POP_ST"]) / both["POP_TOTAL"], rtol=0, atol=1e-12)


def test_shipped_files_hold_no_personal_columns_and_stay_small():
    files = [p for p in D.SHIPPED_DIR.rglob("*") if p.is_file()]
    assert sum(p.stat().st_size for p in files) < 6_000_000
    for path in files:
        if ".csv" in path.name:
            table = pd.read_csv(path, nrows=2000)
            assert B.forbidden_columns(table.columns) == [], path.name
            assert [c for c in table.select_dtypes(["object", "string"]) if B.phone_like(table[c])] == [], path.name


def test_the_light_install_names_what_the_pages_import():
    light = (ROOT / "app" / "requirements.txt").read_text()
    full = (ROOT / "requirements.txt").read_text()
    for name in ("streamlit", "plotly", "pandas", "numpy", "h3"):
        assert name in light and name in full
    assert "ultralytics" not in light and "#" not in light

"""Checks for the formulas and joins in scripts/09_severity_grades.py (made-up data, plus the
saved CARD and PothRGBD numbers when they are on disk)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("severity_grades", ROOT / "scripts" / "09_severity_grades.py")
s9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s9)
config = s9.config


def test_cutoffs_in_config():
    assert config.SEVERITY_DEPTH_MM == (25, 50)
    assert config.SEVERITY_DEPTH_MM_ARXIV == (20, 50)
    assert config.ASTM_MIN_DEPTH_MM == 13
    assert config.SEVERITY_SIZE_MM == (200, 450)


def test_depth_grade_boundaries():
    g = s9.grade([0.0, 25.0, 25.01, 50.0, 50.01, 200.0], (25, 50))
    assert list(g) == ["Low", "Low", "Medium", "Medium", "High", "High"]


def test_grade_keeps_nan():
    g = s9.grade([np.nan, 10.0], (25, 50))
    assert g[0] is None and g[1] == "Low"


def test_arxiv_grade_differs_only_between_20_and_25():
    d = np.array([19.0, 22.0, 26.0, 60.0])
    assert list(s9.grade(d, (20, 50))) == ["Low", "Medium", "Medium", "High"]
    assert list(s9.grade(d, (25, 50))) == ["Low", "Low", "Medium", "High"]


@pytest.mark.parametrize("depth,width,expected", [
    (20, 150, "Low"), (20, 300, "Low"), (20, 600, "Medium"),
    (40, 150, "Low"), (40, 300, "Medium"), (40, 600, "High"),
    (60, 150, "Medium"), (60, 300, "Medium"), (60, 600, "High"),
    (12.9, 300, None), (40, 99, None),
    (20, 800, "Medium"), (30, 800, "High"),
])
def test_astm_matrix(depth, width, expected):
    assert s9.astm_grade([depth], [width])[0] == expected


def test_counts():
    assert s9.counts(np.array(["Low", "High", None, "Low"], dtype=object)) == (2, 0, 1)


def test_pinhole_width():
    # 100 px at 1 m with fx 462 -> 216.45 mm; zero range gives NaN, not a division error
    w = s9.pinhole_width_mm([100, 0], [200, 50], [1.0, 0.0], 462.0)
    assert w[0] == pytest.approx(100_000 / 462.0)
    assert np.isnan(w[1])
    with pytest.raises(ValueError):
        s9.pinhole_width_mm([0], [1], [1.0], 0.0)


def test_card_width_without_distortion():
    cam = pd.Series({"fx": 1000.0, "fy": 1000.0, "cx": 960.0, "cy": 600.0,
                     "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0, "k3": 0.0})
    row = pd.Series({"x1": 900.0, "x2": 1000.0, "y1": 700.0, "y2": 740.0, "range_m": 10.0})
    assert s9.card_width_mm(row, cam) == pytest.approx(1000.0, rel=1e-6)
    row["range_m"] = 0.0
    assert np.isnan(s9.card_width_mm(row, cam))


def test_card_width_with_distortion_is_wider_for_barrel():
    # Barrel distortion (k1 < 0) squeezes the picture, so undistorting widens an off-centre box
    cam = pd.Series({"fx": 1000.0, "fy": 1000.0, "cx": 960.0, "cy": 600.0,
                     "k1": -0.2, "k2": 0.0, "p1": 0.0, "p2": 0.0, "k3": 0.0})
    row = pd.Series({"x1": 1500.0, "x2": 1600.0, "y1": 600.0, "y2": 600.0, "range_m": 10.0})
    assert s9.card_width_mm(row, cam) > 1000.0


def test_edge():
    e = s9.touches_edge([0.5, 10, 10], [50, 639.5, 600], 640)
    assert list(e) == [True, True, False]


def test_kappa():
    assert s9.weighted_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == pytest.approx(1.0)
    assert np.isnan(s9.weighted_kappa([], []))
    assert np.isnan(s9.weighted_kappa([1, 1], [1, 1]))      # no expected disagreement
    # hand example: obs = [[.5,0],[0,0]] style with 3 classes
    a, b = [0, 0, 1, 2], [0, 1, 1, 1]
    # obs: (0,0)=.25 (0,1)=.25 (1,1)=.25 (2,1)=.25; row sums .5 .25 .25; col sums .25 .75 0
    obs_w = 0.25 * 0.5 + 0.25 * 0.5                         # weights |i-j|/2
    exp = np.outer([0.5, 0.25, 0.25], [0.25, 0.75, 0.0])
    w = np.abs(np.subtract.outer(np.arange(3), np.arange(3))) / 2
    assert s9.weighted_kappa(a, b) == pytest.approx(1 - obs_w / (w * exp).sum())


def test_spearman():
    assert s9.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert s9.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(s9.spearman([1, 1, 1], [1, 2, 3]))


def test_bootstrap_is_repeatable():
    x, y = np.arange(50.0), np.arange(50.0) ** 2
    assert s9.bootstrap_ci(s9.spearman, x, y) == s9.bootstrap_ci(s9.spearman, x, y)
    lo, hi = s9.bootstrap_ci(s9.spearman, x, y)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


def test_card_join_drops_reviewed_and_edge_boxes():
    boxes = pd.DataFrame({
        "usable": [True, True, True, False, True],
        "spot": [0, 0, 1, 1, 2],
        "depth_mm": [10.0, 20.0, 30.0, 99.0, 60.0],
        "noise_mm": [5.0, 5.0, 5.0, 5.0, 5.0],
        "range_m": [10.0, 10.0, 10.0, 10.0, 10.0],
        "x1": [900.0, 900.0, 0.0, 900.0, 900.0], "x2": [1000.0, 1000.0, 100.0, 1000.0, 1000.0],
        "y1": [600.0] * 5, "y2": [600.0] * 5,
        "sequence": ["s"] * 5})
    review = pd.DataFrame({"spot": [2], "verdict": ["remove: kerb inside ring"]})
    cams = pd.DataFrame({"sequence": ["s"], "image_width": [1920], "image_height": [1200],
                         "fx": [1000.0], "fy": [1000.0], "cx": [960.0], "cy": [600.0],
                         "k1": [0.0], "k2": [0.0], "p1": [0.0], "p2": [0.0], "k3": [0.0]})
    t, removed = s9.card_table(boxes, review, cams)
    assert removed == 1
    assert list(t.spot) == [0, 1]
    assert t.loc[t.spot == 0, "depth_mm"].item() == pytest.approx(15.0)   # median of usable boxes
    assert t.loc[t.spot == 1, "depth_mm"].item() == pytest.approx(30.0)   # unusable box left out
    assert t.loc[t.spot == 0, "width_mm"].item() == pytest.approx(1000.0)
    assert np.isnan(t.loc[t.spot == 1, "width_mm"].item())                 # only box touches the edge


def test_card_join_needs_every_camera():
    boxes = pd.DataFrame({"usable": [True], "spot": [0], "depth_mm": [1.0], "noise_mm": [1.0], "range_m": [1.0],
                          "x1": [1.0], "x2": [2.0], "y1": [1.0], "y2": [2.0], "sequence": ["other"]})
    cams = pd.DataFrame({"sequence": ["s"], "image_width": [10], "image_height": [10], "fx": [1.0], "fy": [1.0],
                         "cx": [5.0], "cy": [5.0], "k1": [0.0], "k2": [0.0], "p1": [0.0], "p2": [0.0], "k3": [0.0]})
    with pytest.raises(SystemExit):
        s9.card_table(boxes, pd.DataFrame({"spot": [], "verdict": []}), cams)


def test_poth_table_uses_usable_only_and_edge():
    spots = pd.DataFrame({"usable": [True, False, True], "image": ["a", "b", "c"], "polygon": [0, 0, 0],
                          "depth_mm": [30.0, 40.0, 50.0], "noise_mm": [4.0] * 3, "range_m": [1.0, 1.0, 1.0],
                          "x1": [100.0, 100.0, 0.0], "y1": [0.0] * 3, "x2": [200.0, 200.0, 300.0], "y2": [10.0] * 3})
    t = s9.poth_table(spots)
    assert list(t.image) == ["a", "c"]
    assert t.width_mm[0] == pytest.approx(100_000 / 462.0)
    assert np.isnan(t.width_mm[1])


SAVED = ROOT / "results" / "phase3_08_pothrgbd" / "spots.csv"


@pytest.mark.skipif(not SAVED.exists(), reason="saved PothRGBD numbers not on disk")
def test_saved_pothrgbd_grades():
    t = s9.add_grades(s9.poth_table(pd.read_csv(SAVED)))
    assert len(t) == 1027
    assert s9.counts(t.grade_depth_fhwa) == (262, 469, 296)
    assert s9.counts(t.grade_depth_arxiv) == (183, 548, 296)

"""Checks for the formulas and joins in scripts/08_pothrgbd_depth.py (made-up data, plus the
saved CARD numbers when they are on disk)."""
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pothrgbd_depth", ROOT / "scripts" / "08_pothrgbd_depth.py")
p8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p8)
card = p8.card

FX = p8.FX_NOMINAL
# Tilted road seen from a camera 0.9 m up: unnormalised plane normal m, points p with m.p = A
A, B, C = 0.9, 0.15, 0.05
M = np.array([-B, 1.0, -C])
M_LEN = float(np.linalg.norm(M))
BOX = (300, 400, 340, 430)         # hole rectangle in pixels (inclusive)


def depth_image(hole_m=0.03, diamond=False):
    """Depth map (mm, uint16) of the tilted road with a hole whose floor is hole_m
    (measured at right angles to the road) below the road everywhere inside the polygon."""
    u, v = np.meshgrid(np.arange(640), np.arange(480))
    ray = np.stack([(u - p8.CX) / FX, (v - p8.CY) / FX, np.ones_like(u, float)], axis=-1)
    mr = ray @ M
    inside = (u >= BOX[0]) & (u <= BOX[2]) & (v >= BOX[1]) & (v <= BOX[3])
    if diamond:
        cu, cv_ = (BOX[0] + BOX[2]) / 2, (BOX[1] + BOX[3]) / 2
        inside &= (np.abs(u - cu) / ((BOX[2] - BOX[0]) / 2) + np.abs(v - cv_) / ((BOX[3] - BOX[1]) / 2)) <= 1
    z = np.where(inside, (A + hole_m * M_LEN) / np.where(mr > 0.05, mr, np.nan), A / np.where(mr > 0.05, mr, np.nan))
    z = np.where(np.isfinite(z) & (z < 30), z, 0)
    return np.round(z * 1000).astype(np.uint16)


def rect_poly():
    x1, y1, x2, y2 = BOX
    return [np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float)]


def diamond_poly():
    x1, y1, x2, y2 = BOX
    cu, cv_ = (x1 + x2) / 2, (y1 + y2) / 2
    return [np.array([[cu, y1], [x2, cv_], [cu, y2], [x1, cv_]], float)]


# --- back-projection --------------------------------------------------------
def test_backproject_centre_and_offset():
    pts = p8.backproject([p8.CX, p8.CX + FX], [p8.CY, p8.CY], [1000, 2000], FX)
    assert pts[0] == pytest.approx([0, 0, 1.0])
    assert pts[1] == pytest.approx([2.0, 0, 2.0])      # one focal length right, at 2 m: x = z


# --- the depth formula --------------------------------------------------------
def test_depth_recovers_known_hole_on_a_tilted_road():
    row = p8.measure_polygon(depth_image(0.03).astype(np.float32), rect_poly(), 0)
    assert row["depth_mm"] == pytest.approx(30.0, abs=1.0)
    assert row["usable"] is True
    assert row["method_gap_mm"] == 0.0                   # equals script 07's measure_box
    assert row["p90_box_mm"] == pytest.approx(30.0, abs=1.0)
    assert row["p95_poly_mm"] == pytest.approx(30.0, abs=1.0)


def test_depth_scales_with_the_hole():
    a = p8.measure_polygon(depth_image(0.02).astype(np.float32), rect_poly(), 0)["depth_mm"]
    b = p8.measure_polygon(depth_image(0.06).astype(np.float32), rect_poly(), 0)["depth_mm"]
    assert b / a == pytest.approx(3.0, rel=0.05)


def test_raw_depth_difference_would_be_wrong_on_a_tilt():
    """Why a plane fit at right angles is needed: along the camera ray the same hole
    reads several times deeper on this tilt."""
    flat, hole = depth_image(0.0).astype(float), depth_image(0.03).astype(float)
    along_ray = (hole - flat)[415, 320]
    assert along_ray > 2 * 30.0


def test_polygon_smaller_than_box_still_gives_depth():
    d = depth_image(0.03, diamond=True).astype(np.float32)
    row = p8.measure_polygon(d, diamond_poly(), 0)
    assert row["poly_pts"] < row["box_pts"]
    assert row["depth_mm"] == pytest.approx(30.0, abs=1.5)    # the diamond covers about half the box
    assert row["p90_poly_mm"] == pytest.approx(30.0, abs=1.5)


def test_other_ring_choices_run_and_agree_on_a_clean_plane():
    d = depth_image(0.03).astype(np.float32)
    for kwargs in ({"ring_frac": 0.5}, {"ring_frac": 2.0}, {"band": 15}, {"fx": 600.0}):
        r = p8.polygon_depths(d, rect_poly(), 0, **kwargs)
        assert r["ring_pts"] >= 100
        if "fx" not in kwargs:        # a wrong focal length bends the plane, so it is only run
            assert r["depth_mm"] == pytest.approx(30.0, abs=1.5)


def test_other_polygons_are_left_out_of_the_ring():
    d = depth_image(0.03).astype(np.float32)
    second = np.array([[250, 400], [270, 400], [270, 430], [250, 430]], float)
    alone = p8.polygon_depths(d, rect_poly(), 0)
    both = p8.polygon_depths(d, rect_poly() + [second], 0)
    assert both["ring_pts"] < alone["ring_pts"]


# --- empty and missing data ----------------------------------------------------
def test_all_missing_depth_gives_nan_not_an_error():
    row = p8.measure_polygon(np.zeros((480, 640), np.float32), rect_poly(), 0)
    assert np.isnan(row["depth_mm"]) and row["usable"] is False and row["method_gap_mm"] == 0.0
    assert p8.is_usable(row) is False


def test_stats_and_ratio_without_division_by_zero():
    empty = p8.depth_stats([], [])
    assert empty["spots"] == 0 and empty["median_depth_mm"] is None
    assert p8.ratio_to_paper(None) is None and p8.ratio_to_paper(float("nan")) is None
    assert p8.ratio_to_paper(23.7) == 1.0
    s = p8.depth_stats([7, 30, 50], [4, 4, 4])          # 7 is under 2 x 4 = 8
    assert (s["spots"], s["median_depth_mm"], s["over_2x_noise"], s["over_20_mm"], s["over_40_mm"]) == (3, 30.0, 2, 2, 1)


# --- labels and file joins -------------------------------------------------------
def test_parse_polygons_to_pixels_and_skips_bad_lines():
    text = "0 0.5 0.5 0.6 0.5 0.6 0.6\n0 0.1 0.1 0.2 0.2\n\n0 0.1 0.1 0.2 0.2 0.3\n"
    polys = p8.parse_polygons(text)
    assert len(polys) == 1 and polys[0].shape == (3, 2)
    assert polys[0][0] == pytest.approx([320, 240])
    assert p8.polygon_box(polys[0]) == pytest.approx((320, 240, 384, 288))


def test_pairing_drops_duplicates_odd_sizes_and_unlabelled(tmp_path):
    names = ["20250305_100000", "20250305_100100", "20250305_100200", "20250305_100300", "20250305_100400"]
    images = [str(tmp_path / f"{n}_color_png.rf.a.jpg") for n in names]
    images.append(str(tmp_path / f"{names[1]}_color_png.rf.b.jpg"))          # same timestamp twice
    depths = [str(tmp_path / f"{n}_depth.npy") for n in names] + [str(tmp_path / f"{names[1]}_depth (2).npy")]
    good = "0 0.1 0.1 0.2 0.1 0.2 0.2\n"
    labels = []
    for img in images:
        lp = Path(img).with_suffix(".txt")
        lp.write_text("" if "100300" in img else good)
        labels.append(str(lp))
    sizes = {img: (640, 480) for img in images}
    sizes[images[2]] = (633, 396)
    pairs, left = p8.pair_files(images, depths, labels, lambda p: sizes[p])
    assert [Path(p[0]).name[:15] for p in pairs] == [names[0], names[4]]
    assert dict(left) == {"duplicate_timestamp": 2, "other_size": 1, "no_polygon": 1}
    assert pairs[0][1].endswith("20250305_100000_depth.npy")


def test_ensure_data_uses_unpacked_files_and_rejects_bad_zips(tmp_path):
    folder = tmp_path / "ok"
    folder.mkdir()
    (folder / "a.npy").write_bytes(b"x")
    (folder / "a.jpg").write_bytes(b"x")
    assert p8.ensure_data(folder, allow_download=False) == folder
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "images.zip").write_bytes(b"not the right file")
    with pytest.raises(SystemExit):
        p8.ensure_data(bad, allow_download=False)
    empty = tmp_path / "empty"
    with pytest.raises(SystemExit):
        p8.ensure_data(empty, allow_download=False)


# --- CARD reproduction -----------------------------------------------------------
def test_card_final_applies_usable_rule_spots_and_kerb_verdicts():
    boxes = pd.DataFrame({"usable": [True, True, True, False, True], "spot": [0, 0, 1, 1, 2],
                          "depth_mm": [10.0, 20.0, 40.0, 900.0, 60.0], "noise_mm": [4.0, 6.0, 5.0, 5.0, 8.0]})
    review = pd.DataFrame({"spot": [1, 2], "verdict": ["keep", "remove: kerb inside ring"]})
    spots, removed = p8.card_final(boxes, review)
    assert removed == 1 and list(spots.index) == [0, 1]
    assert spots.loc[0, "depth_mm"] == 15.0 and spots.loc[0, "noise_mm"] == 5.0
    assert spots.loc[1, "depth_mm"] == 40.0          # the unusable 900 mm box is not used


@pytest.mark.skipif(not (p8.CARD_DIR / "boxes.csv").exists(), reason="saved CARD results not on this machine")
def test_saved_card_numbers_give_15_4_mm():
    spots, removed = p8.card_final(pd.read_csv(p8.CARD_DIR / "boxes.csv"), pd.read_csv(p8.CARD_DIR / "review.csv"))
    s = p8.depth_stats(spots.depth_mm, spots.noise_mm)
    assert removed == 10
    assert (s["spots"], s["median_depth_mm"], s["median_noise_mm"], s["over_2x_noise"]) == (192, 15.4, 6.3, 123)
    assert (s["over_20_mm"], s["over_40_mm"]) == (77, 18)


def test_method_constants_are_script_07s():
    assert card.DEPTH_PCTL == 95 and card.RING_FRAC == 1.0 and card.MAX_ROAD_NOISE_MM == 15.0
    assert p8.PAPER_PCTL == 90 and p8.PAPER_MEDIAN_MM == 23.7

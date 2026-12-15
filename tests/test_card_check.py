"""Checks for the formulas in scripts/kaggle/07_card_check.py (made-up data only)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "kaggle" / "07_card_check.py"
spec = importlib.util.spec_from_file_location("card_check", SCRIPT)
card = importlib.util.module_from_spec(spec)
spec.loader.exec_module(card)

CAM = {"fx": 1000.0, "fy": 1000.0, "cx": 960.0, "cy": 600.0, "image_width": 1920, "image_height": 1200,
       "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0]}


def road(hole_m=0.05, noise_m=0.0, seed=0):
    """Flat road 1.5 m below the camera, with a 0.6 x 0.6 m hole 8 m ahead."""
    x, z = np.meshgrid(np.arange(-2, 2, 0.04), np.arange(6, 10.5, 0.04))
    x, z = x.ravel(), z.ravel()
    y = np.full_like(x, 1.5) + np.random.default_rng(seed).normal(0, noise_m, len(x))
    y[(np.abs(x) < 0.3) & (np.abs(z - 8) < 0.3)] += hole_m      # camera Y points down
    return np.column_stack([x, y, z])


def hole_box(pts):
    u, v = card.project(pts, CAM)
    m = (np.abs(pts[:, 0]) < 0.3) & (np.abs(pts[:, 2] - 8) < 0.3)
    return u, v, (u[m].min(), v[m].min(), u[m].max(), v[m].max())


def test_parse_labels_to_pixels():
    assert card.parse_labels("1 0.5 0.5 0.1 0.2\n\n", 1000, 500) == [(1, 450.0, 200.0, 550.0, 300.0)]
    with pytest.raises(ValueError):
        card.parse_labels("1 0.5 0.5", 10, 10)


def test_project_centre_behind_and_distortion():
    u, v = card.project(np.array([[0.0, 0.0, 5.0], [0.0, 0.0, -5.0]]), CAM)
    assert (u[0], v[0]) == (960.0, 600.0)
    assert np.isnan(u[1])
    bent = dict(CAM, dist_coeffs=[-0.1, 0.0, 0.0, 0.0, 0.0])
    u2, _ = card.project(np.array([[1.0, 0.0, 2.0]]), bent)
    assert u2[0] == pytest.approx(960 + 1000 * 0.5 * (1 - 0.1 * 0.25))


def test_known_hole_depth_is_recovered():
    pts = road(hole_m=0.05, noise_m=0.003)
    u, v, box = hole_box(pts)
    row = card.measure_box(pts, u, v, box)
    assert row["usable"]
    assert row["depth_mm"] == pytest.approx(52, abs=6)
    assert row["noise_mm"] < 6


def test_raised_box_gives_negative_height():
    pts = road(hole_m=-0.05)
    u, v, box = hole_box(pts)
    assert card.measure_box(pts, u, v, box)["median_below_mm"] < -30


def test_too_few_points_is_not_usable_and_does_not_divide_by_zero():
    pts = road()
    u, v, _ = hole_box(pts)
    row = card.measure_box(pts, u, v, (0.0, 0.0, 1.0, 1.0))
    assert row["box_pts"] == 0 and not row["usable"]
    with pytest.raises(ValueError):
        card.fit_road_plane(pts[:2])


def test_spaced_frames():
    assert card.spaced([1_000_000, 0, 100_000, 500_000, 900_000], 0.5) == [0, 500_000, 1_000_000]
    assert card.spaced([], 0.5) == []


def test_pose_at_and_pose_matrix():
    times = np.array([0.0, 10.0])
    poses = np.array([[0, 0, 0, 1, 0, 0, 0], [10, 0, 0, 1, 0, 0, 0]], float)
    assert card.pose_at(times, poses, 5.0)[0] == 5.0
    assert card.pose_at(times, poses, -1.0)[0] == 0.0
    assert card.pose_at(times, poses, 99.0)[0] == 10.0
    turn = card.pose_matrix([1, 2, 3, np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    assert np.allclose(turn @ [1, 0, 0, 1], [1, 3, 3, 1])


def test_spots_merge_within_radius():
    assert card.assign_spots([[0, 0], [0.5, 0], [3, 0], [3, 0.9]], 1.0) == [0, 0, 1, 1]


def test_frames_without_depth_are_left_out():
    labels = {"cam_1_100.txt": 40, "cam_1_200.txt": 40, "cam_1_300.txt": 0, "cam_0_100.txt": 40}
    assert card.split_by_depth(labels, {"cam_1_200.npz", "cam_1_300.npz"}) == ([200], 1)
    assert card.split_by_depth({}, set()) == ([], 0)


def kerb_road(height_m, edge_m):
    """Road with no hole, with a pavement height_m higher where x < edge_m."""
    pts = road(hole_m=0.0, noise_m=0.003)
    pts[pts[:, 0] < edge_m, 1] -= height_m
    return pts


@pytest.mark.parametrize("edge_m", [-0.4, -0.3, -0.15, 0.0, 0.15])
def test_kerb_beside_box_shows_a_large_step(edge_m):
    pts = kerb_road(0.04, edge_m)
    u, v, box = hole_box(pts)
    row = card.measure_box(pts, u, v, box)
    assert row["usable"]                           # passes every filter
    assert row["depth_mm"] > 12                    # and reads as a hole that is not there
    assert row["step_mm"] > card.STEP_FLAG_MM      # but the recorded step shows it


def test_one_flat_surface_is_kept_even_when_tilted():
    pts = road(hole_m=0.05, noise_m=0.003)
    u0, v0, box0 = hole_box(pts)
    flat = card.measure_box(pts, u0, v0, box0)
    assert flat["usable"] and flat["step_mm"] < 5
    tilted = pts.copy()
    tilted[:, 1] += 0.04 * tilted[:, 0]            # 4 % crossfall
    u, v, box = hole_box(tilted)
    row = card.measure_box(tilted, u, v, box)
    assert row["usable"] and row["step_mm"] < 5


def test_surface_step_is_highest_minus_lowest_cell_and_skips_thin_ones():
    u = np.array([-0.5] * 20 + [1.7] * 20 + [0.5] * 5)
    v = np.array([0.5] * 40 + [1.7] * 5)
    below = np.array([0.001] * 20 + [-0.030] * 20 + [0.5] * 5)   # last 5: too few to judge
    assert card.surface_step(u, v, below, (0.0, 0.0, 1.0, 1.0)) == pytest.approx(0.031)
    assert np.isnan(card.surface_step(u[-5:], v[-5:], below[-5:], (0.0, 0.0, 1.0, 1.0)))


def test_spot_table():
    table = pd.DataFrame({"spot": [0, 0, 1, -1], "depth_mm": [10.0, 30.0, 25.0, 90.0],
                          "noise_mm": [4.0, 6.0, 5.0, 5.0]})
    every = table.depth_mm > 0
    assert card.spot_table(table, every).depth_mm.tolist() == [20.0, 25.0]
    assert len(card.spot_table(table, table.depth_mm > 100)) == 0


def test_review_rows_one_box_per_deep_spot_nearest_its_median():
    table = pd.DataFrame({"spot": [0, 0, 0, 1, 2, 3, -1],
                          "depth_mm": [22.0, 40.0, 30.0, 26.0, 15.0, 60.0, 90.0],
                          "usable": [True, True, True, True, True, False, True],
                          "timestamp_us": [1, 2, 3, 4, 5, 6, 7]})
    got = card.review_rows(table)
    assert got.spot.tolist() == [0, 1]             # spot 2 too shallow, 3 not usable, -1 no spot
    assert got.depth_mm.tolist() == [30.0, 26.0]
    assert got.spot_depth_mm.tolist() == [30.0, 26.0]
    assert len(card.review_rows(table[table.spot == 2])) == 0


@pytest.mark.parametrize("box", [(900, 700, 1000, 740), (0, 1180, 60, 1200), (1800, 0, 1920, 400),
                                 (10, 10, 1900, 1190)])
def test_crop_window_stays_inside_the_image(box):
    left, top, right, bottom = card.crop_window(box, 1920, 1200)
    assert 0 <= left < right <= 1920 and 0 <= top < bottom <= 1200
    assert (right - left) / (bottom - top) == pytest.approx(1.5, abs=0.02)


def test_probe_heights_use_usable_boxes_of_one_class():
    rows = [{"cls": 1, "median_below_mm": -40.0, "usable": True},
            {"cls": 1, "median_below_mm": -90.0, "usable": False},
            {"cls": 0, "median_below_mm": 30.0, "usable": True}]
    assert card.probe_heights(rows, 1) == [-40.0]
    assert card.probe_heights(rows, 0) == [30.0]


@pytest.mark.parametrize("seed", range(5))
def test_rim_of_a_hole_wider_than_its_label_is_not_a_step(seed):
    pts = road(hole_m=0.06, noise_m=0.003, seed=seed)
    u, v, (x1, y1, x2, y2) = hole_box(pts)
    dx, dy = (x2 - x1) / 12, (y2 - y1) / 12      # hole reaches 10 % of the label past each side
    row = card.measure_box(pts, u, v, (x1 + dx, y1 + dy, x2 - dx, y2 - dy))
    assert row["step_mm"] < card.STEP_FLAG_MM and row["usable"]

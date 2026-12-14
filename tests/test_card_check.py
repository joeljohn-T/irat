"""Checks for the formulas in scripts/kaggle/07_card_check.py (made-up data only)."""
import importlib.util
from pathlib import Path

import numpy as np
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

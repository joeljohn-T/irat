"""Phase 3 fusion: script 10 (data check). Vertical acceleration, phone turn, windows, path share, route groups."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location("fc10", SCRIPTS / "10_fusion_data_check.py")
f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)


def test_session_file_99_comes_from_isolated_zip(tmp_path):
    assert f.session_file(101, tmp_path / "c", tmp_path / "i") == tmp_path / "c" / "101.csv"
    p = f.session_file(99, tmp_path / "c", tmp_path / "i")
    assert p == tmp_path / "i" / "99-isolated-anomalies" / "99_combined_with_annotations_and_gis.csv"


def test_vertical_acc_projects_on_gravity():
    acc = [[0, 0, 2.0], [3.0, 0, 0], [1.0, 1.0, 0]]
    grav = [[0, 0, 9.81], [0, 0, 9.81], [9.81, 0, 0]]
    assert np.allclose(f.vertical_acc(acc, grav), [2.0, 0.0, 1.0])


def test_vertical_acc_gravity_length_does_not_matter():
    acc = [[1.0, 2.0, 3.0]]
    assert np.allclose(f.vertical_acc(acc, [[0, 0, 9.81]]), f.vertical_acc(acc, [[0, 0, 5.0]]))


def test_vertical_acc_no_division_by_zero():
    out = f.vertical_acc([[1, 1, 1], [1, 1, 1], [1, 1, 1]], [[0, 0, 0], [0, 0, 0.5], [np.nan, 0, 9.8]])
    assert np.isnan(out).all()


def test_max_turn_zero_when_phone_still():
    t = np.arange(0, 30, 0.01)
    g = np.tile([0.0, 9.81, 0.0], (len(t), 1))
    assert f.max_turn_deg(t, g) == pytest.approx(0.0, abs=1e-6)


def test_max_turn_finds_a_turned_block():
    t = np.arange(0, 20, 0.01)                       # two 10 s blocks
    g = np.where((t < 10)[:, None], [0.0, 0.0, 9.81], [9.81, 0.0, 0.0])
    assert f.max_turn_deg(t, g) == pytest.approx(45.0, abs=0.01)


def test_max_turn_empty_is_nan():
    assert np.isnan(f.max_turn_deg([], np.empty((0, 3))))


def test_window_starts_fit_inside():
    assert np.allclose(f.window_starts(0.0, 6.0, 2.0), [0, 2, 4])
    assert np.allclose(f.window_starts(0.09, 5.0, 2.0), [0.09, 2.09])      # partial last window dropped
    assert len(f.window_starts(0.0, 1.5, 2.0)) == 0
    assert len(f.window_starts(np.nan, 5.0, 2.0)) == 0
    with pytest.raises(ValueError):
        f.window_starts(0, 10, 0)


def test_windows_hit_overlap_rules():
    starts = np.array([0.0, 2.0, 4.0, 6.0])
    # event touching a window's start counts; one ending exactly where a window ends ([s, s+2)) does not reach the next
    assert f.windows_hit(starts, 2.0, [(2.0, 2.0)]).tolist() == [False, True, False, False]
    assert f.windows_hit(starts, 2.0, [(1.9, 4.0)]).tolist() == [True, True, True, False]
    assert f.windows_hit(starts, 2.0, [(0.5, 1.0), (6.5, 7.0)]).tolist() == [True, False, False, True]
    assert f.windows_hit(starts, 2.0, []).tolist() == [False] * 4


def test_path_points_one_per_second_and_drops_missing():
    t = np.arange(0, 3, 0.01)
    lat = np.full(len(t), 24.4)
    lat[0] = np.nan
    pts = f.path_points(t, lat, np.full(len(t), 88.6))
    assert pts.shape == (3, 2)
    assert f.path_points([], [], []).shape == (0, 2)


def test_path_km_one_milli_degree_of_latitude():
    pts = np.array([[24.400, 88.6], [24.401, 88.6]])
    assert f.path_km(pts) == pytest.approx(0.1112, abs=0.0005)
    assert f.path_km(pts[:1]) == 0.0


def test_near_share():
    a = np.array([[24.4000, 88.6], [24.4010, 88.6]])
    b = np.array([[24.4001, 88.6]])                            # about 11 m from the first point of a
    assert f.near_share(a, b, 25.0) == pytest.approx(0.5)
    assert f.near_share(a, a, 1.0) == pytest.approx(1.0)
    assert f.near_share(a, np.empty((0, 2)), 25.0) == 0.0
    assert f.near_share(np.empty((0, 2)), a, 25.0) == 0.0


def test_shared_share_uses_shorter_path():
    long_ = np.column_stack([24.40 + 0.001 * np.arange(10), np.full(10, 88.6)])
    short = long_[:2]
    assert f.shared_share(long_, short, 25.0) == pytest.approx(1.0)     # all of the short path is on the long one
    assert f.shared_share(short, long_, 25.0) == pytest.approx(1.0)


def test_route_groups_chain_and_threshold():
    pairs = {(1, 2): 0.5, (2, 3): 0.31, (3, 4): 0.29, (4, 5): 0.0}
    g = f.route_groups([1, 2, 3, 4, 5], pairs, 0.30)
    assert g[1] == g[2] == g[3]
    assert len({g[1], g[4], g[5]}) == 3
    assert f.route_groups([7, 5], {}, 0.3) == {5: 1, 7: 2}

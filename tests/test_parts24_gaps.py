import importlib.util
import io
import sys
import tokenize
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box as rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import dash as D
from irat import wards as W


def load(name, *parts):
    spec = importlib.util.spec_from_file_location(name, ROOT.joinpath("scripts", *parts))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


card = load("gaps24_07", "kaggle", "07_card_check.py")
grades = load("gaps24_09", "09_severity_grades.py")
fusion = load("gaps24_13", "13_fusion_scores.py")
align = load("gaps24_14", "kaggle", "14_pvs_alignment_all.py")
bumps = load("gaps24_15", "kaggle", "15_pvs_imu_test.py")

CAM = dict(fx=1000.0, fy=1000.0, cx=960.0, cy=600.0, image_width=1920, image_height=1200, dist_coeffs=[0.0] * 5)
STILL = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]


def road_with_holes(holes, noise_m=0.0):
    x, z = (a.ravel() for a in np.meshgrid(np.arange(-2, 2, 0.04), np.arange(6, 10.5, 0.04)))
    y = 1.5 + np.random.default_rng(0).normal(0, noise_m, len(x))
    masks = [(np.abs(x - centre) < 0.3) & (np.abs(z - 8) < 0.3) for centre, _ in holes]
    for mask, (_, depth) in zip(masks, holes):
        y[mask] += depth
    pts = np.column_stack([x, y, z])
    u, v = card.project(pts, CAM)
    return pts, u, v, [(u[m].min(), v[m].min(), u[m].max(), v[m].max()) for m in masks]


def measure_saved_frame(monkeypatch, tmp_path, pts, boxes, ts=0, cam=CAM, times=(0.0, 1.0), poses=(STILL, STILL)):
    path = tmp_path / "frame.npz"
    np.savez(path, pts_cam=pts)
    monkeypatch.setattr(card, "fetch", lambda *args, **kwargs: str(path))
    info = dict(cam=cam, cam_to_rig=np.eye(4), times=np.array(times, float), poses=np.array(poses, float))
    return card.measure_frame("repo", "root/drive", ts, [(0, *b) for b in boxes], info, "token")[0]


def test_07_points_in_another_box_are_left_out_of_the_road_plane(monkeypatch, tmp_path):
    pts, u, v, boxes = road_with_holes([(0.0, 0.05), (0.8, 0.10)])
    first, second = boxes
    around = card.inside(u, v, card.grow(first, card.RING_FRAC)) & ~card.inside(u, v, first)
    shared = around & card.inside(u, v, second)
    assert shared.sum() > 0
    row = measure_saved_frame(monkeypatch, tmp_path, pts, boxes)[0]
    assert row["ring_pts"] == around.sum() - shared.sum()


@pytest.mark.parametrize("noise_m,usable", [(0.003, True), (0.030, False)])
def test_07_a_box_on_a_noisy_road_is_not_usable(noise_m, usable):
    pts, u, v, boxes = road_with_holes([(0.0, 0.05)], noise_m)
    row = card.measure_box(pts, u, v, boxes[0])
    assert row["range_m"] <= card.MAX_RANGE_M and row["box_pts"] >= card.MIN_BOX_PTS and row["ring_pts"] >= card.MIN_RING_PTS
    assert (row["noise_mm"] <= card.MAX_ROAD_NOISE_MM) == usable
    assert row["usable"] == usable


def turn(degrees, axis):
    half = np.radians(degrees) / 2
    return np.array([np.cos(half), *(np.sin(half) * np.asarray(axis, float))])


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_07_the_pose_between_two_times_does_not_depend_on_the_quaternion_sign(sign):
    poses = np.array([[0, 0, 0, *turn(20, (0, 0, 1))], [0, 0, 0, *(sign * turn(60, (0, 0, 1)))]])
    middle = card.quat_matrix(card.pose_at(np.array([0.0, 10.0]), poses, 5.0)[3:])
    c, s = np.cos(np.radians(40)), np.sin(np.radians(40))
    assert np.allclose(middle, [[c, -s, 0], [s, c, 0], [0, 0, 1]])


@pytest.mark.parametrize("axis,start,end", [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1), (1, 0, 0)), ((0, 0, 1), (1, 0, 0), (0, 1, 0))])
def test_07_a_quarter_turn_goes_the_right_way_round_every_axis(axis, start, end):
    matrix = card.quat_matrix(turn(90, axis))
    assert np.allclose(matrix @ start, end) and np.allclose(matrix @ end, -np.array(start))


def test_07_a_third_of_a_turn_round_the_diagonal_swaps_the_axes_in_order():
    assert np.allclose(card.quat_matrix([0.5, 0.5, 0.5, 0.5]), [[0, 0, 1], [1, 0, 0], [0, 1, 0]])


@pytest.mark.parametrize("offset_us", [0, 200_000, -200_000])
def test_07_the_camera_time_offset_moves_the_ground_position(monkeypatch, tmp_path, offset_us):
    pts, u, v, boxes = road_with_holes([(0.0, 0.05)])
    ahead = [10.0, *STILL[1:]]
    row = measure_saved_frame(monkeypatch, tmp_path, pts, boxes, 500_000, dict(CAM, timestamp_offset=offset_us), (0, 1_000_000), (STILL, ahead))[0]
    in_box = np.median(pts[card.inside(u, v, boxes[0]), 0])
    assert row["world_x"] == pytest.approx(in_box + 10 * (500_000 + offset_us) / 1e6)
    assert row["timestamp_us"] == 500_000


def test_09_size_and_depth_are_graded_with_their_own_limits():
    t = grades.add_grades(pd.DataFrame(dict(depth_mm=[22.0, 60.0, 40.0], width_mm=[150.0, 300.0, 600.0])))
    assert t["grade_size_astm"].tolist() == ["Low", "Medium", "High"]
    assert t["grade_depth_fhwa"].tolist() == ["Low", "High", "Medium"]
    assert t["grade_depth_arxiv"].tolist() == ["Medium", "High", "Medium"]


def test_09_the_bootstrap_interval_covers_95_percent():
    x = np.random.default_rng(1).normal(10, 2, 400)
    lo, hi = grades.bootstrap_ci(np.mean, x, n=4000)
    error = x.std() / np.sqrt(len(x))
    assert (x.mean() - lo) / error == pytest.approx(1.96, abs=0.12)
    assert (hi - x.mean()) / error == pytest.approx(1.96, abs=0.12)


def sensor_file(path, seconds, base, spikes, pothole):
    t = np.round(np.arange(0, seconds + 0.005, 0.01), 2)
    acc = np.full(len(t), base)
    for at in spikes:
        acc[np.abs(t - at) < 0.015] += 5.0
    text = np.where((t >= pothole[0]) & (t <= pothole[1]), "pothole", "none")
    zero = np.zeros(len(t))
    pd.DataFrame(dict(seconds_elapsed=t, accelerometer_x=zero, accelerometer_y=zero, accelerometer_z=acc, gravity_x=zero, gravity_y=zero,
                      gravity_z=np.full(len(t), 9.81), annotation_text=text)).to_csv(path, index=False)
    return path


def test_13_a_steady_push_is_taken_off_the_motion_signal(monkeypatch, tmp_path):
    path = sensor_file(tmp_path / "1.csv", 10, 3.0, [5.0], (4.5, 5.5))
    monkeypatch.setattr(fusion.fc10, "session_file", lambda s: path)
    got = fusion.load_session(1, 2.0, 1.0)
    assert got["label"].tolist() == [False, False, True, False, False]
    assert got["peak"][[0, 1, 3, 4]] == pytest.approx([0.0] * 4, abs=1e-9)
    assert 4.5 < got["peak"][2] < 5.0


def test_13_a_track_counts_in_the_window_where_it_ends(monkeypatch, tmp_path):
    sessions = (1, 2, 3)
    ends = {1: 9.0, 2: 11.0, 3: 13.0}
    paths = {s: sensor_file(tmp_path / f"{s}.csv", 20, 0.0, [ends[s]], (ends[s] - 0.5, ends[s] + 0.5)) for s in sessions}
    tracks = tmp_path / "tracks"
    tracks.mkdir()
    pd.DataFrame([dict(session=s, track=1, t0=ends[s] - 6, t1=ends[s], frames=30, max_score=0.8, mean_score=0.6) for s in sessions]).to_csv(tracks / "tracks_12.csv", index=False)
    pd.DataFrame(dict(session=sessions)).to_csv(tracks / "sessions_12.csv", index=False)
    monkeypatch.setattr(fusion.fc10, "session_file", lambda s: paths[s])
    monkeypatch.setattr(fusion, "TRACKS_DIR", tracks)
    monkeypatch.setattr(fusion, "CHECK10", tmp_path / "none.csv")
    monkeypatch.setattr(fusion, "OUT", tmp_path / "out")
    monkeypatch.setattr(fusion.config, "FUSION_SESSIONS", sessions)
    monkeypatch.setattr(fusion.config, "FUSION_NO_VIDEO", ())
    fusion.main()
    saved = pd.read_csv(tmp_path / "out" / "predictions_13.csv")
    seen = saved[saved["camera_score"] > 0]
    assert dict(zip(seen["session"], seen["start"])) == {s: ends[s] - 1 for s in sessions} and len(seen) == 3
    assert (saved["call_camera"] == saved["label"]).all()


def test_14_picture_movement_is_timed_between_its_two_frames(monkeypatch, tmp_path):
    drive, shift, lead, step = 1, 0.44, 5.0, 0.1
    start = align.epoch(align.VIDEO_TIMES[drive][0])
    ts = np.arange(-lead, 385, 0.01)
    rng = np.random.default_rng(3)
    waves = [(rng.uniform(0.05, 0.4), rng.uniform(0, 2 * np.pi)) for _ in range(40)]
    turning = lambda t: sum(np.sin(2 * np.pi * f * t + p) for f, p in waves)
    still = {g: rng.normal(0, 1, len(ts)) for g in align.GYRO[1:]}
    pd.DataFrame({"timestamp": start + ts, "speed": 10.0, align.GYRO[0]: turning(ts), **still}).to_csv(tmp_path / "dataset_gps_mpu_left.csv", index=False)
    (tmp_path / "video_environment.mp4").write_bytes(b"0")
    stamp = np.arange(0, 375, step)
    moved = turning(stamp - step / 2 + shift)
    monkeypatch.setattr(align, "OUT", str(tmp_path))
    monkeypatch.setattr(align, "find_drive", lambda d: str(tmp_path))
    monkeypatch.setattr(align, "read_video", lambda path: (1 / step, stamp, moved))
    monkeypatch.setattr(align, "save_clock_sheet", lambda path, d: 0)
    row = align.run_drive(drive)
    assert row["axis"] == align.GYRO[0] and row["status"] == "PASS fixed shift"
    assert row["shift_s"] == pytest.approx(shift, abs=0.02)
    assert row["first_row_to_video_s"] == pytest.approx(lead + shift, abs=0.02)


def test_15_a_road_that_is_bad_on_one_side_is_bad(monkeypatch, tmp_path):
    folder = tmp_path / "PVS 1"
    folder.mkdir()
    n, part = 800, np.repeat(np.arange(4), 200)
    left, right = np.isin(part, [0, 2]), np.isin(part, [1, 2])
    zero = np.zeros(n, int)
    pd.DataFrame(dict(good_road_left=(~left).astype(int), regular_road_left=zero, bad_road_left=left.astype(int),
                      good_road_right=(~right).astype(int), regular_road_right=zero, bad_road_right=right.astype(int),
                      asphalt_road=zero + 1, cobblestone_road=zero, dirt_road=zero, speed_bump_asphalt=zero)).to_csv(folder / "dataset_labels.csv", index=False)
    pd.DataFrame(dict(timestamp=1000 + np.arange(n) * 0.01, speed=10.0, **dict(zip(bumps.ACC, (0.1, 0.1, 9.8))))).to_csv(folder / "dataset_gps_mpu_left.csv", index=False)
    monkeypatch.setattr(bumps, "INPUT_ROOT", str(tmp_path))
    problems = []
    windows, info = bumps.load_drive(1, problems)
    assert not problems and info["bad_rows"] == 600
    assert windows["frac_bad"].tolist() == [1.0, 1.0, 1.0, 0.0]


def test_wards_the_sc_st_share_counts_both_groups(monkeypatch, tmp_path):
    path = tmp_path / "wards.geojson"
    shapes = [rectangle(77.50, 12.90, 77.51, 12.91), rectangle(77.51, 12.90, 77.52, 12.91)]
    gpd.GeoDataFrame(dict(WARD_NO=["2", "1"], WARD_NAME=["B", "A"], POP_TOTAL=[1000, 2000], TOT_HH=[250, 500], POP_SC=[100, 300], POP_ST=[50, 20],
                          POP_LIT=[800, 1500], POP_WORK=[400, 900]), geometry=shapes, crs=4326).to_file(path, driver="GeoJSON")
    monkeypatch.setattr(W.C, "WARD_MAP", path)
    got = W.load_wards()
    assert got["ward_no"].tolist() == [1, 2]
    assert got["sc_st_share"].tolist() == pytest.approx([0.16, 0.15])


def test_wards_road_spending_adds_both_columns(monkeypatch, tmp_path):
    path = tmp_path / "orders.csv"
    pd.DataFrame({"Ward No": ["1", "2", "3", "Total"], "Roads and Infrastructure": ["1,000", "500", None, "1,500"],
                  "Roads and Drains": ["20", None, "3,000", "3,020"], "Parks": ["7", "7", "7", "21"]}).to_csv(path, index=False)
    monkeypatch.setattr(W.C, "WORK_ORDERS", path)
    assert W.load_road_spending().to_dict() == {1: 1020, 2: 500, 3: 3000}


def test_wards_rejected_potholes_are_not_counted_as_accepted(monkeypatch):
    wards = pd.DataFrame(dict(ward_no=[1, 2], population=[1000, 2000], geometry=[None, None]))
    complaints = pd.DataFrame(dict(date=pd.to_datetime(["2022-05-01", "2021-05-01"]), ward_no=[1, 2], citizen=[True, True]))
    logged = pd.DataFrame(dict(ward_no=[1, 1, 1, 2, 2], Status=["Rejected", "Closed", "Open", "Rejected", "Rejected"], Type_of_Wo=["Pothole"] * 5,
                               Area__in_s=[1.0] * 5, Total_Esti=[10.0] * 5, Ward_Name=["A(1)"] * 3 + ["B(2)"] * 2))
    monkeypatch.setattr(W, "load_wards", lambda: wards)
    monkeypatch.setattr(W, "load_complaints", lambda: complaints)
    monkeypatch.setattr(W, "load_logged_potholes", lambda w: logged)
    monkeypatch.setattr(W, "load_road_spending", lambda: pd.Series([100, 200], index=[1, 2]))
    t = W.build_ward_table()[0].set_index("ward_no")
    assert t["logged_2022"].tolist() == [3, 2]
    assert t["logged_2022_not_rejected"].tolist() == [2, 0]


def test_dash_the_fairness_table_keeps_lowest_and_highest_apart():
    rows = [dict(placement=p, test="T1 F0 minus C0", fixed_share=0.5, method=m, count=c, est=0.2 + k / 100, lo=0.1 + k / 100, hi=0.3 + k / 100, verdict="FIXES")
            for k, (p, m, c) in enumerate((p, m, c) for p in ("P1", "P2") for m in D.RERUN_METHODS for c in (D.RERUN_COUNT, "known_strict"))]
    tests = pd.DataFrame(rows)
    for placement in ("P1", "P2"):
        saved = tests[(tests["placement"] == placement) & (tests["count"] == D.RERUN_COUNT)]
        shown = D.rerun_steady(tests, placement)
        assert shown["Method"].tolist() == list(D.RERUN_METHODS.values())
        for name, column in (("Lowest likely", "lo"), ("Change", "est"), ("Highest likely", "hi")):
            assert shown[name].tolist() == saved[column].tolist()


def test_no_comments_or_docstrings():
    text = Path(__file__).read_text(encoding="utf-8")
    assert not [t for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type == tokenize.COMMENT]

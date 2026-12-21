import ast
import importlib.util
import io
import shutil
import subprocess
import sys
import tokenize
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from irat import config as C
from irat import demo as D

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "42_pvs_demo_files.py"
spec = importlib.util.spec_from_file_location("demo42", SCRIPT)
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)


def labels_frame(rows):
    cols = ["paved_road", "unpaved_road", "dirt_road", "cobblestone_road", "asphalt_road", "no_speed_bump", "speed_bump_asphalt",
            "speed_bump_cobblestone", "good_road_left", "regular_road_left", "bad_road_left", "good_road_right", "regular_road_right", "bad_road_right"]
    base = dict.fromkeys(cols, 0)
    out = []
    for r in rows:
        d = dict(base)
        d.update(r)
        out.append(d)
    return pd.DataFrame(out, columns=cols)


ASPHALT = dict(paved_road=1, asphalt_road=1, no_speed_bump=1, good_road_left=1)
DIRT = dict(unpaved_road=1, dirt_road=1, no_speed_bump=1, bad_road_left=1)
COBBLE = dict(paved_road=1, cobblestone_road=1, no_speed_bump=1, regular_road_left=1)


def test_extract_member_writes_once_and_skips_when_same_size(tmp_path):
    z = tmp_path / "a.csv.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("a.csv", "x,y\n1,2\n")
    dest, new = D.extract_member(z, "a.csv", tmp_path / "out" / "a.csv")
    assert new and dest.read_text() == "x,y\n1,2\n"
    dest2, new2 = D.extract_member(z, "a.csv", tmp_path / "out" / "a.csv")
    assert not new2
    assert not list((tmp_path / "out").glob("*.part"))


def test_labels_decode_surface_quality_and_bump():
    lab = labels_frame([ASPHALT, DIRT, COBBLE, dict(ASPHALT, no_speed_bump=0, speed_bump_asphalt=1), dict(COBBLE, no_speed_bump=0, speed_bump_cobblestone=1)])
    d, flags, counts = D.decode_labels(lab)
    assert d["surface"].tolist() == ["asphalt", "dirt", "cobblestone", "asphalt", "cobblestone"]
    assert d["quality"].tolist() == ["good", "bad", "regular", "good", "regular"]
    assert d["bump"].tolist() == ["none", "none", "none", "asphalt", "cobblestone"]
    assert all(flags.values()) and counts["bump_and_none_rows"] == 0


def test_a_row_with_no_bump_and_a_bump_counts_as_a_bump_and_is_reported():
    lab = labels_frame([ASPHALT, dict(ASPHALT, speed_bump_asphalt=1)])
    d, flags, counts = D.decode_labels(lab)
    assert d["bump"].tolist() == ["none", "asphalt"]
    assert counts["bump_and_none_rows"] == 1 and flags["bump_or_none_in_every_row"] and flags["bump_one_type_at_most"]


def test_label_flags_catch_a_row_with_two_surfaces_two_bump_types_or_no_bump_flag():
    _, f1, _ = D.decode_labels(labels_frame([dict(ASPHALT, dirt_road=1, unpaved_road=1)]))
    assert not f1["surface_one_per_row"]
    _, f2, _ = D.decode_labels(labels_frame([dict(ASPHALT, no_speed_bump=0, speed_bump_asphalt=1, speed_bump_cobblestone=1)]))
    assert not f2["bump_one_type_at_most"]
    _, f3, _ = D.decode_labels(labels_frame([dict(ASPHALT, no_speed_bump=0)]))
    assert not f3["bump_or_none_in_every_row"]
    _, f4, _ = D.decode_labels(labels_frame([dict(ASPHALT, paved_road=0)]))
    assert not f4["paved_consistent"]


def test_gps_fixes_keep_first_row_of_each_fix_and_count_from_the_first_row():
    gps = pd.DataFrame({"timestamp": [100.0, 100.01, 100.82, 101.0, 101.01], "timestamp_gps": [99.5, 99.5, 100.5, 101.5, 101.5],
                        "latitude": [1.0, 1.0, 2.0, 3.0, 3.0], "longitude": [5.0, 5.0, 6.0, 7.0, 7.0], "speed": [0.0] * 5})
    f, t0 = D.gps_fixes(gps)
    assert t0 == 100.0 and f["fix_s"].round(6).tolist() == [-0.5, 0.5, 1.5] and f["row"].tolist() == [0, 2, 3]


def test_interpolation_exact_at_fixes_linear_between_and_nan_outside():
    t = np.array([-1.0, 0.0, 0.5, 1.0, 2.0, 2.5])
    lat, lon, inside, gap, ok = D.interpolate_track([0.0, 1.0, 2.0], [10.0, 20.0, 40.0], [0.0, 1.0, 2.0], t, 2.0)
    assert np.allclose(lat[1:5], [10.0, 15.0, 20.0, 40.0]) and np.isnan(lat[0]) and np.isnan(lat[5])
    assert inside.tolist() == [False, True, True, True, True, False] and not ok[0] and ok[1:5].all()


def test_interpolation_marks_a_wide_gap_but_still_interpolates():
    lat, lon, inside, gap, ok = D.interpolate_track([0.0, 5.0], [0.0, 10.0], [0.0, 0.0], [2.5], 2.0)
    assert lat[0] == 5.0 and gap[0] == 5.0 and not ok[0] and inside[0]


def test_interpolation_refuses_repeated_times_and_a_single_fix():
    with pytest.raises(ValueError):
        D.interpolate_track([0.0, 1.0, 1.0], [0, 1, 2], [0, 1, 2], [0.5], 2.0)
    with pytest.raises(ValueError):
        D.interpolate_track([0.0], [0], [0], [0.0], 2.0)


def test_frame_table_applies_the_shift_and_marks_frames_outside_the_sensor_time():
    row_s = np.arange(0, 10.0, 0.01)
    lab = pd.DataFrame({"surface": np.where(row_s < 5, "asphalt", "dirt"), "quality": "good", "bump": "none"})
    fixes = pd.DataFrame({"fix_s": [0.0, 5.0, 10.0], "lat": [0.0, 5.0, 10.0], "lon": [0.0, 0.0, 0.0]})
    t = D.frame_table([0.0, 1.0, 4.5, 6.0], 2.0, row_s, np.full(len(row_s), 3.0), fixes, lab, 2.0)
    assert t["sensor_s"].tolist() == [2.0, 3.0, 6.5, 8.0]
    assert np.allclose(t["lat"], [2.0, 3.0, 6.5, 8.0])
    assert t["surface"].tolist() == ["asphalt", "asphalt", "dirt", "dirt"]
    assert t["speed_ms"].tolist() == [3.0] * 4
    neg = D.frame_table([0.0, 1.0, 3.0], -2.0, row_s, np.full(len(row_s), 3.0), fixes, lab, 2.0)
    assert neg["in_span"].tolist() == [False, False, True]
    assert neg["surface"].isna().tolist() == [True, True, False] and neg["surface"].tolist()[2] == "asphalt"
    assert neg["lat"].isna().tolist() == [True, True, False]


def test_frame_table_takes_the_nearest_label_row():
    row_s = np.array([0.0, 1.0, 2.0])
    lab = pd.DataFrame({"surface": ["asphalt", "dirt", "cobblestone"], "quality": "good", "bump": "none"})
    fixes = pd.DataFrame({"fix_s": [0.0, 2.0], "lat": [0.0, 1.0], "lon": [0.0, 0.0]})
    t = D.frame_table([0.4, 0.6, 1.6], 0.0, row_s, np.zeros(3), fixes, lab, 5.0)
    assert t["surface"].tolist() == ["asphalt", "dirt", "cobblestone"]


def test_haversine_and_track_length_with_no_division():
    assert D.haversine_m(0.0, 0.0, 1.0, 0.0) == pytest.approx(111195, rel=1e-3)
    assert D.track_length_km([0.0], [0.0]) == 0.0
    assert D.track_length_km([0.0, 0.0, 1.0], [0.0, 0.0, 0.0]) == pytest.approx(111.195, rel=1e-3)


def test_route_share_same_line_is_one_and_a_parallel_line_100_m_away_is_zero():
    lat = np.linspace(0, 0.01, 50)
    lon = np.zeros(50)
    assert D.route_share(lat, lon, lat, lon, 30.0)[0] == 1.0
    off = D.route_share(lat, lon + 100 / (111195 * np.cos(0)), lat, lon, 30.0)
    assert off[0] == 0.0 and off[1] == pytest.approx(100, rel=0.02)


def test_route_share_counts_a_point_between_two_far_apart_fixes_by_the_line_not_the_fixes():
    lat = np.array([0.0, 0.01])
    lon = np.array([0.0, 0.0])
    assert D.route_share([0.005], [0.0], lat, lon, 30.0)[0] == 1.0


class FakeCap:
    def __init__(self, ms):
        self.ms = list(ms)
        self.i = -1

    def grab(self):
        self.i += 1
        return self.i < len(self.ms)

    def get(self, prop):
        assert prop == 0
        return self.ms[self.i]


def test_frame_times_are_read_in_order_from_the_stored_time_not_from_frame_number():
    ms = [0, 40, 80, 480, 520]
    t = D.read_frame_times(FakeCap(ms), 0)
    assert t.tolist() == [0.0, 0.04, 0.08, 0.48, 0.52]
    assert D.read_frame_times(FakeCap(ms), 0, limit=2).tolist() == [0.0, 0.04]


def test_no_seeking_in_the_code():
    for p in (ROOT / "irat" / "demo.py", SCRIPT):
        text = p.read_text()
        assert ".set(" not in text and "CAP_PROP_POS_FRAMES" not in text


def test_compare_frame_times_handles_missing_and_different_lengths():
    a = np.array([0.0, 0.04, 0.5])
    assert D.compare_frame_times(a, None, 0.001) is None
    assert D.compare_frame_times(a, a[:2], 0.001) is None
    dev, off = D.compare_frame_times(a, a + 0.1, 0.001)
    assert dev == pytest.approx(0, abs=1e-12) and off == pytest.approx(0.1)
    dev2, _ = D.compare_frame_times(a, a + np.array([0.1, 0.1, 0.12]), 0.001)
    assert dev2 == pytest.approx(0.02)


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe")
def test_variable_frame_rate_video_gives_the_stored_times_and_matches_ffprobe(tmp_path):
    cv2 = pytest.importorskip("cv2")
    out = tmp_path / "vfr.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=25:duration=4", "-vf", "setpts='(N/25+0.05*floor(N/7))/TB'",
           "-fps_mode", "vfr", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)]
    if subprocess.run(cmd, capture_output=True).returncode != 0:
        pytest.skip("ffmpeg could not write the test video")
    cap = cv2.VideoCapture(str(out))
    t = D.read_frame_times(cap, cv2.CAP_PROP_POS_MSEC)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert len(t) == n == 100
    assert (np.diff(t) > 0).all() and np.diff(t).max() > 0.07
    assert abs(t[-1] - 100 / 25) > 0.1
    dev, _ = D.compare_frame_times(t, D.ffprobe_frame_times(out), 0.001)
    assert dev < 0.001


def test_speed_ratio_is_one_for_a_steady_track_and_nan_for_a_parked_car():
    lat = np.arange(10) * 10.0 / 111195
    fixes = pd.DataFrame({"fix_s": np.arange(10.0), "lat": lat, "lon": np.zeros(10)})
    assert D.speed_ratio(fixes, np.full(10, 10.0)) == pytest.approx(1.0, abs=0.01)
    assert np.isnan(D.speed_ratio(fixes, np.zeros(10)))
    assert D.speed_ratio(fixes.assign(lat=0.0), np.full(10, 10.0)) == 0.0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_packet_times_fall_back_to_pyav_without_ffprobe(tmp_path, monkeypatch):
    av = pytest.importorskip("av")
    out = tmp_path / "v.mp4"
    cv2 = pytest.importorskip("cv2")
    w = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 100, (64, 36))
    rng = np.random.default_rng(0)
    for _ in range(50):
        w.write((rng.random((36, 64, 3)) * 255).astype(np.uint8))
    w.release()
    monkeypatch.setattr(D.shutil, "which", lambda name: None)
    t = D.ffprobe_frame_times(out)
    assert len(t) == 50
    assert np.allclose(np.diff(t), 0.01, atol=1e-6)


def test_span_edges_counts_frames_without_a_position_at_each_end_and_inside():
    assert D.span_edges([False, False, True, True, False]) == (2, 1, 0)
    assert D.span_edges([True, False, True]) == (0, 0, 1)
    assert D.span_edges([True, True]) == (0, 0, 0)
    assert D.span_edges([False, False]) == (2, 0, 0)


def test_config_holds_the_settled_pvs_values():
    assert C.PVS_SHIFT_S == {3: 65.26, 6: 9.81, 9: 7.65}
    assert C.DEMO_DRIVE == 3 and C.DEMO_EXTRA_DRIVES == (6, 9)
    assert C.PVS_SENSOR_STEP_S == 0.01
    assert C.DEMO_OUTSIDE_GPS_MAX_S == 10.0


def synthetic_drive(root, drive, n=2000, bump_conflict=False):
    ts = 1000.0 + np.arange(n) * 0.01
    sec = np.floor(ts - ts[0]).astype(int)
    lat_fix = sec * 10.0 / 111195
    df = pd.DataFrame({"timestamp": ts, "timestamp_gps": 1000.0 + sec, "latitude": lat_fix, "longitude": 0.0, "speed": 10.0})
    lab = labels_frame([ASPHALT if i < n // 2 else DIRT for i in range(n)])
    if bump_conflict:
        lab.loc[5, "speed_bump_asphalt"] = 1
    d = Path(root) / f"drive {drive}"
    d.mkdir(parents=True)
    for name, frame in (("dataset_gps_mpu_left.csv", df), ("dataset_labels.csv", lab)):
        with zipfile.ZipFile(d / (name + ".zip"), "w") as z:
            z.writestr(name, frame.to_csv(index=False))


def test_script_runs_end_to_end_without_the_video_and_writes_its_files(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "pvs"
    for d in (3, 6, 9):
        synthetic_drive(raw, d, bump_conflict=(d == 9))
    monkeypatch.setattr(C, "PVS_RAW", raw)
    monkeypatch.setattr(C, "PVS_DRIVE_LENGTH_S", {3: 19.99, 6: 19.99, 9: 19.99})
    monkeypatch.setattr(s, "OUT", tmp_path / "demo")
    monkeypatch.setattr(s, "RES", tmp_path / "res")
    monkeypatch.setattr(s, "problems", [])
    monkeypatch.setattr(sys, "argv", ["42", "--skip-video"])
    s.main()
    text = capsys.readouterr().out
    assert "ALL CHECKS PASSED" in text and "PROBLEMS: none" in text and "NOTE" in text
    for d in (3, 6, 9):
        t = pd.read_csv(tmp_path / "demo" / f"pvs{d}_track.csv.gz")
        assert len(t) == 20 and t["surface"].iloc[0] == "asphalt" and t["surface"].iloc[-1] == "dirt"
    summ = pd.read_json(tmp_path / "res" / "summary_42.json", typ="series")
    assert summ["drives"]["9"]["label_rows_bump_and_none"] == 1
    files = pd.read_csv(tmp_path / "res" / "files_42.csv")
    assert len(files) == 6 and files["sha256"].str.len().eq(64).all()


def test_script_reports_a_problem_when_a_drive_has_the_wrong_length(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "pvs"
    for d in (3, 6, 9):
        synthetic_drive(raw, d)
    monkeypatch.setattr(C, "PVS_RAW", raw)
    monkeypatch.setattr(C, "PVS_DRIVE_LENGTH_S", {3: 100.0, 6: 19.99, 9: 19.99})
    monkeypatch.setattr(s, "OUT", tmp_path / "demo")
    monkeypatch.setattr(s, "RES", tmp_path / "res")
    monkeypatch.setattr(s, "problems", [])
    monkeypatch.setattr(sys, "argv", ["42", "--skip-video"])
    s.main()
    text = capsys.readouterr().out
    assert "RESULT: look at the PROBLEM lines" in text and "PROBLEM  drive 3: length" in text


def test_script_stops_with_a_clear_message_when_a_file_is_missing(tmp_path, monkeypatch):
    raw = tmp_path / "pvs"
    for d in (3, 6):
        synthetic_drive(raw, d)
    monkeypatch.setattr(C, "PVS_RAW", raw)
    monkeypatch.setattr(s, "OUT", tmp_path / "demo")
    monkeypatch.setattr(s, "RES", tmp_path / "res")
    monkeypatch.setattr(sys, "argv", ["42", "--skip-video"])
    with pytest.raises(SystemExit) as e:
        s.main()
    assert "Missing files for drive 9" in str(e.value)


class FakeCapFrames(FakeCap):
    def retrieve(self):
        return True, np.full((2, 2, 3), self.i, dtype=np.uint8)


def test_times_and_the_wanted_frames_are_read_in_one_pass_in_order():
    cap = FakeCapFrames([0, 40, 80, 120, 160])
    t, frames = D.read_times_and_frames(cap, 0, [1, 3, 99])
    assert t.tolist() == [0.0, 0.04, 0.08, 0.12, 0.16]
    assert sorted(frames) == [1, 3] and frames[3][0, 0, 0] == 3


def test_sample_indices_are_spread_inside_the_video_and_never_repeat():
    assert D.sample_indices(1000, (0.1, 0.5, 0.9)) == [100, 500, 900]
    assert D.sample_indices(3, (0.0, 0.5, 0.99, 1.0)) == [0, 1, 2]
    assert D.sample_indices(0, (0.5,)) == []


def test_white_share_separates_a_plot_page_from_a_road_picture():
    plot = np.full((10, 10, 3), 255, dtype=np.uint8)
    plot[:2] = 0
    road = np.full((10, 10, 3), 90, dtype=np.uint8)
    road[:3] = 250
    assert D.white_share(plot) == pytest.approx(0.8)
    assert D.white_share(road) == pytest.approx(0.3)
    assert D.white_share(np.full((4, 4), 255, dtype=np.uint8)) == 1.0


def test_only_member_wants_exactly_one_matching_file(tmp_path):
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("video_environment.mp4", "x")
        f.writestr("readme.txt", "y")
    assert D.only_member(z, ".mp4") == "video_environment.mp4"
    with pytest.raises(ValueError):
        D.only_member(z, ".avi")
    z2 = tmp_path / "b.zip"
    with zipfile.ZipFile(z2, "w") as f:
        f.writestr("a.mp4", "x")
        f.writestr("b.mp4", "y")
    with pytest.raises(ValueError):
        D.only_member(z2, ".mp4")


def write_video(path, frames, fps=25, size=(160, 90)):
    cv2 = pytest.importorskip("cv2")
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for f in frames:
        w.write(f)
    w.release()


def road_frames(n, size=(160, 90)):
    rng = np.random.default_rng(1)
    return [rng.integers(30, 150, (size[1], size[0], 3), dtype=np.uint8) for _ in range(n)]


def plot_frames(n, size=(160, 90)):
    out = []
    for i in range(n):
        f = np.full((size[1], size[0], 3), 255, dtype=np.uint8)
        f[10:12, : 20 + i] = 0
        out.append(f)
    return out


def run_video_script(tmp_path, monkeypatch, capsys, frames):
    raw = tmp_path / "pvs"
    for d in (3, 6, 9):
        synthetic_drive(raw, d)
    mp4 = tmp_path / "video_environment.mp4"
    write_video(mp4, frames)
    with zipfile.ZipFile(raw / "drive 3" / "video_environment.mp4.zip", "w") as z:
        z.write(mp4, "video_environment.mp4")
    monkeypatch.setattr(C, "PVS_RAW", raw)
    monkeypatch.setattr(C, "PVS_DRIVE_LENGTH_S", {3: 19.99, 6: 19.99, 9: 19.99})
    monkeypatch.setattr(C, "PVS_SHIFT_S", {3: 2.0, 6: 2.0, 9: 2.0})
    monkeypatch.setattr(s, "OUT", tmp_path / "demo")
    monkeypatch.setattr(s, "RES", tmp_path / "res")
    monkeypatch.setattr(s, "problems", [])
    monkeypatch.setattr(sys, "argv", ["42"])
    s.main()
    return capsys.readouterr().out


def test_script_measures_the_environment_video_and_saves_sample_frames(tmp_path, monkeypatch, capsys):
    pytest.importorskip("cv2")
    text = run_video_script(tmp_path, monkeypatch, capsys, road_frames(250))
    assert "ALL CHECKS PASSED" in text and "PROBLEMS: none" in text
    assert "250 frames read, the video header says 250" in text
    ft = pd.read_csv(tmp_path / "demo" / "pvs3_frames.csv.gz")
    assert len(ft) == 250 and ft["in_span"].all() and ft["lat"].notna().all()
    assert ft["sensor_s"].iloc[0] == pytest.approx(2.0, abs=0.01) and ft["video_s"].iloc[-1] == pytest.approx(9.96, abs=0.05)
    look = sorted((tmp_path / "demo" / "look_42").glob("frame_*.jpg"))
    assert len(look) == 5
    summ = pd.read_json(tmp_path / "res" / "summary_42.json", typ="series")
    assert summ["video"]["frames"] == 250 and summ["video"]["file"] == "video_environment.mp4" and summ["video"]["width"] == 160


def test_script_flags_a_video_that_is_a_plot_not_a_road_picture(tmp_path, monkeypatch, capsys):
    pytest.importorskip("cv2")
    text = run_video_script(tmp_path, monkeypatch, capsys, plot_frames(250))
    assert "RESULT: look at the PROBLEM lines" in text and "PROBLEM  no sample frame looks like a plot" in text


def test_script_flags_a_video_longer_than_the_sensor_file(tmp_path, monkeypatch, capsys):
    pytest.importorskip("cv2")
    text = run_video_script(tmp_path, monkeypatch, capsys, road_frames(500))
    assert "PROBLEM  the video" in text and "ends inside the sensor file" in text


def test_new_files_have_no_comments_or_docstrings():
    for p in (ROOT / "irat" / "demo.py", SCRIPT, Path(__file__)):
        text = p.read_text()
        assert tokenize.COMMENT not in [t.type for t in tokenize.generate_tokens(io.StringIO(text).readline)]
        assert not [n for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(n)]

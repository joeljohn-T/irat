import ast
import importlib.util
import io
import json
import sys
import tokenize
import types
from pathlib import Path

import numpy as np
import pytest

from irat import config as C

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "kaggle" / "44_pvs_drive_boxes.py"
SPEED = ROOT / "scripts" / "43_laptop_speed.py"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s = load(SCRIPT, "boxes44")
speed = load(SPEED, "speed43")


class Tensor:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = Tensor(xyxy), Tensor(conf), Tensor(cls)


class FakeResult:
    def __init__(self, xyxy, conf, cls):
        self.boxes = FakeBoxes(np.asarray(xyxy, dtype=float).reshape(-1, 4), conf, cls)


class FakeModel:
    names = {0: "linear_crack", 1: "alligator_crack", 2: "pothole"}

    def __init__(self, per_frame=None):
        self.calls = []
        self.per_frame = per_frame

    def predict(self, band, imgsz, conf, device, verbose):
        self.calls.append((band.shape, imgsz, conf, device, verbose))
        if self.per_frame is None:
            return [FakeResult([[2, 3, 10, 12], [1, 1, 5, 5]], [0.55, 0.12], [2, 0])]
        return [FakeResult(*self.per_frame(len(self.calls) - 1, band))]


class FakeCap:
    def __init__(self, times, height=100, width=20, bad=()):
        self.times, self.height, self.width, self.bad = list(times), height, width, set(bad)
        self.i = -1
        self.retrieved = []

    def grab(self):
        if self.i + 1 >= len(self.times):
            return False
        self.i += 1
        return True

    def get(self, prop):
        return self.times[self.i] * 1000.0

    def retrieve(self):
        self.retrieved.append(self.i)
        if self.i in self.bad:
            return False, None
        return True, np.zeros((self.height, self.width, 3), dtype=np.uint8)


def write_video(path, frames=300, fps=100, size=(64, 48), value=None):
    cv2 = pytest.importorskip("cv2")
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(frames):
        w.write(np.full((size[1], size[0], 3), i % 200 if value is None else value, np.uint8))
    w.release()
    return path


def test_constants_match_config():
    assert s.STRIDE == C.DEMO_FRAME_STRIDE
    assert s.CROP == C.DEMO_CROP
    assert s.IMGSZ == C.DEMO_IMGSZ
    assert s.DRIVES == (C.DEMO_DRIVE,) + C.DEMO_EXTRA_DRIVES
    assert s.DRIVE3_FRAMES == 24220 and s.DRIVE3_END_S == 982.651
    assert s.VIDEO_NAME == "video_environment.mp4"
    assert s.SHA_PREFIX == C.YOLO11S_SHA_PREFIX
    assert s.TRACK_START_CONF == C.YOLO_CONF
    assert s.FLOOR <= C.YOLO_CONF


def test_band_rows_match_script_43_and_06a_crop():
    for h in (48, 100, 720, 1080, 2160):
        assert s.band_rows(h) == speed.crop_rows(h, *C.DEMO_CROP)
    assert s.band_rows(100) == (14, 70)


@pytest.mark.parametrize("args", [(100, (0.7, 0.14)), (100, (-0.1, 0.5)), (100, (0.1, 1.5)), (100, (0.5, 0.5)), (1, (0.14, 0.70))])
def test_band_rows_reject_a_bad_crop(args):
    with pytest.raises(ValueError):
        s.band_rows(*args)


def test_detect_frame_rule():
    assert [n for n in range(10) if s.is_detect_frame(n, 3)] == [0, 3, 6, 9]
    assert all(s.is_detect_frame(n, 1) for n in range(5))
    with pytest.raises(ValueError):
        s.is_detect_frame(0, 0)


def test_detected_count_formula():
    assert s.detected_count(0, 3) == 0
    assert s.detected_count(1, 3) == 1
    assert s.detected_count(3, 3) == 1
    assert s.detected_count(4, 3) == 2
    assert s.detected_count(98301, 3) == 32767
    assert s.detected_count(98302, 3) == 32768
    for total in range(0, 40):
        assert s.detected_count(total, 3) == sum(s.is_detect_frame(n, 3) for n in range(total))
    with pytest.raises(ValueError):
        s.detected_count(-1, 3)
    with pytest.raises(ValueError):
        s.detected_count(5, 0)


def test_white_share_and_every_label():
    plot = np.full((10, 10, 3), 255, dtype=np.uint8)
    plot[:2] = 0
    assert s.white_share(plot) == pytest.approx(0.8)
    assert s.white_share(np.full((4, 4), 90, dtype=np.uint8)) == 0.0
    assert [s.every_label(n) for n in (1, 2, 3, 4)] == ["every frame", "every 2nd frame", "every 3rd frame", "every 4th frame"]


def test_time_stats_steady_100_fps():
    out = s.time_stats(np.arange(1001) * 0.01)
    assert out["frames"] == 1001 and out["backwards"] == 0
    assert out["mean_fps"] == pytest.approx(100.0)
    assert out["largest_gap_s"] == pytest.approx(0.01)
    assert out["last_s"] == pytest.approx(10.0)


def test_time_stats_variable_frame_rate():
    t = np.concatenate([np.arange(10) * 0.033, 0.297 + 0.475 + np.arange(1, 11) * 0.033])
    out = s.time_stats(t)
    assert out["backwards"] == 0 and out["largest_gap_s"] == pytest.approx(0.508) and 5 < out["mean_fps"] < 30


def test_time_stats_counts_backwards_and_repeated_times():
    out = s.time_stats([0.0, 0.01, 0.005, 0.02, 0.02])
    assert out["backwards"] == 2


def test_time_stats_tiny_inputs_do_not_divide_by_zero():
    one = s.time_stats([1.0])
    assert one["frames"] == 1 and one["largest_gap_s"] == 0.0 and np.isnan(one["mean_fps"])
    none = s.time_stats([])
    assert none["frames"] == 0 and np.isnan(none["mean_fps"])
    same = s.time_stats([1.0, 1.0])
    assert same["backwards"] == 1 and np.isnan(same["mean_fps"])


def test_result_rows_convert_boxes_and_class_names():
    rows = s.result_rows(9, 0.0899, [[1.04, 2.0, 30.26, 40.0]], [0.55556], [2], FakeModel.names)
    assert rows == [dict(frame=9, t=0.09, cls="pothole", conf=0.5556, x1=1.0, y1=2.0, x2=30.3, y2=40.0)]
    assert s.result_rows(0, 0.0, np.zeros((0, 4)), [], [], FakeModel.names) == []


def test_collect_shas_finds_nested_values():
    obj = {"a": {"best_pt_sha256": "x1"}, "b": [{"best_pt_sha256": "x2"}, {"c": 3}], "best_pt_sha256": "x0"}
    assert sorted(s.collect_shas(obj)) == ["x0", "x1", "x2"]
    assert s.collect_shas({}) == []


def test_find_video_matches_the_drive_folder_exactly(tmp_path):
    for name in ("PVS 3", "PVS 6", "PVS 36", "PVS 9"):
        d = tmp_path / "datasets" / "joel" / "pvs" / name
        d.mkdir(parents=True)
        (d / s.VIDEO_NAME).write_bytes(b"x")
    assert s.find_video(tmp_path, 3).parent.name == "PVS 3"
    assert s.find_video(tmp_path, 6).parent.name == "PVS 6"
    assert s.find_video(tmp_path, 4) is None
    (tmp_path / "again" / "PVS 3").mkdir(parents=True)
    (tmp_path / "again" / "PVS 3" / s.VIDEO_NAME).write_bytes(b"x")
    assert s.find_video(tmp_path, 3) is None
    assert s.find_video(tmp_path / "nowhere", 3) is None


def test_iter_frames_reads_in_order_and_retrieves_only_every_stride():
    cap = FakeCap(np.arange(10) * 0.01)
    stats = {}
    got = list(s.iter_frames(cap, 3, (0.14, 0.70), stats))
    assert [g[0] for g in got] == [0, 3, 6, 9]
    assert cap.retrieved == [0, 3, 6, 9]
    assert [round(g[1], 3) for g in got] == [0.0, 0.03, 0.06, 0.09]
    assert got[0][2].shape == (56, 20, 3)
    assert stats["frames"] == 10 and len(stats["times"]) == 10 and stats["bad_frames"] == 0 and stats["shape"] == [20, 100]
    assert not hasattr(cap, "set")


def test_iter_frames_flags_a_frame_that_cannot_be_decoded():
    cap = FakeCap(np.arange(7) * 0.01, bad={3})
    stats = {}
    got = list(s.iter_frames(cap, 3, (0.14, 0.70), stats))
    assert [(g[0], g[2] is None) for g in got] == [(0, False), (3, True), (6, False)]
    assert stats["bad_frames"] == 1


def test_iter_frames_empty_video():
    stats = {}
    assert list(s.iter_frames(FakeCap([]), 3, (0.14, 0.70), stats)) == []
    assert stats["frames"] == 0


def test_real_video_frame_times_and_stride(tmp_path):
    cv2 = pytest.importorskip("cv2")
    video = write_video(tmp_path / "v.mp4", frames=300)
    cap = cv2.VideoCapture(str(video))
    stats = {}
    got = list(s.iter_frames(cap, 3, (0.14, 0.70), stats))
    cap.release()
    assert stats["frames"] == 300 and len(got) == 100
    assert [g[0] for g in got] == list(range(0, 300, 3))
    d = np.diff(stats["times"])
    assert (d > 0).all() and d.max() < 0.011 and d.min() > 0.009


def test_detect_drive_rows_and_settings(tmp_path):
    video = write_video(tmp_path / "v.mp4", frames=30)
    model = FakeModel()
    frame_rows, box_rows, stats = s.detect_drive(model, "cpu", video, [FakeModel.names[i] for i in range(3)], progress=0)
    assert len(frame_rows) == 30 and len(model.calls) == 30
    assert model.calls[0] == ((27, 64, 3), 640, 0.10, "cpu", False)
    assert frame_rows[0] == dict(frame=0, t=frame_rows[0]["t"], ok=1, band_w=64, band_h=27, boxes=2, potholes=1)
    assert len(box_rows) == 60
    assert {b["cls"] for b in box_rows} == {"pothole", "linear_crack"}
    assert [r["frame"] for r in frame_rows] == list(range(30))
    assert stats["opened"] and stats["header_frames"] == 30 and "error" not in stats and stats["first_white"] == 0.0
    sub, _, _ = s.detect_drive(FakeModel(), "cpu", video, [FakeModel.names[i] for i in range(3)], stride=3, progress=0)
    assert [r["frame"] for r in sub] == list(range(0, 30, 3))


def test_detect_drive_reports_an_unreadable_video(tmp_path):
    bad = tmp_path / "nothing.mp4"
    bad.write_bytes(b"not a video")
    frame_rows, box_rows, stats = s.detect_drive(FakeModel(), "cpu", bad, ["a", "b", "pothole"], progress=0)
    assert frame_rows == [] and box_rows == []
    assert stats["opened"] is False


def clean_inputs(n=31):
    frame_rows = [dict(frame=i, band_w=64, band_h=26) for i in range(n)]
    boxes = [dict(x1=1.0, y1=1.0, x2=9.0, y2=9.0, conf=0.5)]
    stats = dict(times=list(np.arange(n) * 0.033), opened=True, bad_frames=0, header_frames=n, first_white=0.1)
    return frame_rows, boxes, stats


def test_drive_checks_pass_on_a_clean_drive_and_allow_a_variable_frame_rate(monkeypatch):
    monkeypatch.setattr(s, "problems", [])
    monkeypatch.setattr(s, "TESTING", True)
    frame_rows, boxes, stats = clean_inputs()
    s.drive_checks(3, frame_rows, boxes, stats)
    assert s.problems == []
    stats["times"] = list(np.arange(10) * 0.033) + list(np.arange(21) * 0.033 + 0.9)
    s.drive_checks(3, frame_rows, boxes, stats)
    assert s.problems == []
    stats["times"][5] = stats["times"][4]
    s.drive_checks(3, frame_rows, boxes, stats)
    assert any("not going forwards" in p for p in s.problems)


def test_drive_checks_fail_when_no_box_of_any_class_is_found(monkeypatch):
    monkeypatch.setattr(s, "problems", [])
    monkeypatch.setattr(s, "TESTING", True)
    frame_rows, _, stats = clean_inputs()
    s.drive_checks(6, frame_rows, [], stats)
    assert any("boxes of any class" in p for p in s.problems)


def test_drive_checks_fail_when_the_first_picture_is_a_plot(monkeypatch):
    monkeypatch.setattr(s, "problems", [])
    monkeypatch.setattr(s, "TESTING", True)
    frame_rows, boxes, stats = clean_inputs()
    stats["first_white"] = 0.8
    s.drive_checks(3, frame_rows, boxes, stats)
    assert any("not a sensor plot" in p for p in s.problems)
    monkeypatch.setattr(s, "problems", [])
    stats.pop("first_white")
    s.drive_checks(3, frame_rows, boxes, stats)
    assert any("not a sensor plot" in p for p in s.problems)


def test_drive_checks_catch_a_box_outside_the_band_and_a_low_confidence(monkeypatch):
    monkeypatch.setattr(s, "problems", [])
    monkeypatch.setattr(s, "TESTING", True)
    frame_rows, _, stats = clean_inputs()
    s.drive_checks(3, frame_rows, [dict(x1=1.0, y1=1.0, x2=90.0, y2=9.0, conf=0.5)], stats)
    assert any("inside the" in p for p in s.problems)
    monkeypatch.setattr(s, "problems", [])
    s.drive_checks(3, frame_rows, [dict(x1=1.0, y1=1.0, x2=9.0, y2=9.0, conf=0.02)], stats)
    assert any("confidence" in p for p in s.problems)


def test_drive_checks_wrong_detect_frames_and_drive_3_totals(monkeypatch):
    monkeypatch.setattr(s, "problems", [])
    monkeypatch.setattr(s, "TESTING", False)
    frame_rows = [dict(frame=n, band_w=64, band_h=26) for n in (0, 1, 3)]
    stats = dict(times=list(np.arange(10) * 0.04), opened=True, bad_frames=0, header_frames=10, first_white=0.1)
    s.drive_checks(3, frame_rows, [], stats)
    text = " | ".join(s.problems)
    assert "in order" in text and "expected 24,220" in text and "expected 982.651" in text


def test_main_runs_end_to_end_with_stubs(tmp_path, monkeypatch, capsys):
    pytest.importorskip("cv2")
    for d in s.DRIVES:
        folder = tmp_path / "in" / f"PVS {d}"
        folder.mkdir(parents=True)
        write_video(folder / s.VIDEO_NAME, frames=60)
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(device_count=lambda: 0, get_device_name=lambda i: "none")
    ul = types.ModuleType("ultralytics")
    ul.__version__ = s.ULTRALYTICS
    ul.settings = types.SimpleNamespace(update=lambda d: None)
    ul.YOLO = lambda path: FakeModel()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "ultralytics", ul)
    monkeypatch.setattr(s, "TESTING", True)
    monkeypatch.setattr(s, "problems", [])
    monkeypatch.setattr(s, "OUT", tmp_path / "out")
    monkeypatch.setattr(s, "VIDEO_ROOT", tmp_path / "in")
    monkeypatch.setattr(s, "get_weights", lambda: (Path("w.pt"), "1a7dff2e2b086ad0" + "0" * 48))
    s.main()
    out = capsys.readouterr().out
    assert "ALL CHECKS PASSED" in out and "SUMMARY (44)" in out and "every frame" in out
    for d in s.DRIVES:
        assert (tmp_path / "out" / f"frames_44_drive{d}.csv").exists()
        assert (tmp_path / "out" / f"boxes_44_drive{d}.csv").exists()
    summary = json.loads((tmp_path / "out" / "summary_44.json").read_text())
    assert [r["drive"] for r in summary["drives"]] == [3, 6, 9]
    assert all(r["detected_frames"] == 60 for r in summary["drives"])
    assert (tmp_path / "out" / "drives_44.csv").exists()


def test_main_fails_a_drive_with_no_boxes_and_a_white_plot_video(tmp_path, monkeypatch, capsys):
    pytest.importorskip("cv2")
    for d in s.DRIVES:
        folder = tmp_path / "in" / f"PVS {d}"
        folder.mkdir(parents=True)
        write_video(folder / s.VIDEO_NAME, frames=30, value=255 if d == 6 else None)
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(device_count=lambda: 0, get_device_name=lambda i: "none")
    ul = types.ModuleType("ultralytics")
    ul.__version__ = s.ULTRALYTICS
    ul.settings = types.SimpleNamespace(update=lambda d: None)
    ul.YOLO = lambda path: FakeModel(per_frame=lambda i, band: ([], [], []))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "ultralytics", ul)
    monkeypatch.setattr(s, "TESTING", True)
    monkeypatch.setattr(s, "problems", [])
    monkeypatch.setattr(s, "OUT", tmp_path / "out")
    monkeypatch.setattr(s, "VIDEO_ROOT", tmp_path / "in")
    monkeypatch.setattr(s, "get_weights", lambda: (Path("w.pt"), "x"))
    s.main()
    out = capsys.readouterr().out
    assert "RESULT: look at the PROBLEM lines" in out
    assert out.count("boxes of any class") >= 3 and "not a sensor plot (white share 1.0" in out


def test_main_reports_a_missing_video(tmp_path, monkeypatch, capsys):
    pytest.importorskip("cv2")
    folder = tmp_path / "in" / "PVS 3"
    folder.mkdir(parents=True)
    write_video(folder / s.VIDEO_NAME, frames=30)
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(device_count=lambda: 0, get_device_name=lambda i: "none")
    ul = types.ModuleType("ultralytics")
    ul.__version__ = s.ULTRALYTICS
    ul.settings = types.SimpleNamespace(update=lambda d: None)
    ul.YOLO = lambda path: FakeModel()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "ultralytics", ul)
    monkeypatch.setattr(s, "TESTING", True)
    monkeypatch.setattr(s, "problems", [])
    monkeypatch.setattr(s, "OUT", tmp_path / "out")
    monkeypatch.setattr(s, "VIDEO_ROOT", tmp_path / "in")
    monkeypatch.setattr(s, "get_weights", lambda: (Path("w.pt"), "x"))
    s.main()
    out = capsys.readouterr().out
    assert "PROBLEM" in out and "RESULT: look at the PROBLEM lines" in out and "1 of 3 drives done" in out


def test_new_files_have_no_comments_or_docstrings():
    for p in (SCRIPT, Path(__file__)):
        text = p.read_text()
        assert tokenize.COMMENT not in [t.type for t in tokenize.generate_tokens(io.StringIO(text).readline)]
        assert not [n for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(n)]

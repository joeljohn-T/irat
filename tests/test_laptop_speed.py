import ast
import hashlib
import importlib.util
import io
import sys
import tokenize
from pathlib import Path

import numpy as np
import pytest

from irat import config as C

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "43_laptop_speed.py"
spec = importlib.util.spec_from_file_location("speed43", SCRIPT)
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, ms):
        self.now += ms / 1000.0


class FakeCap:
    def __init__(self, clock, frames, height=100, grab_ms=2.0, retrieve_ms=1.0):
        self.clock, self.frames, self.height = clock, frames, height
        self.grab_ms, self.retrieve_ms = grab_ms, retrieve_ms
        self.grabbed = 0
        self.retrieved = 0
        self.retrieved_at = []

    def grab(self):
        self.clock.advance(self.grab_ms)
        if self.grabbed >= self.frames:
            return False
        self.grabbed += 1
        return True

    def retrieve(self):
        self.clock.advance(self.retrieve_ms)
        self.retrieved += 1
        self.retrieved_at.append(self.grabbed)
        return True, np.zeros((self.height, 20, 3), dtype=np.uint8)


class FakeBoxes:
    def __init__(self, conf):
        self.conf = conf


class FakeResult:
    def __init__(self, conf):
        self.boxes = FakeBoxes(conf)
        self.speed = {"preprocess": 1.0, "inference": 18.0, "postprocess": 1.0}


class FakeModel:
    def __init__(self, clock, detect_ms=20.0, conf=(0.5, 0.31)):
        self.clock, self.detect_ms, self.conf = clock, detect_ms, list(conf)
        self.calls = []

    def predict(self, picture, imgsz, conf, device, verbose):
        self.calls.append((picture.shape, imgsz, conf, device, verbose))
        self.clock.advance(self.detect_ms)
        return [FakeResult(self.conf)]


def run(frames=1000, start=7, warmup=2, n=5, stride=3, **kw):
    clock = Clock()
    cap = FakeCap(clock, frames, **{k: v for k, v in kw.items() if k in ("height", "grab_ms", "retrieve_ms")})
    model = FakeModel(clock, **{k: v for k, v in kw.items() if k in ("detect_ms", "conf")})
    table, confs = s.time_stream(cap, model, lambda h: s.crop_rows(h, 0.14, 0.70), start, warmup, n, stride, 640, 0.30, "cpu", clock=clock)
    return table, confs, cap, model


def test_crop_rows_follow_the_06a_crop():
    assert s.crop_rows(100, 0.14, 0.70) == (14, 70)
    assert s.crop_rows(1000, 0.14, 0.70) == (140, 700)


@pytest.mark.parametrize("args", [(100, 0.7, 0.14), (100, -0.1, 0.5), (100, 0.1, 1.5), (100, 0.5, 0.5)])
def test_crop_rows_reject_a_bad_crop(args):
    with pytest.raises(ValueError):
        s.crop_rows(*args)


def test_crop_rows_reject_a_picture_too_small_for_the_crop():
    with pytest.raises(ValueError):
        s.crop_rows(1, 0.14, 0.70)


def test_mean_step_is_last_minus_first_over_gaps():
    assert s.mean_step_ms([0.0, 0.03, 0.10]) == pytest.approx(50.0)
    assert s.mean_step_ms(np.arange(25) / 24.0) == pytest.approx(1000.0 / 24.0)


@pytest.mark.parametrize("values", [[], [1.0], [1.0, 1.0], [2.0, 1.0]])
def test_mean_step_rejects_too_few_or_non_increasing_times(values):
    with pytest.raises(ValueError):
        s.mean_step_ms(values)


def test_budget_is_the_mean_frame_step_times_the_stride():
    assert s.budget_ms(1, 40.57) == pytest.approx(40.57)
    assert s.budget_ms(2, 40.57) == pytest.approx(81.14)
    assert s.budget_ms(3, 33.0) == pytest.approx(99.0)


def test_budget_rejects_stride_zero_and_a_bad_step():
    with pytest.raises(ValueError):
        s.budget_ms(0, 40.0)
    with pytest.raises(ValueError):
        s.budget_ms(1, 0.0)


def test_every_label_words():
    assert s.every_label(1) == "every frame"
    assert [s.every_label(n) for n in (2, 3, 4, 5)] == ["every 2nd frame", "every 3rd frame", "every 4th frame", "every 5th frame"]


def test_frames_needed_counts_every_frame_read():
    assert s.frames_needed(30000, 20, 500, 3) == 30000 + 520 * 3
    assert s.frames_needed(0, 0, 0, 3) == 0


def test_summarise_known_values():
    out = s.summarise(list(range(1, 101)))
    assert out["median"] == pytest.approx(50.5)
    assert out["p95"] == pytest.approx(95.05)
    assert out["mean"] == pytest.approx(50.5)
    assert out["max"] == 100.0


def test_summarise_single_value_and_empty():
    out = s.summarise([7.0])
    assert out["median"] == out["p95"] == out["max"] == 7.0
    with pytest.raises(ValueError):
        s.summarise([])


def test_step_at_stride_adds_one_read_per_extra_frame():
    got = s.step_at_stride([30.0, 40.0], 3, 4, 2.5)
    assert got.tolist() == [32.5, 42.5]
    assert s.step_at_stride([30.0], 3, 3, 2.5).tolist() == [30.0]
    assert s.step_at_stride([30.0], 3, 2, 2.5).tolist() == [27.5]


def test_verdict_at_the_budget_edge():
    assert s.verdict(40.0, 1, 40.0) == "LIVE POSSIBLE"
    assert s.verdict(40.0001, 1, 40.0) == "REPLAY ONLY"
    assert s.verdict(66.0, 2, 40.6) == "LIVE POSSIBLE"
    assert s.verdict(66.0, 1, 40.6) == "REPLAY ONLY"


def test_slowdown_never_below_one():
    assert s.slowdown(60.0, 1, 40.0) == pytest.approx(1.5)
    assert s.slowdown(20.0, 1, 40.0) == 1.0
    assert s.slowdown(40.0, 1, 40.0) == 1.0


def test_weights_status_missing(tmp_path):
    assert s.weights_status(tmp_path / "none.pt", "aa", "bb") == ("missing", "")


def test_weights_status_recognises_the_two_models_and_others(tmp_path):
    p = tmp_path / "w.pt"
    p.write_bytes(b"yolo11s stand-in")
    sha = hashlib.sha256(b"yolo11s stand-in").hexdigest()
    assert s.weights_status(p, sha[:16], "zzzz") == ("yolo11s", sha)
    assert s.weights_status(p, "zzzz", sha[:8]) == ("yolov8s_minor", sha)
    assert s.weights_status(p, "zzzz", "yyyy") == ("other", sha)


def test_config_prefixes_match_the_recorded_models():
    assert C.YOLO11S_SHA_PREFIX == "1a7dff2e2b086ad0"
    assert C.YOLOV8S_SHA_PREFIX == "8031a5df"
    assert C.DEMO_FRAME_STRIDE == 1 and C.DEMO_FRAME_STRIDE in C.DEMO_SPEED_STRIDES
    assert C.DEMO_SPEED_START_FRAME + (C.DEMO_SPEED_WARMUP + C.DEMO_SPEED_FRAMES) * C.DEMO_FRAME_STRIDE < 24220


def test_time_stream_reads_in_order_and_never_seeks():
    table, confs, cap, model = run(start=7, warmup=2, n=5, stride=3)
    assert cap.grabbed == s.frames_needed(7, 2, 5, 3)
    assert cap.retrieved == 7
    assert cap.retrieved_at == [7 + 3 * (i + 1) for i in range(7)]
    assert not hasattr(cap, "set")


def test_time_stream_drops_warm_up_frames_from_the_table():
    table, confs, cap, model = run(warmup=4, n=6)
    assert len(table) == 6
    assert len(model.calls) == 10
    assert table["step"].tolist() == list(range(6))


def test_time_stream_arithmetic():
    table, confs, cap, model = run(stride=3, grab_ms=2.0, retrieve_ms=1.0, detect_ms=20.0)
    assert table["grab_ms"].tolist() == pytest.approx([6.0] * 5)
    assert table["read_crop_ms"].tolist() == pytest.approx([1.0] * 5)
    assert table["detect_ms"].tolist() == pytest.approx([20.0] * 5)
    assert table["step_ms"].tolist() == pytest.approx([27.0] * 5)
    assert table["inference_ms"].tolist() == [18.0] * 5
    assert table["boxes"].tolist() == [2] * 5


def test_time_stream_collects_confidences_after_warm_up_only():
    table, confs, cap, model = run(warmup=3, n=2, conf=(0.9, 0.4, 0.35))
    assert confs == [0.9, 0.4, 0.35] * 2


def test_time_stream_sends_the_cropped_band_with_the_detector_settings():
    table, confs, cap, model = run(height=100)
    shape, imgsz, conf, device, verbose = model.calls[0]
    assert shape == (56, 20, 3)
    assert (imgsz, conf, device, verbose) == (640, 0.30, "cpu", False)


def test_time_stream_stops_clearly_when_the_video_ends_early():
    with pytest.raises(RuntimeError, match="ended"):
        run(frames=10, start=7, warmup=2, n=5, stride=3)


def test_time_stream_stops_clearly_when_skipping_runs_out():
    with pytest.raises(RuntimeError, match="skipping"):
        run(frames=5, start=7)


def test_time_stream_handles_a_frame_without_boxes():
    table, confs, cap, model = run(conf=())
    assert confs == []
    assert table["boxes"].tolist() == [0] * 5


def test_script_stops_when_the_weights_are_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["43", "--weights", str(tmp_path / "none.pt")])
    with pytest.raises(SystemExit) as e:
        s.main()
    assert "Missing file" in str(e.value) and "irat-04-train-yolo11s" in str(e.value)


def test_script_stops_on_the_minor_projects_yolov8s(tmp_path, monkeypatch):
    p = tmp_path / "best.pt"
    p.write_bytes(b"minor project weights")
    sha = hashlib.sha256(b"minor project weights").hexdigest()
    monkeypatch.setattr(C, "YOLOV8S_SHA_PREFIX", sha[:8])
    monkeypatch.setattr(sys, "argv", ["43", "--weights", str(p)])
    with pytest.raises(SystemExit) as e:
        s.main()
    assert "YOLOv8s" in str(e.value) and "not the YOLO11s" in str(e.value)


def test_script_stops_on_unknown_weights(tmp_path, monkeypatch):
    p = tmp_path / "best.pt"
    p.write_bytes(b"something else")
    monkeypatch.setattr(sys, "argv", ["43", "--weights", str(p)])
    with pytest.raises(SystemExit) as e:
        s.main()
    assert "Not the demo's YOLO11s" in str(e.value)


def test_script_stops_when_the_video_is_missing(tmp_path, monkeypatch):
    p = tmp_path / "best.pt"
    p.write_bytes(b"yolo11s stand-in")
    sha = hashlib.sha256(b"yolo11s stand-in").hexdigest()
    monkeypatch.setattr(C, "YOLO11S_SHA_PREFIX", sha[:16])
    monkeypatch.setattr(s, "VIDEO", tmp_path / "no_video.mp4")
    monkeypatch.setattr(s, "FRAMES", tmp_path / "no_frames.csv.gz")
    monkeypatch.setattr(sys, "argv", ["43", "--weights", str(p)])
    with pytest.raises(SystemExit) as e:
        s.main()
    assert "Missing file" in str(e.value) and "script 42" in str(e.value)


def test_new_files_have_no_comments_or_docstrings():
    for p in (SCRIPT, Path(__file__)):
        text = p.read_text()
        assert tokenize.COMMENT not in [t.type for t in tokenize.generate_tokens(io.StringIO(text).readline)]
        assert not [n for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(n)]

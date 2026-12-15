"""Phase 3 fusion: script 11 (Kaggle camera step on whole drives). Pure functions, the session lists against
their sources, and the read-detect loop on a small made-up video with a stand-in detector."""
import csv
import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fd11", ROOT / "scripts" / "kaggle" / "11_fusion_detect.py")
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)
LINKS = ROOT / "data" / "raw" / "roadsens4m" / "Video_Links.txt"


def test_sessions_match_config_and_lengths_cover_all():
    from irat import config
    assert d.SESSIONS == tuple(config.FUSION_SESSIONS)
    assert set(d.DRIVE_ID) == set(d.SESSIONS) == set(d.SESSION_LENGTH)
    assert len(set(d.DRIVE_ID.values())) == 14                          # no id used twice


def test_drive_ids_match_video_links():
    if not LINKS.exists():
        pytest.skip("Video_Links.txt is not in Git")
    links = {}
    for line in LINKS.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*(\d+)\s*,.*?/d/([A-Za-z0-9_-]+)", line)
        if m:
            links[int(m.group(1))] = m.group(2)
    for s in d.SESSIONS:
        assert d.DRIVE_ID[s] == links[s], s
    assert 90 not in d.DRIVE_ID and 97 not in d.DRIVE_ID               # deleted videos


def test_session_lengths_match_script_10_output():
    p = ROOT / "results" / "phase3_10_fusion_check" / "sessions.csv"
    if not p.exists():
        pytest.skip("run script 10 first")
    rows = {int(r["session"]): float(r["length_s"]) for r in csv.DictReader(open(p, encoding="utf-8"))}
    for s in d.SESSIONS:
        assert rows[s] == pytest.approx(d.SESSION_LENGTH[s], abs=0.01), s


def test_clip_names_and_whole_drive():
    assert d.clip_name(101) == "S101"
    c = d.whole_drive(89)
    assert c[:3] == ("S89", 89, "fusion") and c[3] == 0.0 and c[4] == float("inf")


def test_turn_and_upright():
    assert d.turn_for(2160, 3840, 10, 200) == "none"                    # portrait is never turned
    assert d.turn_for(3840, 2160, 200, 10) == "cw"                      # sky on the left -> turn clockwise
    assert d.turn_for(3840, 2160, 10, 200) == "ccw"
    with pytest.raises(ValueError):
        d.turn_for(3840, 2160, 50, 50)
    frame = np.zeros((20, 40, 3), np.uint8)
    assert d.upright(frame, "none").shape == (20, 40, 3)
    assert d.upright(frame, "cw").shape == (40, 20, 3)
    assert d.upright(frame, "ccw").shape == (40, 20, 3)


def test_upright_cw_puts_left_edge_on_top():
    frame = np.zeros((4, 6, 3), np.uint8)
    frame[:, 0] = 255                                                    # bright left edge = sky
    out = d.upright(frame, "cw")
    assert out[0].mean() == 255 and out[-1].mean() == 0


def test_road_rows():
    assert d.road_rows(3840) == (1459, 3187)
    with pytest.raises(ValueError):
        d.road_rows(100, 0.8, 0.5)


def test_thirds_and_sky_check():
    f = np.zeros((30, 10, 3), np.uint8)
    f[:10] = 200
    f[20:] = 50
    assert d.thirds_means(f) == (200.0, 50.0)
    assert d.sky_above_road([200.0, 190.0], [50.0, 60.0]) is True
    assert d.sky_above_road([50.0], [200.0]) is False                    # upside down
    assert d.sky_above_road([], []) is False                             # nothing sampled: not "fine"
    assert d.sky_above_road([1.0], []) is False
    assert d.thirds_means(np.full((2, 4, 3), 9, np.uint8)) == (9.0, 9.0)  # tiny frame, no division by zero


def test_length_and_header_checks():
    assert d.length_matches(315.0, 315.23) and d.length_matches(317.2, 315.23)
    assert not d.length_matches(318.0, 315.23)
    assert d.frames_match_header(9455, 9455) and d.frames_match_header(9400, 9455)
    assert not d.frames_match_header(9000, 9455)
    assert not d.frames_match_header(100, 0) and not d.frames_match_header(0, -1)


def test_collect_shas():
    assert d.collect_shas({"a": {"best_pt_sha256": "x"}, "b": [{"best_pt_sha256": "y"}]}) == ["x", "y"]


# ---- the read-detect loop on a made-up video and a stand-in detector ----
class _Arr:
    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Result:
    def __init__(self, boxes):                                           # boxes: [(x1, y1, x2, y2, conf, cls)]
        b = np.array(boxes, float).reshape(-1, 6)
        self.boxes = type("B", (), {"cls": _Arr(b[:, 5]), "conf": _Arr(b[:, 4]), "xyxy": _Arr(b[:, :4])})()


class _Model:
    """Returns a pothole box (class 2) on every frame whose band mean is above 100, and a crack (class 0) always."""

    def __init__(self):
        self.shapes = []

    def predict(self, band, imgsz, conf, device, verbose):
        self.shapes.append(band.shape)
        out = [(1, 1, 5, 5, 0.9, 0)]
        if band.mean() > 100:
            out.append((2, 2, 8, 8, 0.4, 2))
        return [_Result(out)]


def _write_video(path, w, h, n, bright_from):
    import cv2
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    if not wr.isOpened():
        pytest.skip("this OpenCV cannot write mp4")
    for i in range(n):
        f = np.full((h, w, 3), 30 if i < bright_from else 220, np.uint8)
        f[: h // 3] = np.maximum(f[: h // 3], 240)                       # bright "sky" on the top third
        wr.write(f)
    wr.release()


def test_detect_session_upright_video(tmp_path):
    pytest.importorskip("cv2")
    v = tmp_path / "7.mp4"
    _write_video(v, 64, 128, 20, bright_from=10)
    m = _Model()
    fr, de, info = d.detect_session(m, "cpu", 2, 7, v)
    assert info["turn"] == "none" and info["shape"] == [64, 128] and info["bad_frames"] == 0
    assert info["backwards"] == 0 and info["read"] == len(fr) == 20
    assert [r["frame"] for r in fr] == list(range(20)) and all(r["ok"] == 1 for r in fr)
    assert all(r["clip"] == "S7" and r["session"] == 7 for r in fr + de)
    y0, y1 = d.road_rows(128)
    assert all(s == (y1 - y0, 64, 3) for s in m.shapes)                  # only the road band reaches the detector
    assert all(r["boxes"] == (1 if r["frame"] >= 10 else 0) for r in fr)      # dark road, then bright road
    assert {r["frame"] for r in de} <= set(range(20)) and all(r["conf"] == 0.4 for r in de)   # cracks are not saved
    assert len(de) == sum(r["boxes"] for r in fr)
    assert info["last_t"] == pytest.approx(1.9, abs=0.11) and d.sky_above_road(info["top_means"], info["bottom_means"])


def test_detect_session_sideways_video_is_turned_upright(tmp_path):
    pytest.importorskip("cv2")
    v = tmp_path / "8.mp4"
    import cv2                                                           # landscape frames, sky on the LEFT
    wr = cv2.VideoWriter(str(v), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (128, 64))
    for _ in range(6):
        f = np.full((64, 128, 3), 40, np.uint8)
        f[:, :40] = 240
        wr.write(f)
    wr.release()
    fr, de, info = d.detect_session(_Model(), "cpu", 2, 8, v)
    assert info["turn"] == "cw" and info["shape"] == [64, 128]
    assert d.sky_above_road(info["top_means"], info["bottom_means"])


def load_with_env(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    sp = importlib.util.spec_from_file_location("fd11b", ROOT / "scripts" / "kaggle" / "11_fusion_detect.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def test_run_sessions_default_is_all_fourteen(monkeypatch):
    monkeypatch.delenv("IRAT_SESSIONS", raising=False)
    monkeypatch.delenv("IRAT_OUT_NAME", raising=False)
    m = load_with_env(monkeypatch)
    assert m.RUN_SESSIONS == m.SESSIONS and len(m.RUN_SESSIONS) == 14 and m.OUT.name == "phase3_11"


def test_rerun_of_one_session_uses_its_own_output_folder(monkeypatch):
    m = load_with_env(monkeypatch, IRAT_SESSIONS="99", IRAT_OUT_NAME="phase3_11_99")
    assert m.RUN_SESSIONS == (99,) and m.OUT.name == "phase3_11_99" and len(m.SESSIONS) == 14


def test_rerun_rejects_a_session_without_video(monkeypatch):
    with pytest.raises(ValueError):
        load_with_env(monkeypatch, IRAT_SESSIONS="90")


def test_99_notebook_is_the_same_script_with_the_two_settings():
    import json
    full = json.loads((ROOT / "scripts" / "kaggle" / "11_fusion_detect.ipynb").read_text())["cells"][0]["source"]
    one = json.loads((ROOT / "scripts" / "kaggle" / "11_fusion_detect_99.ipynb").read_text())["cells"][0]["source"]
    text = "".join(full)
    assert text == (ROOT / "scripts" / "kaggle" / "11_fusion_detect.py").read_text()
    assert "".join(one) == 'import os\nos.environ["IRAT_SESSIONS"] = "99"\nos.environ["IRAT_OUT_NAME"] = "phase3_11_99"\n' + text

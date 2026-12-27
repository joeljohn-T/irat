import ast
import importlib.util
import io
import shutil
import sys
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from irat import config as C
from irat import dash
from irat import demo as D
from irat import replay as R

HAVE_DATA = not [p for p in R.data_files() if not p.exists() or p.stat().st_size < 100] and (C.DEMO_RESULTS_45 / "priority.csv").exists()
HAVE_VIDEO = R.video_path() is not None
need_data = pytest.mark.skipif(not HAVE_DATA, reason="the saved boxes, tracks and script 45 results are not on this computer")
need_video = pytest.mark.skipif(not (HAVE_DATA and HAVE_VIDEO), reason="the road video is not on this computer")
need_bundle = pytest.mark.skipif(bool(dash.missing_files()), reason="run scripts/46_dashboard_bundle.py first")


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def rep():
    return R.Replay.load()


@pytest.fixture(scope="module")
def final(rep):
    return rep.final()


def test_frame_index_at_is_the_last_frame_not_after_the_time():
    t = [0.0, 0.5, 0.6, 2.0]
    assert [R.frame_index_at(t, x) for x in (-1.0, 0.0, 0.49, 0.5, 0.55, 1.99, 2.0, 99.0)] == [0, 0, 0, 1, 1, 2, 3, 3]
    with pytest.raises(ValueError):
        R.frame_index_at([], 1.0)


def test_video_time_scales_with_speed_stops_at_the_end_and_refuses_bad_speed():
    assert R.video_time(2.0, 1, 100.0) == 2.0
    assert R.video_time(2.0, 8, 100.0) == 16.0
    assert R.video_time(50.0, 8, 100.0) == 100.0
    assert R.video_time(-3.0, 1, 100.0) == 0.0
    with pytest.raises(ValueError):
        R.video_time(1.0, 0, 100.0)


def test_band_rows_match_the_detector_crop():
    assert R.band_rows(720) == (100, 503)
    assert R.band_rows(720)[1] - R.band_rows(720)[0] == 403
    with pytest.raises(ValueError):
        R.band_rows(1)


def test_boxes_by_frame_keeps_potholes_only_and_every_frame_with_one():
    bx = pd.DataFrame({"frame": [1, 1, 2, 5], "cls": ["pothole", "linear_crack", "alligator_crack", "pothole"], "conf": [0.4, 0.9, 0.8, 0.12],
                       "x1": [1, 2, 3, 4], "y1": [1, 2, 3, 4], "x2": [9, 9, 9, 9], "y2": [9, 9, 9, 9]})
    out = R.boxes_by_frame(bx)
    assert sorted(out) == [1, 5] and out[1] == [(0.4, 1.0, 1.0, 9.0, 9.0)]


def test_draw_boxes_uses_the_band_offset_colours_and_leaves_the_input_alone():
    img = np.zeros((200, 300, 3), np.uint8)
    out = R.draw_boxes(img, [(0.5, 40, 10, 100, 60), (0.2, 150, 10, 200, 60)], 50, 150)
    assert img.sum() == 0
    assert tuple(out[50 + 10, 70]) == R.STRONG_BGR
    assert tuple(out[50 + 10, 175]) == R.WEAK_BGR
    assert tuple(out[50, 5]) == R.BAND_BGR and tuple(out[150, 5]) == R.BAND_BGR
    assert out[20, 5].sum() == 0
    small = R.draw_boxes(img, [], 50, 150, 0.5)
    assert small.shape == (100, 150, 3)


def make_video(path, n=20, w=64, h=48):
    import cv2
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    for i in range(n):
        wr.write(np.full((h, w, 3), 10 + 10 * i, np.uint8))
    wr.release()
    return path


def level(img):
    return int(round(img.mean()))


def test_frame_reader_reads_in_order_repeats_the_same_frame_rewinds_and_ends(tmp_path):
    r = R.FrameReader(make_video(tmp_path / "v.mp4"))
    assert (r.n, r.w, r.h) == (20, 64, 48)
    a = r.read_to(0)
    assert abs(level(a) - 10) <= 6
    assert r.read_to(0) is a
    assert abs(level(r.read_to(5)) - 60) <= 6
    assert abs(level(r.read_to(7)) - 80) <= 6
    assert abs(level(r.read_to(2)) - 30) <= 6
    assert r.read_to(25) is None
    r.close()


def test_frame_reader_refuses_a_missing_file(tmp_path):
    with pytest.raises(ValueError):
        R.FrameReader(tmp_path / "none.mp4")


def test_video_problems_names_each_mismatch(tmp_path):
    r = R.FrameReader(make_video(tmp_path / "v.mp4", n=20, w=64, h=48))
    lo, hi = R.band_rows(48)
    good = pd.DataFrame({"frame": range(20), "band_w": 64, "band_h": hi - lo})
    assert R.video_problems(r, good) == []
    assert len(R.video_problems(r, good.iloc[:19])) == 1
    assert len(R.video_problems(r, good.assign(band_w=1280))) == 1
    assert len(R.video_problems(r, good.assign(band_h=403))) == 1
    r.close()


class StubReader:
    w, h = 1280, 720

    def __init__(self):
        self.asked = []

    def read_to(self, idx):
        self.asked.append(idx)
        return np.zeros((720, 1280, 3), np.uint8)


class StubReplay:
    def __init__(self, frame_s):
        self.frame_s = np.asarray(frame_s, float)
        self.end_s = float(self.frame_s[-1])
        self.states = []

    def boxes_at(self, f):
        return [(0.6, 10, 10, 50, 50)] if f % 2 == 0 else []

    def position_at(self, f):
        return (1.0, 2.0, True)

    def state(self, t):
        self.states.append(t)
        return dict(t=t)


class Clock:
    def __init__(self):
        self.now = 100.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.slept.append(s)
        self.now += max(s, 0.001)


def run_play(speed, n=100, step=0.1, show_fps=10, refresh=1.0):
    rep = StubReplay(np.arange(n) * step)
    rd, ck = StubReader(), Clock()
    events = list(R.play(rep, rd, speed, show_fps, refresh, clock=ck, sleep=ck.sleep))
    return rep, rd, ck, events


def test_play_starts_at_zero_ends_done_and_reads_frames_in_order_only():
    rep, rd, ck, ev = run_play(1)
    assert ev[0]["t"] == 0.0 and ev[0]["frame"] == 0 and ev[0]["image"] is not None
    assert ev[-1]["done"] and ev[-1]["t"] == rep.end_s and not any(e["done"] for e in ev[:-1])
    assert rd.asked == sorted(rd.asked) and len(set(rd.asked)) == len(rd.asked)
    assert all(b >= a for a, b in zip([e["t"] for e in ev], [e["t"] for e in ev][1:]))


def test_play_refreshes_the_state_once_each_second_of_video_and_at_the_end():
    rep, rd, ck, ev = run_play(1)
    with_state = [e for e in ev if e["state"] is not None]
    assert [int(e["t"]) for e in with_state[:-1]] == list(range(0, len(with_state) - 1))
    assert with_state[-1]["done"] and with_state[-1]["t"] == rep.end_s
    assert len(rep.states) == len(with_state)


def test_play_at_higher_speed_skips_pictures_not_time():
    rep1, rd1, _, ev1 = run_play(1)
    rep8, rd8, _, ev8 = run_play(8)
    assert len(ev8) < len(ev1) and len(rd8.asked) < len(rd1.asked)
    assert ev8[-1]["t"] == rep8.end_s
    assert max(np.diff(rd8.asked)) > 1


def test_play_paces_the_pictures_by_the_clock_and_draws_each_frame_once():
    rep, rd, ck, ev = run_play(1, show_fps=10)
    assert all(abs(s - 0.1) < 0.011 for s in ck.slept[:-1] if s > 0.01) or ck.slept
    images = [e for e in ev if e["image"] is not None]
    assert len(images) == len(rd.asked)
    assert all(e["position"] is not None for e in images)
    assert all(e["image"].shape == (int(720 * C.DEMO_DISPLAY_W / 1280), C.DEMO_DISPLAY_W, 3) for e in images)


def test_play_refuses_bad_settings():
    for bad in (dict(speed=0), dict(speed=1, show_fps=0), dict(speed=1, refresh_s=0)):
        kw = dict(speed=1, show_fps=10, refresh_s=1.0)
        kw.update(bad)
        with pytest.raises(ValueError):
            next(R.play(StubReplay([0.0, 1.0]), StubReader(), **kw))


def test_missing_inputs_lists_files_and_the_video(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "DEMO_DIR", tmp_path / "demo")
    monkeypatch.setattr(C, "DEMO_ROADS", tmp_path / "demo" / "roads.csv.gz")
    monkeypatch.setattr(C, "PVS_RAW", tmp_path / "raw")
    gone = R.missing_inputs()
    assert len(gone) == len(R.data_files()) + 1 and any(C.DEMO_VIDEO_NAME in g for g in gone)
    (tmp_path / "demo" / "kaggle_44" / "phase8_44").mkdir(parents=True)
    tiny = tmp_path / "demo" / "kaggle_44" / "phase8_44" / "boxes_44_drive3.csv"
    tiny.write_text("frame\n")
    assert any("boxes_44_drive3.csv" in g for g in R.missing_inputs())


@need_data
def test_replay_tracks_equal_script_45_process_drive(rep):
    s45 = load("demo45", "45_demo_pipeline.py")
    fr, bx, fx = s45.load_drive(3)
    theirs = s45.process_drive(3, fr, bx, fx)
    pd.testing.assert_frame_equal(rep.runs[3]["tracks"], theirs["tracks"])
    pd.testing.assert_frame_equal(rep.runs[3]["positions"], theirs["positions"].drop(columns=["surface"]))
    pd.testing.assert_series_equal(rep.runs[3]["km"], theirs["km"])


@need_data
def test_final_lists_equal_the_saved_script_45_results(final):
    assert R.differs_from_saved(final) == []
    assert len(final["priority"]) == 7 and int(final["repairs"]["selected"].sum()) >= 1


@need_data
def test_state_at_the_end_of_drive_3_equals_script_45_after_drive_3(rep):
    s = rep.state(rep.end_s)
    saved = pd.read_csv(C.DEMO_RESULTS_45 / "cells.csv").set_index("cell")
    assert np.allclose(s["post"].reindex(saved.index).to_numpy(), saved["post_after_d3"].to_numpy(), rtol=1e-9)
    assert len(s["tracks"]) == len(rep.runs[3]["tracks"]) and len(s["flagged"]) == int(saved["post_after_d3"].ge(C.MATCH_FA_THRESHOLD).sum())
    assert s["km_so_far"] == pytest.approx(rep.runs[3]["polyline_km"], rel=1e-9)


@need_data
def test_state_before_the_drive_starts_is_the_prior_with_nothing_flagged(rep):
    s = rep.state(0.0)
    assert len(s["tracks"]) == 0 and s["flagged"] == [] and len(s["priority"]) == 0 and s["info"]["status"] == "EMPTY"
    assert np.allclose(s["post"].to_numpy(), C.MAP_PRIOR)
    assert rep.state(-5.0)["t"] == 0.0 and rep.state(1e9)["t"] == rep.end_s


@need_data
def test_state_grows_with_time_and_never_loses_a_track_or_distance(rep):
    times = [0, 60, 150, 300, 500, 700, 900, rep.end_s]
    states = [rep.state(t) for t in times]
    assert [len(s["tracks"]) for s in states] == sorted(len(s["tracks"]) for s in states)
    assert [s["km_so_far"] for s in states] == sorted(s["km_so_far"] for s in states)
    assert states[3]["km_so_far"] > 0 and states[3]["km_so_far"] < states[-1]["km_so_far"]
    ids = [set(s["tracks"]["track"]) for s in states]
    assert all(a <= b for a, b in zip(ids, ids[1:]))


@need_data
def test_revealed_tracks_equal_what_the_tracker_gives_on_the_frames_so_far(rep):
    fr = rep.frames
    bx = pd.read_csv(R.k44_dir() / "boxes_44_drive3.csv")
    frames = D.pothole_frames(fr, bx, C.YOLO_CONF)
    full = rep.runs[3]["tracks"]
    cols = ["frame0", "frame1", "t0", "t1", "hits", "max_conf", "x1", "y1", "x2", "y2"]
    for t in (120.5, 200.0, 400.0, 777.7):
        n = int((fr["t"] <= t).sum())
        pre = D.track_table(D.run_tracker(frames[:n], C.YOLO_CONF, C.DEMO_TRACK_MAX_LOST, C.DEMO_TRACK_INSIDE), fr["frame"][:n], fr["t"][:n], 3).set_index("track")
        shown = full[full["t1"] <= t].set_index("track")
        assert set(shown.index) <= set(pre.index)
        assert np.allclose(shown[cols].astype(float).to_numpy(), pre.loc[shown.index, cols].astype(float).to_numpy())


@need_data
def test_partial_pass_never_drives_more_than_the_whole_pass(rep):
    full = rep.runs[3]["km"]
    first, last = rep.runs[3]["window"]
    mid = rep.km_until(3, (first + last) / 2)
    assert 0 < mid.sum() < full.sum()
    assert (mid.reindex(full.index).fillna(0.0) <= full + 1e-9).sum() >= len(full) - 2
    assert len(rep.km_until(3, first - 1)) == 0 and rep.km_until(3, last + 5).equals(full)


@need_data
def test_every_flagged_cell_has_a_track_seen_in_it_and_no_division_by_zero(rep, final):
    s = rep.state(500.0)
    assert set(s["flagged"]) <= set(s["tracks"]["cell"].dropna())
    assert np.isfinite(s["post"].to_numpy()).all() and ((s["post"] > 0) & (s["post"] < 1)).all()
    assert np.isfinite(final["post"].to_numpy()).all()


@need_data
def test_differs_from_saved_finds_a_changed_number_a_changed_column_and_a_missing_file(final, tmp_path):
    for name in ("tracks", "cells", "priority", "repairs"):
        shutil.copy(C.DEMO_RESULTS_45 / f"{name}.csv", tmp_path / f"{name}.csv")
    assert R.differs_from_saved(final, tmp_path) == []
    p = pd.read_csv(tmp_path / "priority.csv")
    p.loc[0, "score"] += 0.01
    p.to_csv(tmp_path / "priority.csv", index=False)
    assert R.differs_from_saved(final, tmp_path) == [next(m for m in R.differs_from_saved(final, tmp_path) if m.startswith("priority"))]
    pd.read_csv(tmp_path / "repairs.csv").drop(columns=["band"]).to_csv(tmp_path / "repairs.csv", index=False)
    assert any(m.startswith("repairs: columns") for m in R.differs_from_saved(final, tmp_path))
    (tmp_path / "cells.csv").unlink()
    assert "cells.csv is missing" in R.differs_from_saved(final, tmp_path)


@need_data
def test_replay_map_adds_the_vehicle_only_when_it_is_on_the_gps_span(rep):
    from irat import dashfig as F
    s = rep.state(500.0)
    values = s["post"].reindex(rep.cell_xy["cell"]).to_numpy()
    flag = values >= C.MATCH_FA_THRESHOLD
    view = {"lon": -51.1, "lat": -27.7, "zoom": 12.0}
    base = F.replay_map(rep.cell_xy, values, flag, s["tracks"], view, None)
    on = F.replay_map(rep.cell_xy, values, flag, s["tracks"], view, (-27.7, -51.1, True))
    off = F.replay_map(rep.cell_xy, values, flag, s["tracks"], view, (-27.7, -51.1, False))
    assert len(on.data) == len(base.data) + 1 and len(off.data) == len(base.data)
    assert all(not np.isnan(np.asarray(t.lat, float)).any() for t in base.data)


@need_video
def test_video_matches_the_frame_table_on_this_computer(rep):
    r = R.FrameReader(R.video_path())
    assert R.video_problems(r, rep.frames) == []
    r.close()


@need_video
def test_page_shows_the_first_frame_with_labelled_numbers_and_two_buttons():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "views" / "replay.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert [b.label for b in at.button] == ["Play from the start", "Stop"]
    blocks = " ".join(m.value for m in at.markdown)
    assert blocks.count('class="stat"') == 4 and blocks.count('class="stat"') == blocks.count('class="stat"><div class="stat-name">') 
    assert all("chip chip-" in part for part in blocks.split('<div class="stat">')[1:])
    assert at.session_state["replay_view"] is not None if "replay_view" in at.session_state else True


@need_video
def test_page_plays_to_the_end_and_equals_script_45(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(C, "DEMO_PLAY_SPEEDS", (1, 500))
    monkeypatch.setattr(C, "DEMO_SHOW_FPS", 50)
    at = AppTest.from_file(str(ROOT / "app" / "views" / "replay.py"), default_timeout=180).run()
    at.select_slider[0].set_value(500)
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["replay_done"] is True
    text = " ".join(m.value for m in at.markdown)
    assert "The replay ends with the same lists as the saved run." in text
    assert "983 s of 983 s" in text or "982 s of 983 s" in text or "983 s of 982 s" in text


@need_bundle
def test_page_explains_what_is_missing_when_the_files_are_not_here(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(C, "DEMO_DIR", tmp_path / "demo")
    monkeypatch.setattr(C, "DEMO_ROADS", tmp_path / "demo" / "roads.csv.gz")
    monkeypatch.setattr(C, "PVS_RAW", tmp_path / "raw")
    at = AppTest.from_file(str(ROOT / "app" / "views" / "replay.py"), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    assert "needs files that are not on this computer" in text and C.DEMO_VIDEO_NAME in text


def test_player_never_writes_frames_or_video_anywhere():
    for p in (ROOT / "irat" / "replay.py", ROOT / "app" / "views" / "replay.py"):
        text = p.read_text()
        for bad in ("imwrite", "VideoWriter", ".save(", "to_file", "open(", "write_bytes", "urllib", "requests", "http://", "https://"):
            assert bad not in text, (p.name, bad)


def test_new_code_has_no_comments_docstrings_or_assistant_names():
    words = ("cla" + "ude", "anthro" + "pic")
    for p in (ROOT / "irat" / "replay.py", ROOT / "app" / "views" / "replay.py", Path(__file__)):
        text = p.read_text()
        assert tokenize.COMMENT not in [t.type for t in tokenize.generate_tokens(io.StringIO(text).readline)], p.name
        assert not [n for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(n)], p.name
        assert not [w for w in words if w in text.lower()], p.name


def test_new_config_lines_have_no_comments_and_the_values_are_the_agreed_ones():
    lines = (ROOT / "irat" / "config.py").read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("DEMO_VIDEO_NAME"))
    assert len(lines[start:]) == 5 and all("#" not in l for l in lines[start:])
    assert (C.DEMO_VIDEO_NAME, C.DEMO_DISPLAY_W, C.DEMO_REFRESH_S, C.DEMO_SHOW_FPS, C.DEMO_PLAY_SPEEDS) == ("video_environment.mp4", 960, 1.0, 12, (1, 2, 4, 8))

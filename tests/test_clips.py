import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from irat import clips as P
from irat import config as C
from irat import dash as D
from irat import replay as R

need_saved = pytest.mark.skipif(bool([p for p in P.saved_files() if not p.exists()]), reason="the saved boxes of the tracking test are not on this computer")
need_clips = pytest.mark.skipif(bool(P.missing_inputs()), reason="run scripts/48_pothole_clips.py first")
need_bundle = pytest.mark.skipif(bool(D.missing_files()), reason="run scripts/46_dashboard_bundle.py first")


def load48():
    spec = importlib.util.spec_from_file_location("s48", ROOT / "scripts" / "48_pothole_clips.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def stamp(img):
    cols = img.mean(axis=(0, 2)).reshape(8, -1)[:, 30:90].mean(axis=1)
    return sum(1 << b for b in range(8) if cols[b] > 127)


def toy(potholes=None, saved=None, n=20):
    frames = pd.DataFrame({"clip": "T2", "session": 101, "frame": range(100, 100 + n), "t": 5.0 + 0.1 * np.arange(n), "band_w": 200, "band_h": 160})
    boxes = pd.DataFrame([dict(frame=104 + i, conf=0.6, x1=50 + i, y1=40 + i, x2=90 + i, y2=70 + i) for i in range(4)] + [dict(frame=110, conf=0.5, x1=10, y1=10, x2=30, y2=30)])
    if saved is None:
        saved = pd.DataFrame([dict(track=1, t0=5.4, t1=5.7, frames=4, kind="sure")])
    if potholes is None:
        potholes = pd.DataFrame([dict(pothole_id="a", sure="yes", first_s=5.3, last_s=5.8, place="left", caught="yes"), dict(pothole_id="b", sure="yes", first_s=5.9, last_s=6.2, place="right", caught="no"),
                                 dict(pothole_id="c", sure="no", first_s=6.0, last_s=6.1, place="centre", caught="no"), dict(pothole_id="d", sure="yes", first_s=6.5, last_s=9.0, place="centre", caught="yes")])
    return P.Clip("T2", frames, boxes, saved, potholes)


def test_band_and_small_picture_size_match_the_saved_boxes():
    lo, hi = P.band_rows(3840)
    assert (lo, hi) == (1459, 3187) and hi - lo == 1728
    assert P.small_size(2160, hi - lo) == (960, 768)
    with pytest.raises(ValueError):
        P.band_rows(0)
    with pytest.raises(ValueError):
        P.small_size(0, 10)


def test_state_counts_by_hand():
    c = toy()
    s = c.state(0.0)
    assert (s["clear"], s["found"], s["counted"], s["false"], s["clear_total"]) == (0, 0, 0, 0, 3)
    assert c.state(0.45)["counted"] == 0 and c.state(0.51)["counted"] == 1
    s = c.state(1.25)
    assert (s["clear"], s["found"], len(s["passed"]), s["done"]) == (2, 1, 3, False)
    s = c.state(99.0)
    assert s["done"] and s["t"] == c.end_s and (s["clear"], s["found"]) == (3, 2)


def test_false_detections_are_counted_when_they_end():
    c = toy(saved=pd.DataFrame([dict(track=1, t0=5.4, t1=5.7, frames=4, kind="false")]))
    assert c.state(0.6)["false"] == 0 and c.state(0.71)["false"] == 1


def test_boxes_carry_the_pothole_number_and_loose_boxes_carry_zero():
    c = toy()
    assert [b[0] for b in c.boxes_at(4)] == [1] and [b[0] for b in c.boxes_at(7)] == [1]
    assert [b[0] for b in c.boxes_at(10)] == [0] and c.boxes_at(0) == []


def test_tracks_that_do_not_equal_the_saved_ones_are_refused():
    with pytest.raises(ValueError):
        toy(saved=pd.DataFrame([dict(track=1, t0=5.4, t1=5.8, frames=5, kind="sure")]))
    with pytest.raises(ValueError):
        P.clip_frames("none", pd.DataFrame({"clip": ["T2"], "frame": [1]}))


def test_draw_scales_colours_and_leaves_the_input_alone():
    img = np.zeros((80, 100, 3), np.uint8)
    out = P.draw(img, [(1, 100, 80, 160, 140), (0, 20, 100, 60, 140)], 0.5)
    assert img.sum() == 0 and out.shape == img.shape
    assert tuple(out[70, 65]) == P.COUNTED_BGR and tuple(out[70, 20]) == P.OTHER_BGR
    top = P.draw(img, [(12, 100, 0, 160, 60)], 0.5)
    assert tuple(top[34, 51]) == P.COUNTED_BGR


class Reader:
    w = 100

    def __init__(self):
        self.asked = []

    def read_to(self, i):
        self.asked.append(i)
        return np.zeros((80, 100, 3), np.uint8)


class Clock:
    now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.now += max(s, 0.001)


def test_play_runs_from_start_to_end_in_order_at_every_speed():
    for speed in C.RS_DEMO_SPEEDS:
        c, r, k = toy(), Reader(), Clock()
        ev = list(P.play(c, r, speed, show_fps=10, refresh_s=0.5, clock=k, sleep=k.sleep))
        assert ev[0]["t"] == 0.0 and ev[0]["state"] is not None and ev[0]["image"] is not None
        assert ev[-1]["done"] and ev[-1]["state"]["done"] and not any(e["done"] for e in ev[:-1])
        assert r.asked == sorted(set(r.asked))
        assert k.now == pytest.approx(c.end_s / speed, abs=0.15)
    with pytest.raises(ValueError):
        next(P.play(toy(), Reader(), 0))


@need_saved
@pytest.mark.parametrize("name,found,counted,false", [("T2", 14, 27, 9), ("T1", 11, 42, 7)])
def test_clip_ends_with_the_saved_scores(name, found, counted, false):
    c = P.Clip.load(name)
    s = c.state(c.end_s)
    row = pd.read_csv(C.RS_DEMO_SCORES / "clips_06.csv").set_index("clip").loc[name]
    assert (s["found"], s["clear"], s["counted"], s["false"]) == (found, 15, counted, false)
    assert (row["caught_sure"], row["sure"], row["tracks"], row["false_tracks"]) == (found, 15, counted, false)
    assert row["use"] == "tuning"
    numbers = {b[0] for i in range(len(c.frame_no)) for b in c.boxes_at(i)} - {0}
    assert numbers == set(range(1, counted + 1))
    steps = [c.state(t) for t in range(0, 61, 5)]
    for k in ("found", "clear", "counted", "false"):
        assert [x[k] for x in steps] == sorted(x[k] for x in steps)


@need_saved
def test_score_table_is_the_test_clips_only_and_adds_up():
    t = P.score_rows().set_index("Clip")
    assert t.loc["All six test clips"].tolist() == [68, 33, 40] and t.loc["Good road, no potholes"].tolist() == [0, 0, 0]
    assert (t.iloc[:6].sum() == t.loc["All six test clips"]).all() and len(t) == 8


def test_script_48_cuts_the_right_frames(tmp_path, monkeypatch, capsys):
    import cv2
    src = tmp_path / "video"
    src.mkdir()
    w = cv2.VideoWriter(str(src / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (200, 400))
    for i in range(60):
        w.write(np.repeat(np.repeat(np.array([[255 * (i >> b & 1) for b in range(8)]], np.uint8), 25, axis=1), 400, axis=0)[:, :, None].repeat(3, axis=2))
    w.release()
    boxes, scores = tmp_path / "boxes", tmp_path / "scores"
    boxes.mkdir()
    scores.mkdir()
    lo, hi = P.band_rows(400)
    fr = [dict(clip=c, session=101, frame=f, t=round(f / 10, 3), ok=1, band_w=200, band_h=hi - lo, boxes=0) for c, a in (("T1", 5), ("T2", 30)) for f in range(a, a + 20)]
    pd.DataFrame(fr).to_csv(boxes / "frames_06e.csv", index=False)
    pd.DataFrame(columns=["clip", "session", "frame", "t", "conf", "x1", "y1", "x2", "y2"]).to_csv(boxes / "detections_06e.csv", index=False)
    pd.DataFrame(columns=["clip", "track", "t0", "t1", "frames", "kind"]).to_csv(scores / "tracks_06.csv", index=False)
    pd.DataFrame([dict(clip=c, pothole_id=c, sure="yes", first_s=a, last_s=a + 1, place="left", caught="no") for c, a in (("T1", 1.0), ("T2", 4.0))]).to_csv(scores / "potholes_06.csv", index=False)
    pd.DataFrame(columns=["clip"]).to_csv(scores / "clips_06.csv", index=False)
    for k, v in dict(RS_DEMO_VIDEO_DIR=src, RS_DEMO_BOXES=boxes, RS_DEMO_SCORES=scores, RS_DEMO_DIR=tmp_path / "out", RS_DEMO_FRAME=(200, 400)).items():
        monkeypatch.setattr(C, k, v)
    assert load48().main() == 0
    assert "ALL CHECKS PASSED" in capsys.readouterr().out
    r = R.FrameReader(P.video_file("T2"))
    assert r.n == 20 and r.w == C.DEMO_DISPLAY_W
    assert [stamp(r.read_to(i)) for i in range(20)] == list(range(30, 50))
    clip = P.Clip.load("T2")
    assert P.video_problems(r, clip) == []
    pd.DataFrame(dict(frame=range(20), t=0.0)).to_csv(P.times_file("T2"), index=False)
    assert len(P.video_problems(r, clip)) == 1
    r.close()
    late = pd.read_csv(boxes / "frames_06e.csv")
    late["t"] = late["t"] + 0.5
    late.to_csv(boxes / "frames_06e.csv", index=False)
    assert load48().main() == 1
    assert "PROBLEM  T1: largest time difference" in capsys.readouterr().out


def page():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "app" / "views" / "potholes.py"), default_timeout=120)


@need_bundle
def test_page_says_what_to_run_when_the_clips_are_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RS_DEMO_DIR", tmp_path)
    at = page().run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    assert "48_pothole_clips.py" in text and "T2.mp4" in text and not at.button


@need_clips
@pytest.mark.parametrize("name,line", [("T2", "14 of 15 clear potholes found, 9 false detections"), ("T1", "11 of 15 clear potholes found, 7 false detections")])
def test_page_plays_to_the_end_with_the_saved_scores(monkeypatch, name, line):
    monkeypatch.setattr(C, "RS_DEMO_SPEEDS", (1, 30))
    at = page().run()
    assert not at.exception, [e.value for e in at.exception]
    assert [b.label for b in at.button] == ["Play from the start", "Stop"]
    at.selectbox[0].set_value(name).run()
    at.select_slider[0].set_value(30)
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    assert line in text and "33 of 68" in text and "49%" in text
    for block in [m.value for m in at.markdown if 'class="stat"' in m.value]:
        assert all('class="chip chip-' in part for part in block.split('<div class="stat">')[1:])


def test_the_page_never_saves_or_sends_a_picture():
    for p in (ROOT / "irat" / "clips.py", ROOT / "app" / "views" / "potholes.py"):
        text = p.read_text()
        for bad in ("imwrite", "VideoWriter", ".save(", "to_file", "open(", "write_bytes", "urllib", "requests", "http://", "https://"):
            assert bad not in text, (p.name, bad)

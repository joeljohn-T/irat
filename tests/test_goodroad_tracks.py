"""Phase 4 step 0: script 06f (good-road track eye check). Box list against tracks_12.csv,
track windows, context slots, box scaling and the road band."""
import csv
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rs06f", ROOT / "scripts" / "kaggle" / "06f_goodroad_tracks.py")
f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)
TRACKS_12 = ROOT / "results" / "phase3_12_tracks" / "tracks_12.csv"
LINKS = ROOT / "data" / "raw" / "roadsens4m" / "Video_Links.txt"


def test_three_tracks_eleven_boxes():
    t = f.tracks_from_boxes(f.BOXES)
    assert sorted(t) == [(88, 5), (88, 7), (92, 11)]
    assert [len(t[k]["frames"]) for k in sorted(t)] == [3, 2, 6]
    assert all(b[4] >= 0.30 for b in f.BOXES)                     # tracks start and continue at 0.30


def test_duplicate_frame_rejected():
    with pytest.raises(ValueError):
        f.tracks_from_boxes([f.BOXES[0], f.BOXES[0]])


def test_boxes_match_tracks_12():
    if not TRACKS_12.exists():
        pytest.skip("run script 12 first")
    t = f.tracks_from_boxes(f.BOXES)
    rows = [r for r in csv.DictReader(open(TRACKS_12, encoding="utf-8")) if int(r["session"]) in (88, 92, 100)]
    assert len(rows) == 3
    for r in rows:
        k = (int(r["session"]), int(r["track"]))
        assert t[k]["t0"] == pytest.approx(float(r["t0"])) and t[k]["t1"] == pytest.approx(float(r["t1"]))
        last = t[k]["frames"][max(t[k]["frames"])]
        assert last[5:9] == pytest.approx((float(r["last_x1"]), float(r["last_y1"]), float(r["last_x2"]), float(r["last_y2"])))


def test_drive_ids_match_video_links():
    if not LINKS.exists():
        pytest.skip("Video_Links.txt not on this machine")
    ids = {}
    for r in csv.DictReader(open(LINKS, encoding="utf-8")):
        ids[int(r["session_id"])] = r["video_url"].split("/d/")[1].split("/")[0]
    for s, i in f.DRIVE_ID.items():
        assert ids[s] == i


def test_window_and_slots():
    assert f.window(72.016, 72.116) == pytest.approx((70.516, 73.116))
    assert f.window(0.5, 1.0) == (0.0, 2.0)
    with pytest.raises(ValueError):
        f.window(2.0, 1.0)
    assert f.context_slot(70.516, 70.516, 73.116) == 0
    assert f.context_slot(70.77, 70.516, 73.116) == 1
    assert f.context_slot(73.116, 70.516, 73.116) is None
    assert f.context_slot(70.0, 70.516, 73.116) is None


def test_scale_box_and_band():
    assert f.scale_box((0, 0, 2160, 1728), 2160) == (0, 0, 640, 512)
    with pytest.raises(ValueError):
        f.scale_box((0, 0, 1, 1), 0)
    assert f.road_rows(3840) == (1459, 3187)                     # 1728 rows, as in frames_11.csv
    assert f.turn_for(2160, 3840, 1, 2) == "none"
    assert f.turn_for(3840, 2160, 200, 50) == "cw"


def test_only_downloaded_video_is_deleted(tmp_path):
    v = tmp_path / "88.mp4"
    v.write_bytes(b"x")
    f.delete_if_downloaded(v, "Kaggle input")
    f.delete_if_downloaded(v, "testing")
    assert v.exists()
    f.delete_if_downloaded(v, "Google Drive (gdown)")
    assert not v.exists()

"""Phase 2: script 06c (YOLO11s on RoadSens-4M session 101). Event windows, frame times and zones,
sheet slots, box counting and rates, and the event list against 06b's events.csv."""
import csv
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rs06c", ROOT / "scripts" / "kaggle" / "06c_roadsens_detect.py")
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)
EVENTS_CSV = ROOT / "data" / "processed" / "roadsens4m_check" / "events.csv"


def test_events_match_06b_events_csv():
    if not EVENTS_CSV.exists():
        pytest.skip("run 06b labels first")
    rows = [r for r in csv.DictReader(open(EVENTS_CSV, encoding="utf-8")) if r["session"] == d.SESSION]
    for kind, table in (("pothole", d.POTHOLES), ("bump", d.BUMPS)):
        want = [(int(r["event"]), float(r["start_s"]), float(r["end_s"])) for r in rows if r["kind"] == kind]
        assert table == want


def test_sure_counts():
    assert len(d.SURE_06B) == len(d.POTHOLES) == 20
    assert sum(d.SURE_06B) == 22
    assert sum(1 for x in d.SURE_06B if x) == 12


def test_windows_clip_at_zero_and_reject_backwards():
    assert d.windows([(1, 1.0, 2.0)], before=1.5, after=0.75) == [(1, 0.0, 2.75)]
    assert d.windows([(1, 74.37, 87.87)], before=1.5, after=0.75) == [(1, 72.87, 88.62)]
    assert d.windows([(1, 10.0, 11.0)], before=1, after=1, offset=2.0) == [(1, 7.0, 10.0)]
    with pytest.raises(ValueError):
        d.windows([(1, 5.0, 4.0)])


def test_events_at_overlap_and_edges():
    wins = d.windows(d.POTHOLES)
    # events 3 (141.48-144.99) and 4 (145.51-148.91) overlap after the margins
    assert d.events_at(145.0, wins) == [3, 4]
    assert d.events_at(72.87, wins) == [1]                 # window edge counts
    assert d.events_at(72.86, wins) == []
    assert d.events_at(88.62, wins) == [1]
    assert d.events_at(100.0, wins) == []


def test_zone():
    p, b = [(1, 100.0, 101.0)], [(1, 50.0, 60.0)]
    assert d.zone(96.9, p, b, margin=3) == "normal"
    assert d.zone(97.0, p, b, margin=3) == "near"
    assert d.zone(104.0, p, b, margin=3) == "near"
    assert d.zone(55.0, p, b, margin=3) == "bump"
    assert d.zone(70.0, p, b, margin=3) == "normal"
    assert d.zone(99.0, [(1, 100.0, 101.0)], [(1, 95.0, 105.0)], margin=3) == "near"   # pothole wins over bump


def test_slots_cover_window_and_cap_tiles():
    lo, hi = 0.0, 2.25
    assert d.slot_step(lo, hi) == 0.25
    assert d.slot_of(0.0, lo, hi) == 0
    assert d.slot_of(0.24, lo, hi) == 0
    assert d.slot_of(0.25, lo, hi) == 1
    assert d.slot_of(2.25, lo, hi) == 8                    # end time goes in the last slot, not a new one
    lo, hi = 72.87, 88.62                                  # event 1, 15.75 s long
    used = {d.slot_of(lo + i / 30, lo, hi) for i in range(int((hi - lo) * 30) + 1)}
    assert len(used) <= d.MAX_TILES and min(used) == 0 and max(used) == d.MAX_TILES - 1
    with pytest.raises(ValueError):
        d.slot_step(1, 0)
    with pytest.raises(ValueError):
        d.slot_step(0, 1, step=0)


def test_better_keeps_highest_conf_then_earliest():
    assert d.better(None, 0.0, 1.0)
    assert d.better((0.0, 1.0), 0.4, 1.1)                  # a box beats no box
    assert not d.better((0.5, 1.0), 0.4, 0.9)
    assert not d.better((0.0, 1.0), 0.0, 1.1)              # no box: keep the first frame
    assert d.better((0.0, 1.0), 0.0, 0.9)


def test_road_rows_and_box_to_frame():
    assert d.road_rows(3840) == (1459, 3187)
    assert d.road_rows(100, 0.0, 1.0) == (0, 100)
    with pytest.raises(ValueError):
        d.road_rows(100, 0.5, 0.4)
    assert d.to_frame([10, 20, 30, 40], 1459) == [10.0, 1479.0, 30.0, 1499.0]


def test_rates_and_time_never_divide_by_zero():
    assert d.per_minute(10, 0) is None
    assert d.per_minute(10, 120) == 5.0
    t = [i / 30 for i in range(301)]                       # 10 s at 30 fps
    assert d.seconds_covered(t) == pytest.approx(10.0)
    assert d.seconds_covered(t + [50.0, 50.0 + 1 / 30]) == pytest.approx(10.0 + 0.5 + 1 / 30)   # jump capped
    assert d.seconds_covered([]) == 0 and d.seconds_covered([5.0]) == 0


def test_box_counting_from_frame_rows():
    frames = [dict(t=0.0, zone="normal", pothole_boxes=2), dict(t=0.5, zone="normal", pothole_boxes=0),
              dict(t=1.0, zone="near", pothole_boxes=3), dict(t=1.5, zone="normal", pothole_boxes=1)]
    normal = [f for f in frames if f["zone"] == "normal"]
    assert sum(f["pothole_boxes"] for f in normal) == 3
    assert sum(1 for f in normal if f["pothole_boxes"]) == 2


def test_timing_and_shas():
    t = d.timing([float(i) for i in range(1, 101)])
    assert t["median"] == 50.5 and t["p95"] == 95.0 and t["n"] == 100
    assert t["mean"] == 50.5
    assert d.timing([])["n"] == 0
    js = {"results": [{"model": "yolo11s", "best_pt_sha256": "abc"}], "x": {"best_pt_sha256": "def"}}
    assert d.collect_shas(js) == ["abc", "def"]

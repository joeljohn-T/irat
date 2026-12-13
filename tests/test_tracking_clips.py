"""Phase 2: script 06d (tracking clips and labelling sheets). Clip choice from the labels, the fixed
clip list against data/reference/tracking_clips.csv, window search, tile slots and the road band."""
import csv
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rs06d", ROOT / "scripts" / "kaggle" / "06d_tracking_clips.py")
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)
EVENTS_CSV = ROOT / "data" / "processed" / "roadsens4m_check" / "events.csv"
CLIPS_CSV = ROOT / "data" / "reference" / "tracking_clips.csv"
LINKS = ROOT / "data" / "raw" / "roadsens4m" / "Video_Links.txt"


def test_clip_list_matches_reference_csv():
    rows = list(csv.DictReader(open(CLIPS_CSV, encoding="utf-8")))
    got = [(r["clip"], int(r["session"]), r["use"], float(r["start_s"]), float(r["end_s"])) for r in rows]
    assert got == d.CLIPS
    for r in rows:
        assert r["drive_id"] == d.DRIVE_ID[int(r["session"])]
        assert float(r["sensor_length_s"]) == d.SESSION_LENGTH[int(r["session"])]


def test_clip_list_rebuilds_from_labels():
    if not EVENTS_CSV.exists():
        pytest.skip("run 06b labels first")
    pot, bump = {}, {}
    for r in csv.DictReader(open(EVENTS_CSV, encoding="utf-8")):
        (pot if r["kind"] == "pothole" else bump).setdefault(int(r["session"]), []).append(
            (float(r["start_s"]), float(r["end_s"])))
    assert d.pick_clips(pot, bump, d.SESSION_LENGTH) == d.CLIPS
    assert all(s not in pot for s in d.GOOD_POOL)                 # good-road pool has no pothole label


def test_drive_ids_match_video_links():
    if not LINKS.exists():
        pytest.skip("Video_Links.txt not on this machine")
    ids = {}
    for r in csv.DictReader(open(LINKS, encoding="utf-8")):
        ids[int(r["session_id"])] = r["video_url"].split("/d/")[1].split("/")[0]
    for s, i in d.DRIVE_ID.items():
        assert ids[s] == i


def test_clip_list_rules():
    assert d.check_clip_list(d.CLIPS, d.SESSION_LENGTH, d.DRIVE_ID) == []
    tune = {c[1] for c in d.CLIPS if c[2] == "tuning"}
    test = {c[1] for c in d.CLIPS if c[2] != "tuning"}
    assert tune == {101} and not tune & test                       # split by session
    assert len([c for c in d.CLIPS if c[2] == "test"]) == 6 == len({c[1] for c in d.CLIPS if c[2] == "test"})
    assert all(abs((b - a) - d.CLIP_S) < 1e-9 for _, _, _, a, b in d.CLIPS)
    bad = d.CLIPS + [("T1", 89, "test", 0.0, 60.0)]
    assert any("repeat" in x for x in d.check_clip_list(bad, d.SESSION_LENGTH, d.DRIVE_ID))
    bad = [("T1", 101, "tuning", 0.0, 60.0), ("X1", 101, "test", 100.0, 160.0)]
    assert any("both tuning and test" in x for x in d.check_clip_list(bad, d.SESSION_LENGTH, d.DRIVE_ID))
    bad = [("T1", 101, "tuning", 0.0, 60.0), ("T2", 101, "tuning", 59.0, 119.0)]
    assert any("overlap" in x for x in d.check_clip_list(bad, d.SESSION_LENGTH, d.DRIVE_ID))
    bad = [("X1", 103, "test", 100.0, 160.0)]                      # session 103 is 132.3 s long
    assert any("outside" in x for x in d.check_clip_list(bad, d.SESSION_LENGTH, d.DRIVE_ID))
    assert any("no Drive id" in x for x in d.check_clip_list([("X1", 94, "test", 0.0, 60.0)], d.SESSION_LENGTH, d.DRIVE_ID))


def test_covered():
    ev = [(10.0, 20.0), (30.0, 35.0)]
    assert d.covered(ev, 0, 100) == 15.0
    assert d.covered(ev, 15, 32) == 7.0
    assert d.covered(ev, 20, 30) == 0.0                            # touching edges add nothing
    assert d.covered([], 0, 60) == 0.0
    with pytest.raises(ValueError):
        d.covered(ev, 5, 4)


def test_best_window():
    ev = [(100.0, 130.0)]
    assert d.best_window(ev, 300.0) == (70.0, 130.0)               # earliest of the tied windows
    assert d.best_window(ev, 300.0, most=False) == (0.0, 60.0)
    assert d.best_window(ev, 300.0, avoid=[(70.0, 130.0)]) == (0.0, 60.0)      # nothing left: earliest
    two = [(100.0, 130.0), (200.0, 215.0)]
    assert d.best_window(two, 300.0, avoid=[(70.0, 130.0)]) == (155.0, 215.0)
    assert d.best_window(two, 300.0, avoid=[(10.0, 70.0)]) == (70.0, 130.0)    # touching is not overlap
    assert d.best_window([], 40.0) == (0.0, 40.0)                  # short session: the whole session
    assert d.best_window(ev, 160.3) == (70.0, 130.0)
    with pytest.raises(ValueError):
        d.best_window(ev, 0.0)
    with pytest.raises(ValueError):
        d.best_window(ev, 60.0, avoid=[(0.0, 60.0)])


def test_pick_clips_is_fixed_by_seed():
    lengths = {s: 200.0 for s in d.TEST_POOL + d.GOOD_POOL + [d.TUNING_SESSION]}
    pot = {s: [(50.0, 70.0)] for s in d.TEST_POOL + [d.TUNING_SESSION]}
    a = d.pick_clips(pot, {}, lengths)
    assert a == d.pick_clips(pot, {}, lengths)
    assert a != d.pick_clips(pot, {}, lengths, seed=7)
    assert [c[0] for c in a] == ["T1", "T2", "X1", "X2", "X3", "X4", "X5", "X6", "G1"]
    assert {c[1] for c in a if c[2] == "test"} == {89, 90, 95, 96, 97, 103}


def test_slots():
    st = d.slot_times(141.5, 201.5)
    assert len(st) == 240 and st[0] == 141.5 and st[-1] == 201.25
    assert d.slot_of(141.5, 141.5, 201.5) == 0
    assert d.slot_of(141.749, 141.5, 201.5) == 0
    assert d.slot_of(141.75, 141.5, 201.5) == 1
    assert d.slot_of(201.49, 141.5, 201.5) == 239
    assert d.slot_of(201.5, 141.5, 201.5) is None                  # end is outside
    assert d.slot_of(141.4, 141.5, 201.5) is None
    frames = [141.5 + i / 30 for i in range(1800)]                 # 30 fps fills every slot
    assert {d.slot_of(t, 141.5, 201.5) for t in frames} == set(range(240))
    with pytest.raises(ValueError):
        d.slot_times(5.0, 5.0)


def test_sheets_road_band_and_sessions():
    assert d.sheet_groups(240) == [(i, i + 6) for i in range(0, 240, 6)]
    assert d.sheet_groups(7) == [(0, 6), (6, 7)]
    assert d.sheet_groups(0) == []
    assert d.road_rows(3840) == (1459, 3187)                       # same band as 06c
    with pytest.raises(ValueError):
        d.road_rows(100, 0.5, 0.4)
    by = d.clips_by_session(d.CLIPS)
    assert list(by) == sorted(by) and [c[0] for c in by[101]] == ["T1", "T2"]
    assert sum(len(v) for v in by.values()) == 9 and len(by) == 8

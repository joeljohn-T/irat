"""Phase 2: script 06 (tracking). Tracker (irat/tracking.py), matching and scoring rules, the
tuning guard (test clips never used for tuning), label checks, the 06e/06d frame join, and the
pure functions of the Kaggle pass (scripts/kaggle/06e_tracking_detect.py)."""
import csv
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import tracking as tk  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s06 = load("s06", ROOT / "scripts" / "06_tracking.py")
s06e = load("s06e", ROOT / "scripts" / "kaggle" / "06e_tracking_detect.py")
LABELS = ROOT / "data" / "reference" / "tracking_labels.csv"
CLIPS_CSV = ROOT / "data" / "reference" / "tracking_clips.csv"


def moving(n, start=0, x=900, y0=100, step=8, w=120, h=60, score=0.6, fps=30.0):
    """n frames of one box sliding down the band (a pothole coming closer)."""
    return [(start + i, (start + i) / fps, [((x, y0 + i * step, x + w, y0 + i * step + h), score)]) for i in range(n)]


# ---------------------------------------------------------------- geometry
def test_iou():
    a = [(0, 0, 10, 10)]
    assert tk.iou_matrix(a, [(0, 0, 10, 10)])[0, 0] == pytest.approx(1.0)
    assert tk.iou_matrix(a, [(5, 0, 15, 10)])[0, 0] == pytest.approx(50 / 150)
    assert tk.iou_matrix(a, [(20, 20, 30, 30)])[0, 0] == 0.0
    assert tk.iou_matrix(a, []).shape == (1, 0)
    assert tk.iou_matrix([(0, 0, 0, 0)], [(0, 0, 0, 0)])[0, 0] == 0.0      # zero area: no division by zero


def test_place_of_thirds():
    assert tk.place_of(0, 2160) == "left"
    assert tk.place_of(719.9, 2160) == "left"
    assert tk.place_of(720, 2160) == "centre"
    assert tk.place_of(1440, 2160) == "right"
    assert tk.place_of(2160, 2160) == "right"                              # right edge stays right
    assert tk.place_of(-5, 2160) == "left"
    with pytest.raises(ValueError):
        tk.place_of(10, 0)


def test_match_respects_threshold():
    import numpy as np
    cost = np.array([[0.1, 0.9], [0.95, 0.85]])
    pairs, fr, fc = tk.match(cost, 0.8)
    assert pairs == [(0, 0)] and fr == [1] and fc == [1]
    assert tk.match(np.zeros((0, 3)), 0.8) == ([], [], [0, 1, 2])


def test_kalman_round_trip_and_follow():
    kf = tk.Kalman()
    box = (100, 200, 220, 260)
    m, p = kf.start(box)
    assert kf.to_box(m) == pytest.approx(box)
    for i in range(1, 6):                              # moving 10 px down per frame
        m, p = kf.predict(m, p)
        m, p = kf.update(m, p, (100, 200 + 10 * i, 220, 260 + 10 * i))
    m, p = kf.predict(m, p)
    assert kf.to_box(m)[1] == pytest.approx(260, abs=6)  # predicts the next step roughly
    with pytest.raises(ValueError):
        kf.to_xyah((0, 5, 10, 5))


# ---------------------------------------------------------------- tracker
def test_one_moving_box_is_one_track():
    tr = tk.bytetrack(moving(40))
    assert len(tr) == 1 and tr[0]["frames"] == 40
    assert tr[0]["t0"] == 0 and tr[0]["t1"] == pytest.approx(39 / 30)


def test_weak_boxes_only_continue_a_track():
    fr = moving(10, score=0.6) + moving(10, start=10, y0=180, score=0.2)
    assert tk.bytetrack(fr, low=0.10)[0]["frames"] == 20                   # continued on 0.2 boxes
    assert tk.bytetrack(fr, low=0.30)[0]["frames"] == 10                   # not used when low = 0.30
    assert tk.bytetrack(moving(20, score=0.2), low=0.10) == []             # weak boxes never start one


def test_single_frame_box_is_not_a_track_but_first_frame_is():
    fr = [(0, 0.0, [])] + [(1, 1 / 30, [((0, 0, 50, 50), 0.9)])] + [(i, i / 30, []) for i in range(2, 10)]
    assert tk.bytetrack(fr) == []                                          # never confirmed
    fr = [(0, 0.0, [((0, 0, 50, 50), 0.9)])] + [(i, i / 30, []) for i in range(1, 5)]
    assert len(tk.bytetrack(fr)) == 1                                      # first frame of a clip: confirmed


def test_gap_shorter_than_max_lost_keeps_the_track():
    fr = moving(10)
    fr += [(i, i / 30, []) for i in range(10, 20)]                         # 10 empty frames
    fr += [(i, i / 30, [((900, 100 + i * 8, 1020, 160 + i * 8), 0.6)]) for i in range(20, 30)]
    assert len(tk.bytetrack(fr, max_lost=30)) == 1
    assert len(tk.bytetrack(fr, max_lost=5)) == 2


def test_two_potholes_side_by_side_are_two_tracks():
    a, b = moving(20, x=100), moving(20, x=1800)
    fr = [(f, t, da + db) for (f, t, da), (_, _, db) in zip(a, b)]
    tr = tk.bytetrack(fr)
    assert len(tr) == 2
    assert sorted(tk.track_place(x["boxes"], 2160) for x in tr) == ["left", "right"]


def test_tracker_input_checks():
    with pytest.raises(ValueError):
        tk.bytetrack(moving(3), high=0.3, low=0.4)
    with pytest.raises(ValueError):
        tk.bytetrack([(5, 0.0, []), (5, 0.03, [])])


def test_track_place_majority_and_tie():
    L, C = (0, 0, 100, 50), (1000, 0, 1100, 50)
    assert tk.track_place([L, L, C], 2160) == "left"
    assert tk.track_place([L, (1000, 0, 1100, 90)], 2160) == "centre"      # tie: lowest box (nearest) wins
    with pytest.raises(ValueError):
        tk.track_place([], 2160)


def test_confirm_within_lets_a_flickering_box_count():
    on = lambda i: (i, i / 30, [((900, 100 + 8 * i, 1020, 160 + 8 * i), 0.6)])
    off = lambda i: (i, i / 30, [])
    fr = [off(0), on(1), off(2), on(3), off(4), on(5)] + [off(i) for i in range(6, 12)]
    assert tk.bytetrack(fr, confirm_within=1) == []                         # never seen on two frames in a row
    tr = tk.bytetrack(fr, confirm_within=2)
    assert len(tr) == 1 and tr[0]["frames"] == 3
    with pytest.raises(ValueError):
        tk.bytetrack(fr, confirm_within=0)


def near_car(n=6):
    """A small box that jumps 45 px down and 15 px right per frame, as a pothole close to the car does:
    the plain overlap between two frames is about 0.2."""
    return [(0, 0.0, [])] + [(i, i / 30, [((900 + 15 * i, 900 + 45 * i, 1070 + 15 * i, 972 + 45 * i), 0.7)])
                             for i in range(1, n + 1)]


def test_buffered():
    assert tk.buffered([(10, 20, 110, 70)], 0) == [(10, 20, 110, 70)]
    assert tk.buffered([(10, 20, 110, 70)], 0.5) == [(-40, -5, 160, 95)]
    assert tk.buffered([], 0.5) == []
    with pytest.raises(ValueError):
        tk.buffered([(0, 0, 1, 1)], -0.1)


def test_fast_box_is_confirmed_only_with_an_easier_new_track_match():
    a, b = near_car()[1][2][0][0], near_car()[2][2][0][0]
    assert 0.15 < tk.iou_matrix([a], [b])[0, 0] < 0.30                       # below what a new track needs
    assert tk.bytetrack(near_car()) == []                                    # plain rule: never confirmed
    assert len(tk.bytetrack(near_car(), match_new=0.9)) == 1
    assert len(tk.bytetrack(near_car(), new_buffer=0.5)) == 1


def test_drop_inside():
    big, small, apart = (0, 0, 100, 100), (10, 10, 40, 40), (500, 0, 600, 100)
    assert tk.drop_inside([(big, 0.5), (small, 0.4), (apart, 0.3)]) == [(big, 0.5), (apart, 0.3)]
    assert tk.drop_inside([(big, 0.4), (small, 0.5)]) == [(big, 0.4), (small, 0.5)]   # stronger small box kept
    half = (50, 0, 150, 100)                                                       # 50% inside: kept
    assert len(tk.drop_inside([(big, 0.5), (half, 0.4)])) == 2
    same = [(big, 0.5), (big, 0.5)]
    assert tk.drop_inside(same) == [(big, 0.5)]                                    # exact copy: one kept
    assert tk.drop_inside([]) == []
    with pytest.raises(ValueError):
        tk.drop_inside([(big, 0.5)], frac=0)


def test_track_places():
    assert tk.track_places([(0, 0, 100, 50), (1000, 0, 1100, 50), (10, 0, 90, 50)], 2160) == {"left", "centre"}
    with pytest.raises(ValueError):
        tk.track_places([], 2160)


# ---------------------------------------------------------------- matching and scoring
def test_overlap():
    assert tk.overlap_s(1, 2, 1.5, 3) == pytest.approx(0.5)
    assert tk.overlap_s(1, 2, 2.2, 3) is None
    assert tk.overlap_s(1, 2, 2.2, 3, tol=0.25) == pytest.approx(0.05)
    assert tk.overlap_s(1, 1, 1, 2) == 0.0                                 # one instant still touches
    with pytest.raises(ValueError):
        tk.overlap_s(2, 1, 0, 3)


POT = [dict(pothole_id="X1-01", first_s=10.0, last_s=11.0, place="left", sure=True),
       dict(pothole_id="X1-02", first_s=10.5, last_s=12.0, place="left", sure=False),
       dict(pothole_id="X1-03", first_s=20.0, last_s=21.0, place="right", sure=True)]


def test_assign_time_and_place():
    tr = [dict(id=1, t0=9.0, t1=10.6, place="left"),        # longer overlap with X1-01
          dict(id=2, t0=11.2, t1=12.5, place="left"),       # only X1-02 (unsure)
          dict(id=3, t0=20.2, t1=20.8, place="left"),       # wrong place for X1-03
          dict(id=4, t0=30.0, t1=31.0, place="right")]      # nothing
    a = tk.assign(tr, POT)
    assert a == {1: "X1-01", 2: "X1-02", 3: None, 4: None}
    assert tk.assign(tr, POT, use_place=False)[3] == "X1-03"


def test_assign_any_place_rule():
    tr = [dict(id=1, t0=20.2, t1=20.8, place="left", places={"left", "right"})]
    assert tk.assign(tr, POT)[1] is None                                       # majority third: left
    assert tk.assign(tr, POT, place_rule="any")[1] == "X1-03"                  # one box was right
    with pytest.raises(ValueError):
        tk.assign(tr, POT, place_rule="nearest")


def test_assign_tie_prefers_sure():
    pot = [dict(pothole_id="A", first_s=0, last_s=1, place="left", sure=False),
           dict(pothole_id="B", first_s=0, last_s=1, place="left", sure=True)]
    assert tk.assign([dict(id=1, t0=0, t1=1, place="left")], pot) == {1: "B"}


def test_score_clip():
    tr = [dict(id=i) for i in range(1, 6)]
    a = {1: "X1-01", 2: "X1-01", 3: "X1-02", 4: None, 5: None}
    s = tk.score_clip(tr, POT, a)
    assert (s["sure"], s["unsure"], s["caught_sure"], s["missed_sure"]) == (2, 1, 1, 1)
    assert (s["false_tracks"], s["tracks_on_unsure"], s["duplicate_tracks"]) == (2, 1, 1)
    assert s["duplicates_per_caught"] == 1.0 and s["recall"] == 0.5
    assert s["count_error"] == 3 and s["outside_range"] == 2               # 5 tracks vs range 2..3
    with pytest.raises(ValueError):
        tk.score_clip(tr, POT, {1: "nope"})


def test_good_road_clip_every_track_false_and_no_division_by_zero():
    tr = [dict(id=1), dict(id=2)]
    s = tk.score_clip(tr, [], tk.assign([dict(id=1, t0=0, t1=1, place="left"),
                                         dict(id=2, t0=3, t1=4, place="right")], []))
    assert s["false_tracks"] == 2 and s["recall"] is None and s["duplicates_per_caught"] is None
    assert s["count_error_rel"] is None and s["outside_range"] == 2
    assert tk.ratio(3, 0) is None


def test_add_up():
    a = tk.score_clip([dict(id=1)], POT, {1: "X1-01"})
    b = tk.score_clip([dict(id=1)], POT[:1], {1: None})
    t = tk.add_up([a, b])
    assert t["sure"] == 3 and t["caught_sure"] == 1 and t["false_tracks"] == 1
    assert t["recall"] == pytest.approx(1 / 3)


def test_baseline_count():
    assert tk.baseline_count([[0.5, 0.2], [], [0.3, 0.31, 0.29]], 0.30) == 3


# ---------------------------------------------------------------- tuning guard
def test_choose_low_only_on_tuning_clips():
    uses = {"T1": "tuning", "T2": "tuning", "X1": "test", "G1": "test_good_road"}
    good = tk.score_clip([dict(id=1)], POT[:1], {1: "X1-01"})               # cost 0
    bad = tk.score_clip([dict(id=1)], POT[:1], {1: None})                   # cost 2
    low, cost = tk.choose_low({0.1: {"T1": bad, "T2": good}, 0.2: {"T1": good, "T2": good},
                               0.3: {"T1": good, "T2": good}}, uses)
    assert low == 0.3 and cost[0.1] == 2                                    # tie goes to the higher value
    for clip in ("X1", "G1", "ZZ"):
        with pytest.raises(ValueError):
            tk.choose_low({0.1: {"T1": good, clip: good}}, uses)
    with pytest.raises(ValueError):
        tk.choose_low({}, uses)


def test_choose_setting_only_on_tuning_clips_and_tie_goes_first():
    uses = {"T1": "tuning", "T2": "tuning", "X1": "test"}
    good = tk.score_clip([dict(id=1)], POT[:1], {1: "X1-01"})
    bad = tk.score_clip([dict(id=1)], POT[:1], {1: None})
    best, cost = tk.choose_setting({"simple": {"T1": good}, "fancy": {"T1": good}, "worse": {"T1": bad}}, uses)
    assert best == "simple" and cost["worse"] == 2
    with pytest.raises(ValueError):
        tk.choose_setting({"a": {"T1": good, "X1": good}}, uses)
    with pytest.raises(ValueError):
        tk.choose_setting({}, uses)


def test_settings_list_starts_with_run_1_rules():
    assert s06.SETTINGS[0] == ("run 1 rules", False, "majority", 1, 0.7, 0.0)
    assert s06.SETTINGS[4] == ("inside filter + any third", True, "any", 1, 0.7, 0.0)   # run 2's choice
    assert len({x[0] for x in s06.SETTINGS}) == len(s06.SETTINGS)
    assert len({x[1:] for x in s06.SETTINGS}) == len(s06.SETTINGS)          # no setting listed twice


# ---------------------------------------------------------------- end to end on one fake clip
def test_run_clip_catches_a_labelled_pothole():
    fr = moving(30, start=300, x=100)                                       # left third, 10.0-10.97 s
    s06.MAX_LOST = 30
    tracks, assigned, s = s06.run_clip(fr, POT, 2160, low=0.10)
    assert len(tracks) == 1 and tracks[0]["place"] == "left"
    assert assigned[tracks[0]["id"]] == "X1-01"
    assert (s["caught_sure"], s["missed_sure"], s["false_tracks"]) == (1, 1, 0)


# ---------------------------------------------------------------- labels and joins
def clip_map():
    rows = list(csv.DictReader(open(CLIPS_CSV, encoding="utf-8")))
    return {r["clip"]: (int(r["session"]), r["use"], float(r["start_s"]), float(r["end_s"])) for r in rows}


def test_hand_labels_pass_checks_and_counts():
    labels = list(csv.DictReader(open(LABELS, encoding="utf-8")))
    clips = clip_map()
    assert s06.check_labels(labels, clips) == []
    test = [r for r in labels if clips[r["clip"]][1] == "test"]
    assert sum(r["sure"] == "yes" for r in test) == 68 and sum(r["sure"] == "no" for r in test) == 71
    assert not [r for r in labels if r["clip"] == "G1"]


def test_check_labels_catches_problems():
    clips = clip_map()
    bad = [dict(clip="X1", session="89", pothole_id="X1-01", first_s="100", last_s="101", place="left", sure="yes"),
           dict(clip="X1", session="89", pothole_id="X1-01", first_s="120", last_s="119", place="mid", sure="maybe"),
           dict(clip="G1", session="100", pothole_id="G1-01", first_s="40", last_s="41", place="left", sure="yes")]
    out = " ".join(s06.check_labels(bad, clips))
    for word in ("outside", "repeated", "place", "sure", "good-road"):
        assert word in out


def test_join_frames():
    e = [dict(clip="T1", frame="5", t="1.000"), dict(clip="T1", frame="6", t="1.033")]
    d = [dict(clip="T1", frame="5", t="1.000"), dict(clip="T1", frame="6", t="1.040"), dict(clip="T1", frame="7", t="1.07")]
    only_e, only_d, off = s06.join_frames(e, d)
    assert only_e == [] and only_d == [("T1", 7)] and off == [("T1", 6)]


def test_clip_frames_keeps_empty_frames_and_refuses_stray_boxes():
    frames = [dict(clip="T1", frame=str(i), t=str(i / 30), ok="1") for i in range(3)]
    dets = [dict(clip="T1", frame="1", conf="0.5", x1="0", y1="0", x2="10", y2="10")]
    out = s06.clip_frames(frames, dets, "T1")
    assert [len(d) for _, _, d in out] == [0, 1, 0]
    with pytest.raises(ValueError):
        s06.clip_frames(frames, dets + [dict(clip="T1", frame="9", conf="0.5", x1="0", y1="0", x2="1", y2="1")], "T1")


# ---------------------------------------------------------------- Kaggle pass (06e) pure functions
def test_06e_clip_list_matches_reference_csv():
    assert [(c, *v) for c, v in clip_map().items()] == [tuple(c) for c in s06e.CLIPS]
    rows = list(csv.DictReader(open(CLIPS_CSV, encoding="utf-8")))
    for r in rows:
        assert s06e.DRIVE_ID[int(r["session"])] == r["drive_id"]


def test_06e_output_folder_per_image_size():
    assert s06e.out_name(640) == "phase2_06e"                     # first run keeps its folder
    assert s06e.out_name(960) == "phase2_06e_960"
    assert s06e.DETECT_IMGSZ == 640                               # default unchanged
    for bad in (0, -32, 1000):
        with pytest.raises(ValueError):
            s06e.out_name(bad)


def test_06_reads_640_boxes_by_default():
    assert s06.IMGSZ == 640 and s06.DET_DIR.name == "phase2_06e" and s06.OUT.name == "phase2_06_run3"


def test_06e_clips_at_same_rule_as_06d():
    clips = [("A", 1, "test", 10.0, 20.0), ("B", 1, "test", 20.0, 30.0)]
    assert [c[0] for c in s06e.clips_at(9.99, clips)] == []
    assert [c[0] for c in s06e.clips_at(10.0, clips)] == ["A"]
    assert [c[0] for c in s06e.clips_at(20.0, clips)] == ["B"]                # end is not inside
    assert [c[0] for c in s06e.clips_at(30.0, clips)] == []


def test_06e_turn_and_band_as_06d():
    s06d = load("s06d", ROOT / "scripts" / "kaggle" / "06d_tracking_clips.py")
    for args in [(2160, 3840, 1, 2), (3840, 2160, 200, 50), (3840, 2160, 50, 200)]:
        assert s06e.turn_for(*args) == s06d.turn_for(*args)
    assert s06e.road_rows(3840) == s06d.road_rows(3840) == (1459, 3187)
    assert s06e.DETECT_FLOOR <= s06.LOW and s06.HIGH == s06.LOW == 0.30

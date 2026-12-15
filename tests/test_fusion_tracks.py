"""Phase 3 fusion: script 12 (tracker on whole drives). Pure functions, the settings against script 06's
saved choice, and a whole run on small made-up script 11 files."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ft12", ROOT / "scripts" / "12_fusion_tracks.py")
f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)

BOX = (100.0, 800.0, 200.0, 900.0)


def frame_rows(session, n, width=2160, bad=()):
    return [dict(clip=f"S{session}", session=session, frame=i, t=round(i / 30, 3), ok=0 if i in bad else 1,
                 band_w="" if i in bad else width, band_h="" if i in bad else 1728, boxes=0) for i in range(n)]


def det_row(session, frame, conf, box=BOX):
    return dict(clip=f"S{session}", session=session, frame=frame, t=round(frame / 30, 3), conf=conf,
                x1=box[0], y1=box[1], x2=box[2], y2=box[3])


# ---------------- settings ----------------
def test_settings_are_the_chosen_06_setting():
    assert f.HIGH == f.LOW == 0.30 and f.INSIDE_FRAC == 0.7 and f.MAX_LOST == 30
    assert f.CONFIRM_WITHIN == 1 and f.MATCH_NEW == 0.7 and f.NEW_BUFFER == 0.0


def test_settings_equal_saved_06_summary():
    if not f.SUMMARY_06.exists():
        pytest.skip("summary_06.json is not in Git")
    sm = json.loads(f.SUMMARY_06.read_text())
    assert sm["setting_chosen"] == f.SETTING_NAME
    row = next(x for x in sm["settings"] if x[0] == f.SETTING_NAME)
    assert row == [f.SETTING_NAME, True, "any", f.CONFIRM_WITHIN, f.MATCH_NEW, f.NEW_BUFFER]
    assert (sm["high"], sm["low"], sm["inside_frac"], sm["max_lost"]) == (f.HIGH, f.LOW, f.INSIDE_FRAC, f.MAX_LOST)


# ---------------- grouping ----------------
def test_group_by_session_skips_bad_frames_and_counts_them():
    fr, bx, w, bad = f.group_by_session(frame_rows(88, 5, bad=(2,)), [det_row(88, 3, 0.5)])
    assert [x[0] for x in fr[88]] == [0, 1, 3, 4]
    assert bad == {88: 1} and w == {88: 2160}
    assert bx[88][3] == [(BOX, 0.5)]


def test_stray_box_on_unread_frame_raises():
    with pytest.raises(ValueError, match="not read"):
        f.group_by_session(frame_rows(88, 5, bad=(2,)), [det_row(88, 2, 0.5)])
    with pytest.raises(ValueError):
        f.group_by_session(frame_rows(88, 5), [det_row(88, 99, 0.5)])


def test_frame_list_keeps_frames_without_boxes():
    fr, bx, _, _ = f.group_by_session(frame_rows(88, 4), [det_row(88, 1, 0.5)])
    fl = f.frame_list(fr[88], bx[88])
    assert [len(x[2]) for x in fl] == [0, 1, 0, 0]


def test_check_frame_order_counts_problems():
    assert f.check_frame_order([(0, 0.0), (1, 0.03), (2, 0.06)]) == (0, 0)
    assert f.check_frame_order([(0, 0.0), (0, 0.03), (2, 0.06)]) == (1, 0)
    assert f.check_frame_order([(0, 0.0), (1, 0.05), (2, 0.04)]) == (0, 1)
    assert f.check_frame_order([]) == (0, 0)


# ---------------- tracking ----------------
def one_pothole(first, last, conf=0.6, n_frames=60, session=88):
    fr, bx, w, _ = f.group_by_session(frame_rows(session, n_frames),
                                      [det_row(session, i, conf) for i in range(first, last + 1)])
    return f.frame_list(fr[session], bx[session]), w[session]


def test_one_pothole_gives_one_track_with_its_times_and_place():
    fl, w = one_pothole(10, 19, conf=0.6)
    rows = f.track_session(fl, w)
    assert len(rows) == 1
    r = rows[0]
    assert r["frames"] == 10 and r["t0"] == round(10 / 30, 3) and r["t1"] == round(19 / 30, 3)
    assert r["max_score"] == 0.6 and r["mean_score"] == 0.6
    assert r["place"] == "left"                                   # box centre x = 150 of 2160
    assert (r["last_x1"], r["last_y2"], r["band_w"]) == (100.0, 900.0, 2160)


def test_single_frame_box_gives_no_track():
    fl, w = one_pothole(10, 10)
    assert f.track_session(fl, w) == []


def test_weak_boxes_below_030_never_make_a_track():
    fl, w = one_pothole(10, 25, conf=0.2)
    assert f.track_session(fl, w) == []


def test_gap_longer_than_max_lost_makes_two_tracks_and_short_gap_one():
    fr, bx, w, _ = f.group_by_session(frame_rows(88, 200), [det_row(88, i, 0.5) for i in list(range(5, 10)) + list(range(20, 25))])
    assert len(f.track_session(f.frame_list(fr[88], bx[88]), w[88])) == 1        # 10 frames gap < 30
    fr, bx, w, _ = f.group_by_session(frame_rows(88, 200), [det_row(88, i, 0.5) for i in list(range(5, 10)) + list(range(60, 65))])
    assert len(f.track_session(f.frame_list(fr[88], bx[88]), w[88])) == 2        # 50 frames gap > 30


def test_box_inside_stronger_box_does_not_start_a_second_track():
    big = (100.0, 800.0, 300.0, 1000.0)
    small = (150.0, 850.0, 200.0, 900.0)
    dets = [det_row(88, i, 0.8, big) for i in range(10, 20)] + [det_row(88, i, 0.4, small) for i in range(10, 20)]
    fr, bx, w, _ = f.group_by_session(frame_rows(88, 60), dets)
    assert len(f.track_session(f.frame_list(fr[88], bx[88]), w[88])) == 1


# ---------------- box match against 06e ----------------
def test_box_match_share_exact_and_within_tolerance():
    old = {1: [(BOX, 0.5)], 2: [(BOX, 0.4)]}
    assert f.box_match_share(old, old) == (2, 2)
    near = {1: [((101.0, 801.0, 199.0, 901.0), 0.51)], 2: [(BOX, 0.4)]}
    assert f.box_match_share(old, near) == (2, 2)


def test_box_match_share_outside_tolerance_or_missing_frame():
    old = {1: [(BOX, 0.5)], 2: [(BOX, 0.4)]}
    far = {1: [((110.0, 800.0, 200.0, 900.0), 0.5)]}                # 10 px off, frame 2 missing
    assert f.box_match_share(old, far) == (0, 2)
    off_conf = {1: [(BOX, 0.6)]}
    assert f.box_match_share({1: [(BOX, 0.5)]}, off_conf) == (0, 1)


def test_box_match_uses_each_new_box_once_and_ignores_weak_old_boxes():
    old = {1: [(BOX, 0.5), (BOX, 0.5), (BOX, 0.1)]}
    new = {1: [(BOX, 0.5)]}
    assert f.box_match_share(old, new) == (1, 2)                     # the 0.1 box is not counted at all


def test_box_match_with_no_boxes_does_not_divide():
    assert f.box_match_share({}, {}) == (0, 0)
    assert f.share(0, 0) != f.share(0, 0)                            # nan, no exception
    assert f.share(1, 4) == 0.25


# ---------------- whole run on small made-up files ----------------
def make_run(tmp_path, monkeypatch, sessions, sess_overrides=None, boxes_for=None, with_06e=True):
    from irat import config
    monkeypatch.setattr(config, "FUSION_SESSIONS", tuple(sessions))
    monkeypatch.setattr(config, "FUSION_NO_VIDEO", ())
    d11 = tmp_path / "11"
    d11.mkdir()
    fr, de, sr = [], [], []
    for s in sessions:
        rows = frame_rows(s, 100)
        dets = [det_row(s, i, 0.55) for i in range(30, 40)] if (boxes_for is None or s in boxes_for) else []
        fr += rows
        de += dets
        sr.append(dict(session=s, frames_read=100, boxes=len(dets)))
    if sess_overrides:
        for r in sr:
            r.update(sess_overrides.get(r["session"], {}))
    for name, rows in (("frames_11.csv", fr), ("detections_11.csv", de), ("sessions_11.csv", sr)):
        f.write_csv(d11 / name, rows, list(rows[0]))
    d06 = tmp_path / "06e"
    if with_06e:
        d06.mkdir()
        s0 = sessions[0]
        f.write_csv(d06 / "frames_06e.csv", frame_rows(s0, 100)[20:60], ["clip", "session", "frame", "t", "ok", "band_w", "band_h", "boxes"])
        f.write_csv(d06 / "detections_06e.csv", [det_row(s0, i, 0.55) for i in range(30, 40)],
                    ["clip", "session", "frame", "t", "conf", "x1", "y1", "x2", "y2"])
    monkeypatch.setattr(f, "DIR_11", d11)
    monkeypatch.setattr(f, "DIR_11_EXTRA", d11.parent)
    monkeypatch.setattr(f, "DIR_06E", d06)
    monkeypatch.setattr(f, "OUT", tmp_path / "out")
    monkeypatch.setattr(f, "SUMMARY_06", ROOT / "results" / "phase2_06_run3" / "summary_06.json")
    return tmp_path / "out"


def test_whole_run_on_small_files(tmp_path, monkeypatch, capsys):
    out = make_run(tmp_path, monkeypatch, [88, 89])
    f.main()
    text = capsys.readouterr().out
    assert "PROBLEM" not in text.replace("PROBLEMS: none", "")
    assert "ALL CHECKS PASSED" in text
    tr = list(csv.DictReader(open(out / "tracks_12.csv")))
    assert [r["session"] for r in tr] == ["88", "89"] and all(r["frames"] == "10" for r in tr)
    sm = json.loads((out / "summary_12.json").read_text())
    assert sm["sessions"] == 2 and sm["tracks"] == 2 and sm["match_06e"]["share"] == 1.0


def test_run_flags_count_mismatch_with_script_11(tmp_path, monkeypatch, capsys):
    make_run(tmp_path, monkeypatch, [88], sess_overrides={88: dict(frames_read=99)})
    f.main()
    out = capsys.readouterr().out
    assert "PROBLEM" in out and "look at the PROBLEM lines" in out


def test_run_flags_missing_session(tmp_path, monkeypatch, capsys):
    make_run(tmp_path, monkeypatch, [88])
    from irat import config
    monkeypatch.setattr(config, "FUSION_SESSIONS", (88, 89))
    f.main()
    assert "look at the PROBLEM lines" in capsys.readouterr().out


def test_merge_runs_reads_the_main_folder_and_reruns(tmp_path):
    for name, sessions in (("phase3_11", [88]), ("phase3_11_99", [99])):
        d = tmp_path / name
        d.mkdir()
        f.write_csv(d / "frames_11.csv", frame_rows(sessions[0], 3), ["clip", "session", "frame", "t", "ok", "band_w", "band_h", "boxes"])
        f.write_csv(d / "detections_11.csv", [det_row(sessions[0], 1, 0.5)], ["clip", "session", "frame", "t", "conf", "x1", "y1", "x2", "y2"])
        f.write_csv(d / "sessions_11.csv", [dict(session=sessions[0], frames_read=3, boxes=1)], ["session", "frames_read", "boxes"])
    (tmp_path / "phase3_11_notes").write_text("a file, not a folder")
    dirs = f.run_dirs(tmp_path / "phase3_11", tmp_path)
    assert [d.name for d in dirs] == ["phase3_11", "phase3_11_99"]
    fr, de, sr = f.merge_runs(dirs)
    assert sorted({int(r["session"]) for r in fr}) == [88, 99] and len(de) == 2 and len(sr) == 2


def test_merge_runs_rejects_a_session_in_two_folders(tmp_path):
    for name in ("phase3_11", "phase3_11_99"):
        d = tmp_path / name
        d.mkdir()
        f.write_csv(d / "frames_11.csv", frame_rows(88, 3), ["clip", "session", "frame", "t", "ok", "band_w", "band_h", "boxes"])
        f.write_csv(d / "detections_11.csv", [], ["clip", "session", "frame", "t", "conf", "x1", "y1", "x2", "y2"])
        f.write_csv(d / "sessions_11.csv", [dict(session=88, frames_read=3, boxes=0)], ["session", "frames_read", "boxes"])
    with pytest.raises(ValueError, match="both"):
        f.merge_runs(f.run_dirs(tmp_path / "phase3_11", tmp_path))


def test_run_leaves_out_sessions_without_video(tmp_path, monkeypatch, capsys):
    out = make_run(tmp_path, monkeypatch, [88, 89])
    from irat import config
    monkeypatch.setattr(config, "FUSION_SESSIONS", (88, 89, 99))
    monkeypatch.setattr(config, "FUSION_NO_VIDEO", (99,))
    f.main()
    assert "RESULT: ALL CHECKS PASSED" in capsys.readouterr().out
    assert json.loads((out / "summary_12.json").read_text())["sessions"] == 2


def test_run_stops_when_script_11_files_are_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(f, "DIR_11", tmp_path / "nothing")
    with pytest.raises(SystemExit):
        f.main()
    assert "not found" in capsys.readouterr().out

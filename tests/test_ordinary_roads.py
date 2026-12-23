import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import label_files as L
from irat import ordinary_roads as O
from irat import tracking as tk

spec = importlib.util.spec_from_file_location("or59", ROOT / "scripts" / "59_ordinary_roads.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

WIN = {"R01": dict(session=88, a=10.0, b=40.0, lo=7.0, hi=43.0), "R02": dict(session=88, a=80.0, b=110.0, lo=77.0, hi=113.0)}


def row(**k):
    return dict(dict(clip="R01", session="88", pothole_id="R01-01", first_s="12", last_s="13", place="left", water="no", sure="yes", note="", line=2), **k)


def hole(i="R01-01", first=12.0, last=13.0, place="left", sure=True):
    return dict(pothole_id=i, first_s=first, last_s=last, place=place, water=False, sure=sure, note="")


def test_read_table(tmp_path):
    p = tmp_path / "a.csv"
    p.write_bytes("\ufeffa,b\r\n1, x \r\n,\r\n\r\n2,y\r\n".encode("utf-8"))
    assert L.read_table(p, ["a", "b"]) == [dict(a="1", b="x", line=2), dict(a="2", b="y", line=5)]
    with pytest.raises(L.FileProblem, match="column.*c missing"):
        L.read_table(p, ["a", "c"])
    p.write_text("a,b\n1,2\n1,2,3\n")
    with pytest.raises(L.FileProblem, match="line 3: too many columns"):
        L.read_table(p, ["a", "b"])
    p.write_bytes(b"a,b\n\xff\xfe\x81,1\n")
    with pytest.raises(L.FileProblem, match="UTF-8"):
        L.read_table(p, ["a", "b"])
    with pytest.raises(L.FileProblem, match="missing"):
        L.read_table(tmp_path / "no.csv", ["a"])


def test_locked_files_give_a_clear_message(tmp_path, monkeypatch):
    p = tmp_path / "a.csv"
    p.write_text("a\n1\n")

    def refuse(*a, **k):
        raise PermissionError
    monkeypatch.setattr("builtins.open", refuse)
    for call in (lambda: L.read_table(p, ["a"]), lambda: L.write_table(p, [], ["a"])):
        with pytest.raises(L.FileProblem, match="open in Excel"):
            call()


def test_number_and_sha(tmp_path):
    assert L.number("1.5", "x", "w") == 1.5
    for bad in ("", "abc", "nan", "-1", "inf"):
        with pytest.raises(L.FileProblem):
            L.number(bad, "x", "w")
    (tmp_path / "a").write_bytes(b"x\r\ny\r\n")
    (tmp_path / "b").write_bytes(b"x\ny\n")
    assert L.sha256_text(tmp_path / "a") == L.sha256_text(tmp_path / "b")


def test_windows_file():
    wins = O.read_windows(L.read_table(C.RW_WINDOWS, O.WINDOW_FIELDS))
    assert len(wins) == 24 and tuple(sorted({w["session"] for w in wins.values()})) == C.RW_SESSIONS
    assert all(w["b"] - w["a"] == C.RW_WINDOW_S and w["a"] - w["lo"] <= 3 and w["hi"] - w["b"] <= 3 for w in wins.values())
    with pytest.raises(ValueError):
        O.read_windows([dict(clip="R01", session="1", start_s="5", end_s="4", context_start_s="0", context_end_s="9")])


def test_labels_need_every_window():
    holes, bad = O.read_labels([row(), row(clip="R02", pothole_id="None", first_s="", last_s="", place="", water="", sure="")], WIN)
    assert bad == [] and holes == {"R01": [hole()], "R02": []}
    assert any("R02 has no row" in x for x in O.read_labels([row()], WIN)[1])
    assert any("marked none but" in x for x in O.read_labels([row(), row(pothole_id="none")], WIN)[1])


@pytest.mark.parametrize("change,word", [(dict(clip="R09"), "not in the list"), (dict(session="89"), "session 88"), (dict(pothole_id="R02-01"), "must start"), (dict(first_s="14"), "must lie"), (dict(first_s="6"), "must lie"),
                                         (dict(last_s="43.5"), "must lie"), (dict(last_s="x"), "number of seconds"), (dict(place="middle"), "place must"), (dict(water=""), "yes or no"), (dict(sure="maybe"), "yes or no")])
def test_bad_label_lines_are_named(change, word):
    bad = O.read_labels([row(**change), row(clip="R02", pothole_id="none")], WIN)[1]
    assert any(word in x and "line 2" in x for x in bad)
    assert O.read_labels([row(), row(), row(clip="R02", pothole_id="none")], WIN)[1]


def test_window_rule_uses_last_seen_time():
    assert O.owns(hole(first=8.0, last=10.0), 10.0, 40.0) and not O.owns(hole(first=8.0, last=9.99), 10.0, 40.0)
    assert not O.owns(hole(first=38.0, last=40.0), 10.0, 40.0) and O.owns(hole(first=38.0, last=39.99), 10.0, 40.0)


def track(i, t0, t1, at=(), boxes=(), places=("left",)):
    return dict(id=i, t0=t0, t1=t1, frames=len(at), at=list(at), boxes=list(boxes), places=set(places))


def test_score_window():
    holes = [hole("a"), hole("b", 20, 21), hole("c", 30, 31, sure=False), hole("d", 39, 41), hole("e", 8, 9)]
    tracks = [track(1, 12, 13), track(2, 12, 13), track(3, 30, 31), track(4, 39, 41), track(5, 8, 9), track(6, 25, 26), track(7, 39, 40), track(8, 9, 10), track(9, 8, 9.9)]
    got = O.score_window(tracks, holes, {1: "a", 2: "a", 3: "c", 4: "d", 5: "e", 6: None, 7: None, 8: None, 9: None}, 10.0, 40.0)
    assert got == dict(sure=2, hits=1, duplicates=1, real=3, hits_real=2, false_alarms=2)
    assert O.score_window([], [], {}, 10.0, 40.0) == dict(sure=0, hits=0, duplicates=0, real=0, hits_real=0, false_alarms=0)


def test_overlap_of_the_smaller_box():
    assert O.overlap_of_smaller((0, 0, 10, 10), (5, 0, 25, 10)) == 0.5
    assert O.overlap_of_smaller((0, 0, 10, 10), (2, 2, 4, 4)) == 1.0
    assert O.overlap_of_smaller((0, 0, 10, 10), (10, 0, 20, 10)) == 0.0 and O.overlap_of_smaller((0, 0, 0, 0), (0, 0, 1, 1)) == 0.0


def test_merge_and_three_boxes():
    near, far = (0, 0, 10, 10), (5, 0, 15, 10)
    one, two = track(1, 0, 2, [0, 1, 2], [near] * 3), track(2, 1, 3, [1, 2, 3], [far] * 3, ("centre",))
    got = O.merge_tracks([one, two], 0.5, 0.5, 3)
    assert len(got) == 1 and (got[0]["id"], got[0]["t0"], got[0]["t1"], got[0]["frames"], got[0]["places"]) == (1, 0, 3, 4, {"left", "centre"})
    later = track(3, 5, 6, [5, 6], [near] * 2)
    assert [t["id"] for t in O.merge_tracks([one, later], 0.5, 0.5, 2)] == [1, 3] and [t["id"] for t in O.merge_tracks([one, later], 0.5, 0.5, 3)] == [1]
    away = track(4, 0, 2, [0, 1, 2], [near, (50, 0, 60, 10), (50, 0, 60, 10)])
    assert len(O.merge_tracks([one, away], 0.5, 0.5, 3)) == 2
    link = track(5, 3, 5, [3, 4, 5], [far] * 3)
    assert len(O.merge_tracks([one, link, track(6, 2, 3, [2, 3], [near, far])], 0.5, 0.5, 3)) == 1


def test_frames_of_a_track():
    b = (0.0, 0.0, 5.0, 5.0)
    frames = [(i, i / 10, [(b, 0.9)] if i in (2, 3, 5) else []) for i in range(8)]
    assert O.frames_of(dict(id=1, t0=0.2, boxes=[b, b, b]), frames) == [2, 3, 5]
    with pytest.raises(ValueError):
        O.frames_of(dict(id=1, t0=0.2, boxes=[b] * 4), frames)


def sums(**k):
    return dict(dict.fromkeys(O.SUMS, 0), **k)


def test_whole_drives_weighting():
    windows = {1: sums(sure=2, hits=1, km=0.3, seconds=30), 2: sums(sure=1, seconds=60, km=0.5, false_alarms=3)}
    clips = {1: sums(sure=10, hits=4, km=0.6, seconds=60)}
    got = O.whole_drives(windows, clips, {1: 210.0, 2: 120.0})
    assert got[1]["sure"] == 10 + 2 * 5 and got[1]["hits"] == 4 + 5 and got[1]["seconds"] == 210 and got[1]["km"] == pytest.approx(2.1)
    assert got[2]["false_alarms"] == 6 and got[2]["seconds"] == 120
    with pytest.raises(ValueError):
        O.whole_drives(windows, clips, {1: 210.0})
    with pytest.raises(ValueError):
        O.whole_drives(windows, clips, {1: 60.0, 2: 120.0})


def test_distance_at_constant_speed():
    for step in (0.01, 1.0):
        rows = [(i * step, math.degrees(i * step * 10 / 6371008.8), 88.6) for i in range(int(60 / step) + 1)]
        for a, b in ((10.0, 40.0), (1.5, 31.5), (0.0, 30.0), (7.25, 37.0)):
            km, dropped = O.driven_km(rows, a, b, m.S16.distance_km)
            assert km == pytest.approx((b - a) / 100, abs=1e-6) and dropped == 0
            assert m.S16.distance_km(m.S16.per_second(rows, a, b))[0] < km + 1e-9
    assert m.S16.distance_km(m.S16.per_second([(i / 100, math.degrees(i / 10 / 6371008.8), 88.6) for i in range(6001)], 10.0, 40.0))[0] == pytest.approx(0.2901, abs=1e-4)
    with pytest.raises(L.FileProblem):
        O.edge_fixes([(2.0, 0, 0), (9.0, 0, 0)], 0.5, 5.0)
    with pytest.raises(L.FileProblem):
        O.edge_fixes([(1.0, 0, 0), (9.0, 0, 0)], 2.0, 10.5)
    late = [(i / 100, math.degrees(i / 10 / 6371008.8), 88.6) for i in range(40, 6001)]
    assert O.driven_km(late, 0.0, 30.0, m.S16.distance_km)[0] == pytest.approx(0.3, abs=1e-6)
    with pytest.raises(ValueError):
        O.edge_fixes([(1.0, 0, 0)], 5.0, 5.0)


def test_never_seen():
    left, right = (0, 0, 100, 100), (2000, 0, 2100, 100)
    frames = [(0, 11.9, [(left, 0.9)]), (1, 12.0, [(left, 0.29)]), (2, 12.5, [(right, 0.30)]), (3, 13.1, [(left, 0.9)]), (4, 20.0, [])]
    holes = [hole("a"), hole("b", place="right"), hole("c", 20, 21), hole("d", 20, 21, sure=False), hole("e", 39, 41)]
    assert O.never_seen(frames, holes, 10.0, 40.0, 2160, 0.30) == {"a": (False, True), "b": (False, False), "c": (True, True)}


def test_drive_intervals():
    same = {i: sums(hits=1, sure=2) for i in range(10)}
    assert O.interval(same, "hits", "sure", 500, 1, 0.95) == (0.5, 0.5, 0)
    mixed = {i: sums(hits=i % 2, sure=1) for i in range(10)}
    lo, hi, skipped = O.interval(mixed, "hits", "sure", 5000, 1, 0.95)
    assert lo == pytest.approx(0.2, abs=0.051) and hi == pytest.approx(0.8, abs=0.051) and skipped == 0
    one = {i: sums(hits=i == 0, sure=i == 0) for i in range(10)}
    assert O.interval(one, "hits", "sure", 5000, 1, 0.95)[2] == pytest.approx(5000 * 0.9 ** 10, rel=0.1)
    assert O.interval({1: sums()}, "hits", "sure", 50, 1, 0.95) == (None, None, 50)
    table = O.rate_table({1: sums()}, 50, 1, 0.95, "s", "t")
    assert [r["value"] for r in table] == [None] * 4


def test_compare_two_labellers():
    one = {"R01": [hole("R01-01"), hole("R01-02", 20, 21), hole("R01-03", 39, 39.75)], "R02": []}
    two = {"R01": [hole("R01-01", 12.5, 14, "centre", False), hole("R01-02", 20, 21, "right"), hole("R01-03", 39, 40.25), hole("R01-04", 41, 42)], "R02": []}
    rows, f = O.compare_labels(one, two, WIN)
    assert f["all_labels"] == dict(matched=2, only_1=1, only_2=2, sure_unsure=1, edge=1) and f["in_window"] == dict(matched=2, only_1=1, only_2=1)
    assert f["agreement_all"] == pytest.approx(4 / 7) and f["agreement_in_window"] == pytest.approx(4 / 6) and f["same_sure"] == 0.5 and f["windows_both_empty"] == 1
    assert [r["kind"] for r in rows] == ["sure against unsure", "one says in the window, one says context", "only labeller 1", "only labeller 2", "only labeller 2"]
    assert rows[-1]["in_window"] == "context" and rows[2]["pothole_id_1"] == "R01-02" and rows[2]["pothole_id_2"] == ""
    assert O.match_labels([hole(first=1, last=2)], [hole(first=2.1, last=3)]) == []
    assert sorted(O.match_labels([hole(first=1, last=9), hole(first=8, last=9)], [hole(first=1, last=9), hole(first=1, last=2)])) == [(0, 1), (1, 0)]
    assert O.compare_labels({w: [] for w in WIN}, {w: [] for w in WIN}, WIN)[1]["agreement_all"] is None


def test_kappa():
    assert O.kappa([(True, True), (False, False)]) == 1.0 and O.kappa([(True, False), (False, True)]) == -1.0
    assert O.kappa([(True, True)]) is None and O.kappa([]) is None
    assert O.kappa([(True, True)] * 2 + [(True, False), (False, False)]) == pytest.approx(0.5)


def test_same_settings_as_scripts_06_and_12():
    name, inside, rule, within, new, grown = next(x for x in m.S06.SETTINGS if x[0] == C.RO_SETTING)
    assert (inside, rule, within, new, grown) == (True, "any", m.S12.CONFIRM_WITHIN, m.S12.MATCH_NEW, m.S12.NEW_BUFFER) and name == m.S12.SETTING_NAME
    assert m.S06.TOL_S == C.RO_TOL_S and (m.S06.HIGH, m.S06.LOW, m.S06.INSIDE_FRAC, m.S06.MAX_LOST) == (0.3, 0.3, m.S12.INSIDE_FRAC, m.S12.MAX_LOST)


def test_tuning_clips_give_the_known_scores():
    if not (C.RO_BOXES / "detections_11.csv").exists():
        pytest.skip("script 11 boxes not on this machine")
    frames, boxes, widths, _ = m.S12.group_by_session([r for r in m.S12.read_csv(C.RO_BOXES / "frames_11.csv") if r["session"] == "101"], [r for r in m.S12.read_csv(C.RO_BOXES / "detections_11.csv") if r["session"] == "101"])
    labels = m.S12.read_csv(C.REFERENCE / "tracking_labels.csv")
    total = {"setting 1": [], "setting 2": []}
    for clip, a, b in (("T1", 141.5, 201.5), ("T2", 226.5, 286.5)):
        holes = [hole(r["pothole_id"], float(r["first_s"]), float(r["last_s"]), r["place"], r["sure"] == "yes") for r in labels if r["clip"] == clip]
        flist = [f for f in m.S12.frame_list(frames[101], boxes[101]) if a - 1e-9 <= f[1] < b - 1e-9]
        for name, tracks, assigned in m.track_stretch(flist, holes, widths[101]):
            total[name].append(tk.score_clip(tracks, holes, assigned))
    got = {k: [tk.add_up(v)[x] for x in ("caught_sure", "false_tracks", "duplicate_tracks")] for k, v in total.items()}
    assert got == {"setting 1": [25, 16, 17], "setting 2": [23, 10, 8]}


@pytest.fixture
def small_world(tmp_path, monkeypatch):
    ends = {88: 148.298, 89: 243.743, 91: 199.087, 92: 111.174, 93: 164.595, 95: 259.672, 96: 100.511, 100: 187.323, 102: 238.045, 103: 132.002}
    box_dir, gps, out = tmp_path / "11", tmp_path / "gps", tmp_path / "res"
    box_dir.mkdir(), gps.mkdir()
    left, over, centre = (100, 800, 300, 900), (190, 800, 390, 900), (1000, 800, 1200, 900)
    plan = [(20.0, 1.0, left), (20.0, 1.0, over), (30.0, 0.05, centre), (40.2, 0.5, left), (41.5, 0.5, centre), (90.0, 0.5, centre)]
    with open(box_dir / "frames_11.csv", "w") as f, open(box_dir / "detections_11.csv", "w") as g:
        f.write("clip,session,frame,t,ok,band_w,band_h,boxes\n")
        g.write("clip,session,frame,t,conf,x1,y1,x2,y2\n")
        for s, end in ends.items():
            for i in range(int(end * 20) + 1):
                f.write(f"S{s},{s},{i},{i / 20:.3f},1,2160,1728,0\n")
                for t0, long, box in plan if s == 88 else []:
                    if t0 - 1e-6 <= i / 20 <= t0 + long + 1e-6:
                        g.write(f"S{s},{s},{i},{i / 20:.3f},0.6,{','.join(map(str, box))}\n")
                g.write(f"S{s},{s},{i},{i / 20:.3f},0.2,1000,1000,1100,1100\n" if i % 50 == 0 else "")
    (box_dir / "summary_11.json").write_text(json.dumps(dict(best_pt_sha256=C.YOLO11S_SHA_PREFIX + "0", imgsz=640)))
    for s, end in ends.items():
        with open(gps / f"{s}.csv", "w") as f:
            f.write("seconds_elapsed,location_latitude,location_longitude\n")
            for i in range(int(end) + 1):
                f.write(f"{i},{math.degrees(i * 10 / 6371008.8):.9f},88.6\n")
    wins = L.read_table(C.RW_WINDOWS, O.WINDOW_FIELDS)
    rows = [row(first_s="20", last_s="21"), row(pothole_id="R01-02", first_s="40.25", last_s="41"), row(clip="R02", pothole_id="R02-01", first_s="90", last_s="90.5", place="centre", sure="no"),
            row(clip="R03", pothole_id="R03-01", first_s="120", last_s="121")]
    rows += [row(clip=w["clip"], session=w["session"], pothole_id="none", first_s="", last_s="", place="", water="", sure="") for w in wins if w["clip"] not in ("R01", "R02", "R03")]
    labels = tmp_path / "random_labels.csv"
    L.write_table(labels, rows, O.LABEL_FIELDS)
    monkeypatch.setattr(C, "RO_BOXES", box_dir)
    monkeypatch.setattr(C, "RO_RESULTS", out)
    monkeypatch.setattr(C, "RW_LABELS", labels)
    monkeypatch.setattr(C, "RO_BOOT_RUNS", 500)
    monkeypatch.setattr(m.S16, "SENSOR_DIR", gps)
    monkeypatch.setattr(m, "problems", [])
    monkeypatch.setattr(m.distance, "saved", {})
    return tmp_path, ends


def test_whole_script_on_made_up_drives(small_world, capsys):
    tmp, ends = small_world
    with pytest.raises(L.FileProblem, match="no lock yet"):
        m.stage_score()
    m.stage_check(C.RW_LABELS)
    m.stage_lock()
    m.stage_score()
    text = capsys.readouterr().out
    assert m.problems == [], m.problems
    with open(tmp / "res" / "windows_59.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 48
    total = {s: [sum(int(r[k]) for r in rows if r["setting"] == s) for k in ("sure", "hits", "duplicates", "real", "hits_real", "false_alarms", "no_box", "no_box_in_third")] for s in ("setting 1", "setting 2")}
    assert total == {"setting 1": [2, 1, 1, 3, 2, 1, 1, 1], "setting 2": [2, 1, 0, 3, 2, 0, 1, 1]}
    km = sum(float(r["km"]) for r in rows if r["setting"] == "setting 1")
    assert km == pytest.approx(7.2, abs=0.001)
    wins = O.read_windows(L.read_table(C.RW_WINDOWS, O.WINDOW_FIELDS)).values()
    assert sum(float(r["km_script_16"]) for r in rows if r["setting"] == "setting 1") == pytest.approx(sum(math.floor(w["b"]) - math.ceil(w["a"]) for w in wins) / 100, abs=0.001)
    with open(tmp / "res" / "tracks_59.csv") as f:
        assert sorted(r["kind"] for r in csv.DictReader(f) if r["setting"] == "setting 1") == ["context sure", "false", "outside", "sure", "sure", "unsure"]
    with open(tmp / "res" / "rates_59.csv") as f:
        rates = {(r["table"], r["setting"], r["rate"]): r for r in csv.DictReader(f)}
    assert float(rates["windows", "setting 1", "false alarms per km"]["value"]) == pytest.approx(1 / km)
    assert float(rates["windows", "setting 1", "sure potholes with no box at all"]["value"]) == 0.5
    assert ("whole drives", "setting 1", "sure potholes with no box at all") not in rates
    whole = rates["whole drives", "setting 1", "hit rate, sure"]
    scale = ends[88] / 90
    assert float(whole["top"]) == pytest.approx(33 + scale, abs=0.01) and float(whole["bottom"]) == pytest.approx(68 + 2 * scale, abs=0.01)
    assert float(rates["whole drives", "setting 1", "false alarms per km"]["top"]) == pytest.approx(40 + scale, abs=0.01)
    summary = json.loads((tmp / "res" / "summary_59.json").read_text())
    assert summary["labels_sha256"] == L.sha256_text(C.RW_LABELS) and "SUMMARY (59)" in text


def test_lock_holds_the_labels(small_world, capsys):
    m.stage_lock()
    m.stage_lock()
    assert "already there" in capsys.readouterr().out
    text = C.RW_LABELS.read_text()
    C.RW_LABELS.write_text(text.replace("R03-01,120", "R03-01,119"))
    with pytest.raises(L.FileProblem, match="labels_sha256"):
        m.stage_score()
    assert not (C.RO_RESULTS / "rates_59.csv").exists()
    C.RW_LABELS.write_text(text)
    m.stage_score()
    C.RW_LABELS.write_text(text.replace("R03-01,120", "R03-01,119"))
    with pytest.raises(L.FileProblem, match="already scored"):
        m.stage_lock()
    C.RW_LABELS.write_text("\n".join(x for x in text.splitlines() if not x.startswith("R24")) + "\n")
    with pytest.raises(L.FileProblem, match="R24 has no row"):
        m.stage_lock()


def test_lock_covers_gps_code_and_old_results(small_world):
    m.stage_lock()
    lock = json.loads((C.RO_RESULTS / "lock_59.json").read_text())
    assert {"scripts/59_ordinary_roads.py", "irat/label_files.py"} <= set(lock["code_sha256"]) and set(lock["old_clips_sha256"]) == {"clips_06.csv", "potholes_06.csv", "tracking_clips.csv"}
    assert set(lock["gps_sha256"]) == {f"{s}.csv" for s in C.RW_SESSIONS} and "headline" in lock["rule"][1] and "alternative" in lock["rule"][2]
    with open(m.S16.SENSOR_DIR / "96.csv", "a") as f:
        f.write("101,0.01,88.6\n")
    with pytest.raises(L.FileProblem, match="gps_sha256"):
        m.stage_score()
    (m.S16.SENSOR_DIR / "96.csv").unlink()
    with pytest.raises(L.FileProblem, match="Missing files"):
        m.stage_score()


def test_compare_stage(small_world, capsys):
    tmp, _ = small_world
    other = tmp / "two.csv"
    other.write_text(C.RW_LABELS.read_text().replace("R03-01,120,121,left,no,yes", "R03-01,120,121,left,no,no"))
    m.stage_compare(C.RW_LABELS, other)
    text = capsys.readouterr().out
    assert "4 matched, 0 only labeller 1, 0 only labeller 2, agreement 1.000" in text and "1 lines to settle" in text and "windows empty for both: 21 of 24" in text
    with open(tmp / "res" / "disagreements_59.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and rows[0]["kind"] == "sure against unsure" and (rows[0]["sure_1"], rows[0]["sure_2"]) == ("yes", "no")


def test_no_comments():
    for f in ("scripts/59_ordinary_roads.py", "irat/ordinary_roads.py", "irat/label_files.py"):
        text = (ROOT / f).read_text(encoding="utf-8")
        assert not [x for x in text.splitlines() if x.strip().startswith("#")] and '"""' not in text

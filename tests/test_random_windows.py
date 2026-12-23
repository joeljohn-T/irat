import ast
import csv
import importlib.util
import json
import random
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C

KAGGLE = ROOT / "scripts" / "kaggle"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, KAGGLE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


d = load("rw54_t", "54_random_windows.py")
OLD = load("rs06d_t", "06d_tracking_clips.py")


def old_clips():
    with open(ROOT / "data" / "reference" / "tracking_clips.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_csv_equals_seeded_draw_and_both_scripts():
    with open(C.RW_WINDOWS, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    got = [(r["clip"], int(r["session"]), r["use"], float(r["start_s"]), float(r["end_s"])) for r in rows]
    assert got == d.draw_windows() == d.CLIPS
    for r in rows:
        s = int(r["session"])
        assert float(r["length_s"]) == C.RW_WINDOW_S == float(r["end_s"]) - float(r["start_s"])
        assert float(r["sensor_length_s"]) == d.SESSION_LENGTH[s] == OLD.SESSION_LENGTH[s]
        assert r["drive_id"] == d.DRIVE_ID[s]
        assert (float(r["context_start_s"]), float(r["context_end_s"])) == d.longer(float(r["start_s"]), float(r["end_s"]), d.VIDEO_END[s])


def test_constants_equal_config():
    assert (d.TOTAL_S, d.FIRST_LENGTH_S, d.LENGTH_STEP_S, d.WINDOW_S, d.GAP_S) == (C.RW_TOTAL_S, C.RW_FIRST_LENGTH_S, C.RW_LENGTH_STEP_S, C.RW_WINDOW_S, C.RW_GAP_S)
    assert (d.END_MARGIN_S, d.GRID_S, d.SEED, tuple(d.RESERVED)) == (C.RW_END_MARGIN_S, C.RW_GRID_S, C.RW_SEED, C.RW_RESERVED)
    assert tuple(sorted(d.SESSION_LENGTH)) == C.RW_SESSIONS == tuple(d.RUN_SESSIONS)
    assert set(d.DRIVE_ID) == set(C.RW_SESSIONS) and not set(C.RW_SESSIONS) & {*C.RW_RESERVED, 101}
    assert len(d.CLIPS) == C.RW_TOTAL_S / C.RW_WINDOW_S
    for name in ("SIDE_FRACTION", "ROAD_TOP", "ROAD_BOTTOM", "STEP_S", "TILE_W", "COLUMNS", "ROWS", "EXPECT_W", "EXPECT_H", "MIN_MB", "LENGTH_TOLERANCE_S", "LABEL_FIELDS"):
        assert getattr(d, name) == getattr(OLD, name)
    assert (d.ROAD_TOP, d.ROAD_BOTTOM) == C.RS_DEMO_BAND and d.CONTEXT_S == C.RW_CONTEXT_S
    assert set(d.VIDEO_END) == set(d.KNOWN_TURN) == set(C.RW_SESSIONS)
    assert all(0 < d.SESSION_LENGTH[s] - end < d.END_MARGIN_S for s, end in d.VIDEO_END.items())


def test_taken_time_is_the_old_clip_list():
    want = {}
    for r in old_clips():
        if int(r["session"]) in d.SESSION_LENGTH:
            want.setdefault(int(r["session"]), []).append((float(r["start_s"]), float(r["end_s"])))
    assert want == d.TAKEN


def test_drive_ids_match_the_links_file():
    links = ROOT / "data" / "raw" / "roadsens4m" / "Video_Links.txt"
    if not links.exists():
        pytest.skip("Video_Links.txt not on this machine")
    with open(links, encoding="utf-8") as f:
        ids = {int(r["session_id"]): r["video_url"].split("/d/")[1].split("/")[0] for r in csv.DictReader(f)}
    assert all(ids[s] == i for s, i in d.DRIVE_ID.items())


def test_windows_keep_their_distance_and_stay_inside_the_video():
    assert d.check_windows(d.CLIPS, d.SESSION_LENGTH, d.TAKEN, d.DRIVE_ID) == []
    with open(ROOT / "results" / "phase3_12_tracks" / "sessions_12.csv", encoding="utf-8") as f:
        frames = {int(r["session"]): int(r["frames"]) for r in csv.DictReader(f)}
    for _, s, _, a, b in d.CLIPS:
        assert 0 <= a and b < frames[s] / 30.02
    for r in old_clips():
        for _, s, _, a, b in d.CLIPS:
            assert s != int(r["session"]) or b <= float(r["start_s"]) - 5 or a >= float(r["end_s"]) + 5
    assert not {c[1] for c in d.CLIPS} & {94, 98, 101}


def test_check_windows_finds_faults():
    def bad(clips):
        return " ".join(d.check_windows(clips, d.SESSION_LENGTH, d.TAKEN, d.DRIVE_ID))
    assert "reserved" in bad([("R01", 94, "random", 0.0, 30.0)])
    assert "outside" in bad([("R01", 88, "random", 130.0, 160.0)])
    assert "earlier clip" in bad([("R01", 89, "random", 80.0, 110.0)])
    assert "earlier clip" not in bad([("R01", 89, "random", 79.5, 109.5)])
    assert "repeat" in bad([("R01", 88, "random", 0.0, 30.0), ("R01", 88, "random", 60.0, 90.0)])
    assert "closer" in bad([("R01", 88, "random", 0.0, 30.0), ("R02", 88, "random", 34.0, 64.0)])


def test_free_pieces():
    got = d.free_pieces({1: 100.0, 2: 50.0}, {1: [(40.0, 60.0)], 2: [(0.0, 48.0)]}, gap=5, end_margin=1)
    assert got == [(1, 0.0, 35.0), (1, 65.0, 99.0)]
    assert d.free_pieces({1: 100.0}, {1: [(3.0, 20.0), (30.0, 50.0)]}, gap=5, end_margin=0) == [(1, 55.0, 100.0)]
    assert round(sum(b - a for _, a, b in d.free_pieces(d.SESSION_LENGTH, d.TAKEN)), 1) == 1303.7


def test_places_and_length_rule():
    assert [d.places_in(x, 30, 5) for x in (0, 29.9, 30, 64.9, 65, 100)] == [0, 0, 1, 1, 2, 3]
    with pytest.raises(ValueError):
        d.places_in(10, 0)
    pieces = d.free_pieces(d.SESSION_LENGTH, d.TAKEN)
    assert d.longest_length(pieces) == C.RW_WINDOW_S
    assert sum(d.places_in(b - a, 60) for _, a, b in pieces) == 14
    assert {s for s, a, b in pieces if d.places_in(b - a, 60)} == set(C.RW_SESSIONS) - {96}
    assert sum(d.places_in(b - a, 30) for _, a, b in pieces) == 32
    assert d.longest_length([(1, 0.0, 100.0), (2, 0.0, 41.0)]) == 40.0
    with pytest.raises(ValueError):
        d.longest_length([(1, 0.0, 3.0)])


def test_places_stay_inside_their_piece():
    pieces = [(1, 10.0, 113.0), (2, 0.0, 30.0), (3, 0.0, 20.0)]
    for seed in range(50):
        places = d.lay_places(pieces, 30.0, random.Random(seed))
        assert [p[0] for p in places] == [1, 1, 1, 2]
        assert places[0][1] >= 10.0 and places[2][2] <= 113.0 and places[3] == (2, 0.0, 30.0)
        assert all(abs(y[1] - x[2] - 5.0) < 1e-9 for x, y in zip(places[:3], places[1:3]))


def test_every_place_has_the_same_chance():
    lengths = {1: 141.0, 2: 71.0}
    hits = {1: 0, 2: 0}
    runs = 4000
    for seed in range(runs):
        for w in d.draw_windows(lengths, {}, total=90.0, seed=seed):
            hits[w[1]] += 1
    places = {1: d.places_in(140.0, 30.0), 2: d.places_in(70.0, 30.0)}
    assert d.longest_length(d.free_pieces(lengths, {})) == 60.0
    n = {s: d.places_in(lengths[s] - 1, 60.0) for s in lengths}
    drawn = round(90.0 / 60.0)
    for s in lengths:
        assert abs(hits[s] / runs - drawn * n[s] / sum(n.values())) < 0.03
    assert places == {1: 4, 2: 2}
    with pytest.raises(ValueError):
        d.draw_windows(lengths, {}, total=600.0)


def tree(path, name):
    for n in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(n, ast.FunctionDef) and n.name == name:
            if isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant):
                n.body = n.body[1:]
            return ast.dump(n)
    raise AssertionError(name)


def test_copied_functions_are_the_same_code():
    for name in ("slot_times", "slot_of", "turn_for", "upright", "road_rows", "sheet_groups", "clips_by_session", "get_video", "make_tile", "make_sheet", "read_session"):
        assert tree(KAGGLE / "54_random_windows.py", name) == tree(KAGGLE / "06d_tracking_clips.py", name), name


def test_notebook_holds_the_script():
    nb = json.loads((KAGGLE / "54_random_windows.ipynb").read_text(encoding="utf-8"))
    text = (KAGGLE / "54_random_windows.py").read_text(encoding="utf-8")
    assert len(nb["cells"]) == 1 and "".join(nb["cells"][0]["source"]) == text
    assert not [x for x in text.splitlines() if x.strip().startswith("#")]


def test_longer_stretch():
    assert d.longer(10.0, 40.0, 148.0) == (7.0, 43.0)
    assert d.longer(1.5, 31.5, 148.0) == (0.0, 34.5)
    assert d.longer(155.0, 185.0, 187.323) == (152.0, 187.25)
    assert d.longer(0.0, 30.0, 30.0) == (0.0, 30.0)
    with pytest.raises(ValueError):
        d.longer(10.0, 40.0, 39.0)
    for _, s, _, a, b in d.CLIPS:
        lo, hi = d.longer(a, b, d.VIDEO_END[s])
        assert lo <= a and b < hi <= d.VIDEO_END[s] and a in d.slot_times(lo, hi) and b in d.slot_times(lo, hi)
    assert d.in_window(10.0, 10.0, 40.0) and not d.in_window(9.99, 10.0, 40.0) and not d.in_window(40.0, 10.0, 40.0)


def test_context_tiles_are_marked():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    tile = np.full((512, 640, 3), 90, np.uint8)
    plain, context = d.mark_tile(tile, "x", False), d.mark_tile(tile, "x", True)
    assert (tile == 90).all() and plain[5, 630].tolist() == [0, 0, 0] and (plain[40:, :] == 90).all()
    assert context[5, 630].tolist() == [0, 0, 160] and context[200, 3].tolist() == [0, 0, 255] and (context[100:400, 100:500] == 90).all()


def test_failed_download_tells_what_to_change():
    text = d.failed_help([88, 93])
    assert "RUN_SESSIONS = [88, 93]" in text and "88.mp4" in text and d.DRIVE_ID[93] in text and "Private" in text
    source = (KAGGLE / "54_random_windows.py").read_text(encoding="utf-8")
    assert sum(x.startswith("RUN_SESSIONS = ") for x in source.splitlines()) == 1


def fake_video(path, seconds=8.0, fps=20, side=""):
    import cv2
    import numpy as np
    w, h = 108, 192
    size = (h, w) if side else (w, h)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert out.isOpened()
    for i in range(int(seconds * fps)):
        f = np.full((h, w, 3), 20, np.uint8)
        f[:48] = 250
        f[60:170] = 40 + (i % 20) * 8
        out.write(f if not side else np.rot90(f, 1 if side == "left" else -1).copy())
    out.release()


CLIPS = [("R01", 88, "random", 1.0, 3.0), ("R02", 88, "random", 4.0, 6.0), ("R03", 89, "random", 2.0, 4.0), ("R04", 91, "random", 4.0, 6.0)]


@pytest.fixture
def videos(tmp_path):
    pytest.importorskip("cv2")
    fake_video(tmp_path / "88.mp4")
    fake_video(tmp_path / "89.mp4", side="left")
    fake_video(tmp_path / "91.mp4", side="right")
    return tmp_path


def test_tiles_hold_the_right_frames(videos):
    for s, turn in ((88, "none"), (89, "cw"), (91, "ccw")):
        clips = [c for c in CLIPS if c[1] == s]
        tiles, times, info = d.read_session(s, videos / f"{s}.mp4", clips)
        assert info["turn"] == turn and info["shape"][:2] == [192, 108]
        assert info["read"] == round(clips[-1][4] * 20) and info["backwards"] == info["bad_frames"] == 0
        for name, _, _, a, b in clips:
            assert len(tiles[name]) == 8 and len(times[name]) == 40
            assert [t for _, t in times[name]] == pytest.approx([a + i / 20 for i in range(40)], abs=0.002)
            for slot, (t, tile) in tiles[name].items():
                frame = min(i for i in range(160) if i / 20 >= a + slot * 0.25 - 1e-6)
                assert t == pytest.approx(frame / 20, abs=0.002)
                middle = tile[tile.shape[0] // 2 - 40:tile.shape[0] // 2 + 40, 250:390].mean()
                assert abs(middle - (40 + (frame % 20) * 8)) < 4, (s, slot)


def test_dry_run_of_54(videos, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(d, "CLIPS", CLIPS)
    monkeypatch.setattr(d, "RUN_SESSIONS", [88, 89, 91])
    monkeypatch.setattr(d, "TESTING", True)
    monkeypatch.setattr(d, "VIDEO_DIR", str(videos))
    monkeypatch.setattr(d, "OUT", tmp_path / "out")
    monkeypatch.setattr(d, "TAKEN", {})
    monkeypatch.setattr(d, "GAP_S", 1.0)
    monkeypatch.setattr(d, "problems", [])
    monkeypatch.setattr(d, "VIDEO_END", {88: 7.95, 89: 7.95, 91: 7.95})
    monkeypatch.setattr(d.longer, "__defaults__", (1.0, d.STEP_S))
    monkeypatch.setattr(d.check_windows, "__defaults__", (1.0, d.RESERVED))
    d.main()
    text = capsys.readouterr().out
    assert "ALL CHECKS PASSED" in text, text
    with zipfile.ZipFile(tmp_path / "out" / "random_54_sheets.zip") as z:
        names = z.namelist()
    assert sum(n.endswith(".jpg") for n in names) == 12 and "labels_template.csv" in names
    with open(tmp_path / "out" / "frame_times_54.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 320 and rows[0] == dict(clip="R01", session="88", frame="0", t="0.0", part="context")
    assert [r["frame"] for r in rows if r["clip"] == "R02" and r["part"] == "window"] == [str(i) for i in range(80, 120)]
    assert all((videos / f"{s}.mp4").exists() for s in (88, 89, 91)) and "MISSING VIDEOS" not in text


def test_failed_download_in_a_run(videos, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(d, "RUN_SESSIONS", [92])
    monkeypatch.setattr(d, "OUT", tmp_path / "out")
    monkeypatch.setattr(d, "problems", [])
    monkeypatch.setattr(d, "get_video", lambda s: (None, "download failed (0.0 MB on disk)"))
    d.main()
    text = capsys.readouterr().out
    assert "RUN_SESSIONS = [92]" in text and "RESULT: look at the PROBLEM lines" in text

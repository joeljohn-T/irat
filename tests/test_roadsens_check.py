"""Phase 2: script 06b (RoadSens-4M check). Event counting, press pairing, link parsing, frame times."""
import importlib.util
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location("rs06b", SCRIPTS / "06b_roadsens_check.py")
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def test_runs_count_events_not_rows():
    t = [round(i * 0.01, 2) for i in range(1000)]
    v = ["Normal"] * 1000
    for i in range(100, 150):              # event 1: 1.00 to 1.49 s
        v[i] = "Pothole"
    for i in range(300, 305):              # event 2: 3.00 to 3.04 s
        v[i] = "pothole"
    for i in range(400, 420):              # a bump is not a pothole
        v[i] = "Bump"
    assert r.runs(t, v, "pothole") == [(1.0, 1.49), (3.0, 3.04)]
    assert r.runs(t, v, "bump") == [(4.0, 4.19)]


def test_runs_split_on_time_gap_and_ignore_order_and_nan():
    t = [0.00, 0.01, 0.02, 0.50, 0.51, float("nan")]
    v = ["pothole"] * 6
    assert r.runs(list(reversed(t)), list(reversed(v)), "pothole") == [(0.0, 0.02), (0.5, 0.51)]
    assert r.runs([], [], "pothole") == []


def test_pair_presses_alternating_and_start_end():
    assert r.pair_presses([5, 1, 2, 6], ["Pothole"] * 4, "pothole") == [(1, 2, ""), (5, 6, "")]
    odd = r.pair_presses([1, 2, 3], ["pothole"] * 3, "pothole")
    assert odd[-1] == (3, 3, "odd number of presses")
    se = r.pair_presses([1, 2, 3, 4], ["pothole start", "pothole end", "pothole end", "bump start"], "pothole")
    assert se == [(1, 2, ""), (3, 3, "end without start")]
    long = r.pair_presses([0, 20], ["pothole", "pothole"], "pothole")
    assert long[0][2].startswith("longer than")


def test_parse_links():
    text = "Session_ID,Video_URL,Duration\nS01, https://drive.google.com/file/d/abc/view?usp=sharing ,00:05:10\n\nno link here\n"
    assert r.parse_links(text) == [("S01", "https://drive.google.com/file/d/abc/view?usp=sharing", "00:05:10")]
    tight = "S02,https://drive.google.com/file/d/xyz/view,00:00:20"          # no spaces around commas
    assert r.parse_links(tight) == [("S02", "https://drive.google.com/file/d/xyz/view", "00:00:20")]


def test_sample_times():
    assert r.sample_times(1.0, 1.2, before=2, after=0.5, step=0.5) == [0.0, 0.5, 1.0, 1.5]   # never below 0
    assert r.sample_times(10.0, 10.0)[0] == 8.0 and r.sample_times(10.0, 10.0)[-1] == 10.5
    with pytest.raises(ValueError):
        r.sample_times(1, 2, step=0)                     # no endless loop


def test_session_key():
    assert r.session_key("Combined/Session_07/Combined.csv", 1) == "Session_07"
    assert r.session_key("Combined/all/session_07.csv", 30) == "session_07"


def test_is_first_rar():
    assert r.is_first_rar(Path("Road Anomalies/data.rar"))
    assert r.is_first_rar(Path("x.part1.rar")) and r.is_first_rar(Path("x.PART01.RAR"))
    assert not r.is_first_rar(Path("x.part2.rar"))          # later volume: unpacked with part 1
    assert not r.is_first_rar(Path("x.csv"))


def test_unpack_rars_inside_zip_and_read_as_archive(tmp_path):
    import zipfile
    zp = tmp_path / "combined.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("Combined/Road Anomalies/anom.rar", b"fake")
        z.writestr("Combined/readme.txt", "hello")
    calls = []

    def fake_extract(rar, dest):                            # stands in for tar.exe / 7-Zip
        calls.append(rar.name)
        dest.mkdir(parents=True)
        (dest / "S01").mkdir()
        (dest / "S01" / "Combined.csv").write_text("seconds_elapsed,annotation\n0.00,Pothole\n")
        return "fake"

    a = r.unpack(zp, tmp_path / "out", extract=fake_extract)
    names = a.namelist()
    assert "Combined/Road Anomalies/anom/S01/Combined.csv" in names
    assert r.UNPACKED_MARK not in " ".join(names)
    assert a.read("Combined/readme.txt") == b"hello"
    with a.open("Combined/Road Anomalies/anom/S01/Combined.csv") as f:
        assert f.read().startswith(b"seconds_elapsed")
    r.unpack(zp, tmp_path / "out", extract=fake_extract)     # second run: marker skips the work
    assert calls == ["anom.rar"]


def test_unpack_reports_missing_tool(tmp_path, monkeypatch):
    import zipfile
    zp = tmp_path / "isolated.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("a.rar", b"fake")
    monkeypatch.setattr(r, "rar_tools", lambda: [])
    with pytest.raises(RuntimeError, match="no tool found"):
        r.unpack(zp, tmp_path / "out")
    assert not (tmp_path / "out" / r.UNPACKED_MARK).exists()    # not marked done, so the next run retries


def test_press_rows_and_events_agree():
    # As in the real files: the label is carried forward from a start press to its end press.
    t = [round(i * 0.01, 2) for i in range(1000)]
    text = ["nan"] * 1000
    dur = [float("nan")] * 1000
    for a, b in ((100, 300), (500, 520)):            # 1.00-3.00 s and 5.00-5.20 s
        for i in range(a, b + 1):
            text[i] = "Pothole"
        dur[a], dur[b] = 66.0, 83.0                  # only the two presses have a duration
    pt, px = r.press_rows(t, text, dur)
    assert pt == [1.0, 3.0, 5.0, 5.2] and px == ["Pothole"] * 4
    assert r.pair_presses(pt, px, "pothole") == [(1.0, 3.0, ""), (5.0, 5.2, "")]
    assert r.runs(t, text, "pothole") == [(1.0, 3.0), (5.0, 5.2)]   # rows give the same two events


def test_sample_times_capped_for_long_stretches():
    ts = r.sample_times(10.0, 196.9)                      # the longest labelled stretch (186.9 s)
    assert len(ts) <= r.MAX_TILES and ts[0] == 8.0 and ts[-1] <= 197.4 + 1e-6
    short = r.sample_times(10.0, 11.0)                    # short event keeps the 0.25 s step
    assert short[1] - short[0] == 0.25 and len(short) == 15


def test_drive_id():
    fid = "1Ax4RtNDLjs20YtPuVM3cw6CiPf2NjqIS"
    assert r.drive_id(f"https://drive.google.com/file/d/{fid}/view?usp=sharing") == fid
    assert r.drive_id(f"https://drive.google.com/open?id={fid}") == fid
    assert r.drive_id(f"https://drive.google.com/uc?export=download&id={fid}") == fid
    assert r.drive_id("https://example.com/video.mp4") == ""


def test_shrink_keeps_memory_small_and_sheet_does_not_draw_on_frames(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    big = np.full((2160, 3840, 3), 100, np.uint8)            # one 4K frame, 24.9 MB
    small = r.shrink(big)
    assert small.shape[1] == r.TILE_W and small.nbytes < big.nbytes / 30
    before = small.copy()
    assert r.make_sheet([("a", small), ("b", small)], "t", tmp_path / "s.jpg")   # same frame twice
    assert (tmp_path / "s.jpg").exists() and (small == before).all()

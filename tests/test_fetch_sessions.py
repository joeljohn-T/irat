import csv
import importlib.util
import os
import random
import re
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C

spec = importlib.util.spec_from_file_location("fs58", ROOT / "scripts" / "58_fetch_sessions.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

VIDEO = {63: random.Random(1).randbytes(300_000), 38: b"road" * 90_000, 44: random.Random(3).randbytes(120_000)}


@pytest.fixture
def big_zip(tmp_path, monkeypatch):
    path = tmp_path / "big.zip"
    with monkeypatch.context() as mp:
        mp.setattr(zipfile, "ZIP64_LIMIT", 50_000)
        with zipfile.ZipFile(path, "w", allowZip64=True) as z:
            z.writestr("RoadSens4M/63/Camera/a.mp4", VIDEO[63], zipfile.ZIP_STORED)
            z.writestr("RoadSens4M/38/Camera/b.mp4", VIDEO[38], zipfile.ZIP_DEFLATED)
            z.writestr("RoadSens4M/44/Camera/c 1.mp4", VIDEO[44], zipfile.ZIP_DEFLATED)
            z.writestr("RoadSens4M/30/Camera/x.mp4", b"same" * 50)
            z.writestr("RoadSens4M/31/Camera/y.mp4", b"same" * 50)
            z.writestr("RoadSens4M/45/Camera/x.mp4", b"one")
            z.writestr("RoadSens4M/78/Camera/x.mp4", b"two")
            z.writestr("RoadSens4M/63/combined.csv", "a,b\n1,2\n")
            z.writestr("RoadSens4M/80/Camera/Readme.txt", "")
    assert b"PK\x06\x06" in path.read_bytes() and b"PK\x06\x07" in path.read_bytes()
    return path


@pytest.fixture
def server(big_zip):
    state = dict(data=big_zip.read_bytes(), mode="", asked=[], broken=0, busy=0)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, headers, body=b""):
            self.send_response(code)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/share"):
                return self.send(302, {"Location": "/file", "Set-Cookie": "pass=ok; Path=/"})
            if state["mode"] == "html" or "pass=ok" not in self.headers.get("Cookie", ""):
                return self.send(200, {"Content-Type": "text/html; charset=utf-8"}, b"<html>Sign in</html>")
            if state["busy"]:
                state["busy"] -= 1
                return self.send(429, {"Retry-After": "0"})
            data = state["data"]
            if state["mode"] == "whole":
                return self.send(200, {"Content-Type": "application/zip"}, data)
            a, b = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers["Range"]).groups())
            b = min(b, len(data) - 1)
            state["asked"].append((a, b))
            body = data[a:b + 1]
            self.send_response(206)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if state["broken"] and len(body) > 100_000:
                state["broken"] -= 1
                self.wfile.write(body[:70_000])
                self.wfile.flush()
                self.close_connection = True
                return
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{srv.server_port}/share?x=1"
    yield state
    srv.shutdown()
    srv.server_close()


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(m, "problems", [])
    monkeypatch.setattr(m, "CHUNK", 16_384)


def remote(server, tries=4):
    return m.RemoteZip(server["url"], tries=tries, wait=0.0)


def rows_by_session(r):
    return {s: v[0] for s, v in m.videos_by_session(m.zip_rows(r)).items()}


def test_list_reads_the_zip64_directory_by_ranges(server, big_zip, monkeypatch):
    monkeypatch.setattr(m, "TAIL", 2000)
    monkeypatch.setattr(m.TailFile.__init__, "__defaults__", (2000,))
    r = remote(server)
    rows = m.zip_rows(r)
    with zipfile.ZipFile(big_zip) as z:
        want = [(i.filename, i.file_size, i.compress_size, i.header_offset, f"{i.CRC:08x}") for i in z.infolist()]
    assert [(x["name"], x["size"], x["compressed"], x["offset"], x["crc32"]) for x in rows] == want
    assert r.size == big_zip.stat().st_size and sum(b - a + 1 for a, b in server["asked"]) < 5000
    assert {x["session"] for x in rows if x["video"]} == {63, 38, 44, 30, 31, 45, 78}
    assert [x["copies"] for x in rows] == [1, 1, 1, 2, 2, 1, 1, 1, 0]


def test_directory_longer_than_the_tail(server, monkeypatch):
    monkeypatch.setattr(m.TailFile.__init__, "__defaults__", (120,))
    assert len(m.zip_rows(remote(server))) == 9


def test_copies_of_the_same_recording(server):
    videos = m.videos_by_session(m.zip_rows(remote(server)))
    assert "identical (same CRC-32 and size)" in m.compare_group(videos, (30, 31))
    assert "different files" in m.compare_group(videos, (45, 78))
    assert "no mp4 for [46, 47, 68, 79]" in m.compare_group(videos, (46, 47, 68, 79))
    videos[46] = videos[30]
    assert "identical pairs [(30, 46)]" in m.compare_group(videos, (30, 45, 46))
    assert m.same_videos(m.zip_rows(remote(server))) == [[30, 31]]


@pytest.mark.parametrize("session", [63, 38, 44])
def test_get_stored_and_packed_files(server, tmp_path, session):
    r = remote(server)
    row = rows_by_session(r)[session]
    assert row["method"] == (0 if session == 63 else 8)
    path, how = m.fetch(r, row, tmp_path / "v")
    assert how == "downloaded" and path.read_bytes() == VIDEO[session]
    assert [p.name for p in path.parent.iterdir()] == [path.name] and " " not in path.name
    asked = len(server["asked"])
    assert m.fetch(r, row, tmp_path / "v")[1] == "already there" and len(server["asked"]) == asked


def test_get_goes_on_from_a_part(server, tmp_path):
    r = remote(server)
    row = rows_by_session(r)[63]
    (tmp_path / "a.mp4.part").write_bytes(VIDEO[63][:200_000])
    server["asked"].clear()
    path, _ = m.fetch(r, row, tmp_path)
    assert path.read_bytes() == VIDEO[63]
    assert sum(b - a + 1 for a, b in server["asked"]) == 30 + 100_000


def test_broken_connection_is_picked_up_again(server, tmp_path):
    r = remote(server)
    row = rows_by_session(r)[63]
    server["broken"], server["busy"] = 2, 1
    path, _ = m.fetch(r, row, tmp_path)
    assert path.read_bytes() == VIDEO[63] and server["broken"] == 0


def test_wrong_bytes_are_refused_and_deleted(server, tmp_path):
    r = remote(server)
    row = rows_by_session(r)[63]
    (tmp_path / "a.mp4.part").write_bytes(b"x" * 1000)
    with pytest.raises(m.BadFile, match="CRC-32"):
        m.fetch(r, row, tmp_path)
    assert list(tmp_path.glob("a.mp4*")) == []
    assert m.fetch(r, row, tmp_path)[0].read_bytes() == VIDEO[63]
    bad = rows_by_session(r)[38]
    (tmp_path / "b.mp4.part").write_bytes(b"\xff" * bad["compressed"])
    with pytest.raises(m.BadFile):
        m.fetch(r, bad, tmp_path)


def test_other_packing_and_full_disk_are_refused(server, tmp_path, monkeypatch):
    r = remote(server)
    row = rows_by_session(r)[63]
    with pytest.raises(m.BadFile, match="packing method 12"):
        m.fetch(r, dict(row, method=12), tmp_path)
    monkeypatch.setattr(m.shutil, "disk_usage", lambda p: type("D", (), {"free": 1000}))
    with pytest.raises(m.BadFile, match="free on this disk"):
        m.fetch(r, row, tmp_path)


def test_web_page_and_ignored_range_stop_with_a_clear_message(server):
    server["mode"] = "html"
    with pytest.raises(m.LinkError, match="web page came back") as err:
        remote(server)
    text = str(err.value)
    assert text.index("Run the same command again") < text.index("--url")
    server["mode"] = "whole"
    with pytest.raises(m.LinkError, match="ignored the range"):
        remote(server)
    server["mode"], server["data"] = "", b"not a zip at all"
    with pytest.raises(m.LinkError, match="does not start like a zip"):
        remote(server)


def test_short_refusal_is_retried(server, monkeypatch):
    waits = []

    def pause(self, turn, reply=None):
        waits.append(reply.status_code)
        server["mode"] = ""
    monkeypatch.setattr(m.RemoteZip, "pause", pause)
    server["mode"] = "html"
    assert remote(server).size == len(server["data"]) and waits == [200]


def test_page_in_the_middle_of_a_download_keeps_the_part(server, tmp_path):
    r = remote(server, tries=2)
    row = rows_by_session(r)[63]
    server["broken"] = 1
    old = m.RemoteZip.connect

    def connect(self):
        server["mode"] = "html"
        old(self)
    m.RemoteZip.connect = connect
    try:
        with pytest.raises(m.LinkError):
            m.fetch(r, row, tmp_path)
    finally:
        m.RemoteZip.connect = old
    server["mode"] = ""
    size = (tmp_path / "a.mp4.part").stat().st_size
    assert 0 < size < 300_000
    assert m.fetch(remote(server), row, tmp_path)[0].read_bytes() == VIDEO[63]


def test_link_forms_and_ranges():
    plain = C.RZ_URL.split("?")[0]
    token = plain.split("/")[-1]
    page = f"https://qucloud-my.sharepoint.com/personal/amitk_qu_edu_qa/_layouts/15/download.aspx?share={token}"
    assert m.link_forms(plain + "?e=abc&utm_source=x") == [plain + "?e=abc&download=1", page + "&e=abc", plain + "?e=abc"]
    assert m.link_forms(plain) == [plain + "?download=1", page, plain]
    assert "?e=" in C.RZ_URL
    assert m.link_forms("http://a.b/c.zip?x=1") == ["http://a.b/c.zip?x=1"]
    assert m.content_range("bytes 0-3/17636837342") == (0, 3, 17636837342)
    assert m.content_range("bytes */10") is None and m.content_range(None) is None
    assert m.why_not_bytes(206, {"Content-Range": "bytes 0-3/9"}, 0, 3) == ""
    assert "wrong range" in m.why_not_bytes(206, {"Content-Range": "bytes 0-2/9"}, 0, 3)
    assert m.why_not_bytes(404, {}, 0, 3) == "HTTP 404"


def test_names():
    assert m.session_of("RoadSens4M/63/Camera/1.mp4") == 63 and m.session_of("63/a.csv") == 63 and m.session_of("x/a.csv") is None
    assert m.session_of("2025/63/Camera/1.mp4") == 63
    assert m.is_video("a/63/Camera/1.MP4") and not m.is_video("a/63/Camera/Readme.txt") and not m.is_video("a/Camera/1.mp4")
    with pytest.raises(m.BadFile):
        m.data_start(b"x" * 30, 0)


def test_list_and_get_stages(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(C, "RZ_RESULTS", tmp_path / "res")
    monkeypatch.setattr(C, "RZ_VIDEO_DIR", tmp_path / "video")
    monkeypatch.setattr(C, "RZ_SIZE", len(server["data"]))
    monkeypatch.setattr(C, "RZ_ENTRIES", 9)
    monkeypatch.setattr(C, "RZ_VIDEOS", 7)
    m.stage_list(server["url"], C.RZ_SESSIONS)
    m.stage_get(server["url"], C.RZ_SESSIONS)
    text = capsys.readouterr().out
    assert m.problems == [] and "3 of 3 videos ready" in text and "30/31: mp4 of [30, 31] identical" in text
    with open(tmp_path / "res" / "zip_list.csv", encoding="utf-8") as f:
        assert [r["session"] for r in csv.DictReader(f)] == ["63", "38", "44", "30", "31", "45", "78", "63", "80"]
    assert (tmp_path / "video" / "38" / "b.mp4").read_bytes() == VIDEO[38]


def test_merged_stretches():
    assert m.merged([(10.0, 12.0), (14.0, 15.0), (30.0, 31.0)], 2.0, 0.5) == [(8.0, 15.5), (28.0, 31.5)]
    assert m.merged([(1.0, 2.0)], 2.0, 0.5) == [(0.0, 2.5)]
    assert m.merged([(10.0, 20.0), (11.0, 12.0)], 2.0, 0.5) == [(8.0, 20.5)]
    assert m.merged([(10.0, 12.0)], 2.0, 0.5, offset=1.5) == [(6.5, 11.0)]
    assert m.merged([(1.0, 2.0)], 2.0, 0.5, offset=5.0) == []
    with pytest.raises(ValueError):
        m.merged([(3.0, 2.0)], 2.0, 0.5)
    plan = m.sheet_plan(63, [(10.0, 12.0)], [(1.0, 3.0), (20.0, 21.0), (30.0, 31.0), (40.0, 41.0)])
    assert plan == [("P01", 63, "stretch", 8.0, 12.5), ("B1", 63, "bump", 0.0, 2.5), ("B2", 63, "bump", 18.5, 21.5), ("B3", 63, "bump", 28.5, 31.5)]


def test_stop_rule():
    row = dict(session="63", pothole_id="63-01", first_s="1", last_s="2", place="left", water="no", sure="yes", note="", line=7)
    done = [dict(row, session=x, pothole_id="Viewed", sure="", first_s="", last_s="") for x in ("63", "38", "44")]
    nine = [dict(row, pothole_id=f"63-{i:02d}") for i in range(9)]
    assert m.verdict(nine + done, (63, 38, 44), 10) == ({63: 9, 38: 0, 44: 0}, False, [])
    ten = nine + [dict(row, session="38", pothole_id="38-01", sure="Yes"), dict(row, session="44", pothole_id="44-01", sure="no")]
    assert m.verdict(ten + done[:2], (63, 38, 44), 10) == ({63: 9, 38: 1, 44: 0}, True, [44])
    for wrong in (dict(row, sure="maybe"), dict(row, last_s="0"), dict(row, session="7"), dict(row, first_s=""), dict(row, last_s="nan"), dict(row, pothole_id="")):
        with pytest.raises(m.FileProblem, match="line 7"):
            m.verdict([wrong], (63, 38, 44), 10)
    with pytest.raises(m.FileProblem):
        m.verdict([row, row], (63, 38, 44), 10)


def test_count_stage(tmp_path, monkeypatch, capsys):
    path = tmp_path / "session_potholes.csv"
    monkeypatch.setattr(C, "RZ_LABELS", path)
    head = "session,pothole_id,first_s,last_s,place,water,sure,note\r\n"
    body = "63,63-01,1.0,2.0,left,no,yes,\r\n,,,,,,,\r\n\r\n63,viewed,,,,,,\r\n38,viewed,,,,,,\r\n"
    path.write_bytes(("\ufeff" + head + body).encode("utf-8"))
    m.stage_count((63, 38, 44))
    text = capsys.readouterr().out
    assert "NO DECISION YET" in text and "missing: [44]" in text and "STOP" not in text and "GO ON" not in text
    path.write_bytes(("\ufeff" + head + body + "44,viewed,,,,,,\r\n").encode("utf-8"))
    m.problems.clear()
    m.stage_count((63, 38, 44))
    assert "total 1, needed 10: STOP" in capsys.readouterr().out and m.problems == []


def test_plan_is_cut_at_the_video_end():
    plan = [("P01", 63, "stretch", 1.0, 4.0), ("P02", 63, "stretch", 8.0, 12.0), ("B1", 63, "bump", 11.0, 14.0)]
    kept, notes = m.cut_plan(plan, 10.1)
    assert kept == [plan[0], ("P02", 63, "stretch", 8.0, 10.0)] and len(notes) == 2 and "lies after" in notes[1]


def test_video_reader_falls_back(monkeypatch, capsys):
    cv2 = pytest.importorskip("cv2")
    asked = []

    class Cap:
        def __init__(self, path, api=None):
            asked.append(api)
            self.ok = api is None

        def isOpened(self):
            return self.ok
    monkeypatch.setattr(cv2, "VideoCapture", Cap)
    assert m.open_video("a.mp4").isOpened() and asked == [cv2.CAP_FFMPEG, None] and "default reader" in capsys.readouterr().out


def picture(i, level=None):
    import numpy as np
    f = np.full((192, 108, 3), 20, np.uint8)
    f[:48] = 250
    f[60:170] = 40 + (i % 20) * 8 if level is None else level
    return f


def test_sheets_stage(tmp_path, monkeypatch, capsys):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    for s, size, turn in ((63, (108, 192), 0), (38, (192, 108), 1)):
        folder = tmp_path / "video" / str(s)
        folder.mkdir(parents=True)
        out = cv2.VideoWriter(str(folder / "v.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
        for i in range(120):
            out.write(np.rot90(picture(i), turn).copy())
        out.release()
    with open(tmp_path / "events.csv", "w", encoding="utf-8") as f:
        f.write("session,kind,event,start_s,end_s,duration_s,source,note\n63,pothole,1,3.0,5.0,2,rows,\n63,bump,1,8.0,8.5,0.5,rows,\n63,bump,2,11.5,11.8,0.3,rows,\n38,pothole,1,4.0,6.0,2,rows,\n")
    monkeypatch.setattr(C, "RZ_VIDEO_DIR", tmp_path / "video")
    monkeypatch.setattr(C, "RZ_EVENTS", tmp_path / "events.csv")
    monkeypatch.setattr(C, "RZ_SHEETS", tmp_path / "sheets")
    m.stage_sheets((63, 38), 0.0, "auto", C.RZ_BAND)
    text = capsys.readouterr().out
    assert m.problems == [], text
    assert "decoded 192 x 108, turned cw" in text and "session 38 has no bump label" in text and "B2 10.0-13.0 s cut at the end of the video, 11.75 s" in text
    names = {p.name for p in (tmp_path / "sheets").rglob("*.jpg")}
    assert names == {"look_63.jpg", "look_38.jpg", "063_P01_001.jpg", "063_P01_002.jpg", "063_P01_003.jpg", "063_B1_001.jpg", "063_B1_002.jpg", "063_B2_001.jpg", "063_B2_002.jpg", "038_P01_001.jpg", "038_P01_002.jpg", "038_P01_003.jpg"}
    with zipfile.ZipFile(tmp_path / "sheets" / "sessions_58_sheets.zip") as z:
        assert len(z.namelist()) == 14
    plan = m.sheet_plan(38, [(4.0, 6.0)], [])
    tiles, looks, info = m.read_tiles(38, tmp_path / "video" / "38" / "v.mp4", plan, "auto", C.RZ_BAND)
    assert len(tiles["P01"]) == 18 and len(looks) == 1 and looks[0].shape[0] == 960
    for slot, (t, tile) in tiles["P01"].items():
        frame = min(i for i in range(120) if i / 10 >= 2.0 + slot * 0.25 - 1e-6)
        assert t == pytest.approx(frame / 10, abs=0.002)
        assert abs(tile[tile.shape[0] // 2 - 40:tile.shape[0] // 2 + 40, 250:390].mean() - (40 + (frame % 20) * 8)) < 4


def test_real_landscape_is_flagged():
    np = pytest.importorskip("numpy")
    wide = np.full((108, 192, 3), 60, np.uint8)
    wide[:30] = 240
    assert m.maybe_landscape(wide)
    assert not m.maybe_landscape(np.rot90(picture(3), 1)) and not m.maybe_landscape(picture(3))


def test_config_and_no_comments():
    assert C.RZ_SESSIONS == (63, 38, 44) and C.RZ_STOP_BELOW == 10
    old = (ROOT / "scripts" / "06b_roadsens_check.py").read_text(encoding="utf-8")
    assert C.RZ_URL.split("/")[-1].split("?")[0] in old
    text = (ROOT / "scripts" / "58_fetch_sessions.py").read_text(encoding="utf-8")
    assert not [x for x in text.splitlines() if x.strip().startswith("#")] and os.sep

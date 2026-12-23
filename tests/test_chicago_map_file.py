import hashlib
import http.server
import json
import threading
from pathlib import Path

import numpy as np
import pytest

osmium = pytest.importorskip("osmium")
requests = pytest.importorskip("requests")

from irat import chicago_bus as B
from irat import chicago_map_file as M
from irat import config as C

ROOT = Path(__file__).resolve().parents[1]


def write_map(path, padding=0):
    T = osmium.osm.mutable
    h = osmium.io.Header()
    h.set("osmosis_replication_timestamp", "2026-12-22T21:00:00Z")
    w = osmium.SimpleWriter(str(path), header=h)
    for i in range(1, 8 + padding):
        w.add_node(T.Node(id=i, location=(-87.70 + 0.001 * i, 41.88), version=1))
    w.add_way(T.Way(id=11, nodes=[1, 2, 3], tags={"highway": "secondary"}, version=1))
    w.add_way(T.Way(id=12, nodes=[3, 4], tags={"highway": "secondary", "oneway": "yes"}, version=1))
    w.add_way(T.Way(id=13, nodes=[5, 6, 999999], tags={"highway": "primary"}, version=1))
    w.add_way(T.Way(id=14, nodes=[6, 7], tags={"highway": "primary"}, version=1))
    bus = {"type": "route", "route": "bus"}
    w.add_relation(T.Relation(id=21, members=[("n", 1, "stop"), ("w", 11, ""), ("w", 12, "forward")], tags={**bus, "network": "CTA", "ref": "9"}, version=1))
    w.add_relation(T.Relation(id=22, members=[("w", 13, ""), ("w", 777, "")], tags={**bus, "operator": "Chicago Transit Authority", "ref": "X9"}, version=1))
    w.add_relation(T.Relation(id=23, members=[("w", 14, "")], tags={**bus, "network": "Pace", "ref": "250"}, version=1))
    w.add_relation(T.Relation(id=24, members=[("w", 14, "")], tags={**bus, "network": "CTA", "ref": "1", "state": "proposed"}, version=1))
    w.add_relation(T.Relation(id=25, members=[("w", 14, "")], tags={"type": "route", "route": "train", "network": "CTA"}, version=1))
    w.add_relation(T.Relation(id=26, members=[("r", 21, "")], tags={"type": "route_master", "route": "bus", "network": "CTA"}, version=1))
    w.close()
    return path


def test_routes_are_read_from_the_file(tmp_path):
    path = write_map(tmp_path / "a.osm.pbf")
    listed, kept, ways = M.routes(path)
    assert sorted(r["id"] for r in listed) == [21, 22, 23, 24] and sorted(r["id"] for r in kept) == [21, 22]
    assert sorted(ways) == [11, 12, 13] and ways[12]["tags"]["oneway"] == "yes"
    assert np.allclose(ways[11]["points"], [(-87.699, 41.88), (-87.698, 41.88), (-87.697, 41.88)]) and len(ways[13]["points"]) == 2
    assert M.map_time(path) == "2026-12-22T21:00:00Z" and M.way_lines(path, []) == {}
    r = next(x for x in kept if x["id"] == 21)
    assert r["members"][0] == dict(type="node", ref=1, role="stop") and B.way_list(r, ways) == ([11], [12], 0)


def test_the_file_gives_the_same_shapes_as_the_online_answer(tmp_path):
    listed, kept, ways = M.routes(write_map(tmp_path / "a.osm.pbf"))
    answer = {"elements": kept + [dict(type="way", id=i, tags=w["tags"], geometry=[dict(lon=x, lat=y) for x, y in w["points"]]) for i, w in ways.items()]}
    a, b = B.route_shapes(kept, ways), B.route_shapes(B.relations_of(answer), B.ways_of(answer))
    assert a[0].equals(b[0]) and a[1].equals(b[1]) and a[2] == b[2]
    assert set(a[0]["ref"]) == {"9", "X9"} and list(a[1]["relation_id"]) == [22]
    assert B.operator_table(listed).set_index("network_or_operator").loc["Pace", "kept"] == False


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        s = self.server
        s.asked.append((self.path, self.headers.get("Range")))
        if s.mode == "busy":
            return self.answer(503, b"busy")
        if self.path == "/latest.pbf":
            self.send_response(302)
            self.send_header("Location", "/day-1.pbf")
            self.end_headers()
            return
        if self.path.endswith(".md5"):
            return self.answer(200, f"{s.md5}  latest.pbf\n".encode())
        if s.mode == "gone":
            return self.answer(404, b"")
        first, last = self.headers.get("Range", "bytes=0-").split("=")[1].split("-")
        a, b = int(first), int(last) + 1 if last else len(s.data)
        if a >= len(s.data):
            return self.answer(416, b"")
        body = s.data[a:b]
        self.send_response(206)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if s.cuts and not last:
            s.cuts -= 1
            self.wfile.write(body[:len(body) // 2])
            self.wfile.flush()
            self.connection.close()
            return
        self.wfile.write(body)

    def answer(self, code, body):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(M, "BLOCK", 4096)
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    s.data = np.random.default_rng(1).integers(0, 256, 300_000, dtype=np.uint8).tobytes()
    s.md5, s.mode, s.cuts, s.asked = hashlib.md5(s.data).hexdigest(), "", 0, []
    threading.Thread(target=s.serve_forever, daemon=True).start()
    s.url = f"http://127.0.0.1:{s.server_port}/latest.pbf"
    yield s
    s.shutdown()
    s.server_close()


def session():
    out = requests.Session()
    out.trust_env = False
    return out


def test_download_goes_on_after_cut_connections_and_is_reused(server, tmp_path):
    server.cuts = 2
    path, source, old = M.download(session(), server.url, tmp_path, sleep=lambda s: None)
    assert path.read_bytes() == server.data and not old and source["url"].endswith("/day-1.pbf")
    assert len([r for p, r in server.asked if p == "/day-1.pbf" and r not in ("bytes=0-", "bytes=0-3")]) == 2
    n = len(server.asked)
    again = M.download(session(), server.url, tmp_path, sleep=lambda s: None)
    assert again[2] and len(server.asked) == n and not (tmp_path / "map.part").exists()


def test_a_stopped_download_is_picked_up_by_the_next_run(server, tmp_path):
    server.cuts = 99
    with pytest.raises(M.MapFileError, match="goes on from where"):
        M.download(session(), server.url, tmp_path, tries=1, sleep=lambda s: None)
    assert 0 < (tmp_path / "map.part").stat().st_size < len(server.data)
    server.cuts = 0
    assert M.download(session(), server.url, tmp_path, sleep=lambda s: None)[0].read_bytes() == server.data
    assert ("/day-1.pbf", "bytes=0-") in server.asked and len([1 for p, _ in server.asked if p == "/latest.pbf"]) == 1


def test_damaged_missing_and_busy(server, tmp_path):
    server.md5 = "0" * 32
    with pytest.raises(M.MapFileError, match="damaged"):
        M.download(session(), server.url, tmp_path, sleep=lambda s: None)
    assert not list(tmp_path.iterdir())
    server.mode = "gone"
    (tmp_path / "map.json").write_text(json.dumps(dict(url=server.url.replace("latest", "day-0"), md5="1" * 32, saved_on="2026-12-01")))
    with pytest.raises(M.MapFileError, match="newer one"):
        M.download(session(), server.url, tmp_path, sleep=lambda s: None)
    assert not (tmp_path / "map.json").exists()
    server.mode = "busy"
    with pytest.raises(M.MapFileError, match="503"):
        M.download(session(), server.url, tmp_path, sleep=lambda s: None)


def test_script_uses_the_file_by_default_and_has_no_comments():
    text = (ROOT / "scripts" / "56_chicago_bus_routes.py").read_text(encoding="utf-8")
    assert "if args.overpass else from_map_file(args.refresh)" in text and C.CHICAGO_BUS_MAP_URL.startswith("https://download.geofabrik.de/")
    for p in (ROOT / "irat" / "chicago_map_file.py", ROOT / "scripts" / "56_chicago_bus_routes.py"):
        assert not [x for x in p.read_text(encoding="utf-8").splitlines() if x.strip().startswith("#")]
    assert "osmium" in (ROOT / "requirements.txt").read_text()

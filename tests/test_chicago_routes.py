import json

import numpy as np
import pandas as pd
import pytest
import shapely
from pyproj import Transformer

from irat import chicago_bus as B
from irat import config as C
from irat import sim_passes as P
from irat.geo import hex_cells

UP = Transformer.from_crs(4326, C.UTM_CHICAGO, always_xy=True)
DOWN = Transformer.from_crs(C.UTM_CHICAGO, 4326, always_xy=True)
X0, Y0 = UP.transform(-87.70, 41.88)


def _way(i, pts, **tags):
    lon, lat = DOWN.transform([X0 + p[0] for p in pts], [Y0 + p[1] for p in pts])
    return dict(type="way", id=i, tags=dict(highway="secondary", **tags), geometry=[dict(lat=a, lon=o) for a, o in zip(lat, lon)])


def _rel(i, ways, ref="9", roles=None, **tags):
    tags = dict(type="route", route="bus", **{"network": "CTA", **tags})
    if ref is not None:
        tags["ref"] = ref
    roles = roles or [""] * len(ways)
    return dict(type="relation", id=i, tags=tags, members=[dict(type="node", ref=1, role="stop")] + [dict(type="way", ref=w, role=r) for w, r in zip(ways, roles)])


def _area(size=100000.0):
    return shapely.box(X0 - size, Y0 - size, X0 + size, Y0 + size)


def _pieces(pts):
    lon, lat = DOWN.transform([X0 + p[0] for p in pts], [Y0 + p[1] for p in pts])
    d = pd.DataFrame({"piece_id": np.arange(len(pts)), "lat": lat, "lon": lon, "length_m": 25.0})
    return d.assign(cell=hex_cells(lat, lon, C.H3_RESOLUTION))


class Answer:
    def __init__(self, code, body):
        self.status_code, self.body, self.text = code, body, str(body)

    def json(self):
        if isinstance(self.body, str):
            raise ValueError("not JSON")
        return self.body


class Session:
    def __init__(self, answers):
        self.answers, self.urls = list(answers), []

    def post(self, url, data=None, headers=None, timeout=None):
        self.urls.append(url)
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a


GOOD = {"elements": [], "osm3s": {"timestamp_osm_base": "2026-12-23T00:00:00Z"}}


def test_queries():
    assert "(41.60000,-87.90000,42.10000,-87.50000)" in B.list_query((41.6, -87.9, 42.1, -87.5)) and "out tags" in B.list_query((1, 2, 3, 4))
    assert "relation(id:5,7)" in B.detail_query([5, 7]) and "way(r.r)" in B.detail_query([5])
    with pytest.raises(ValueError):
        B.detail_query([])


def test_ask_retries_then_gives_up():
    waits = []
    s = Session([TimeoutError(), Answer(429, "busy"), Answer(200, "<html>"), Answer(200, {"elements": [], "remark": "runtime error: timed out"}), Answer(200, GOOD)])
    assert B.ask(s, "q", urls=("a", "b"), sleep=waits.append) == GOOD
    assert s.urls == ["a", "b", "a", "b", "a"] and waits == [15.0, 30.0, 60.0, 120.0]
    with pytest.raises(B.OverpassError, match="gave up"):
        B.ask(Session([Answer(504, "")] * 3), "q", tries=3, sleep=lambda w: None)
    with pytest.raises(B.OverpassError, match="400"):
        B.ask(Session([Answer(400, "bad query")]), "q", sleep=lambda w: None)


def test_cache_is_used_the_second_time(tmp_path):
    s = Session([Answer(200, dict(GOOD))])
    a, old = B.cached(s, "q", tmp_path)
    b, again = B.cached(s, "q", tmp_path)
    assert not old and again and a == b and len(s.urls) == 1 and len(list(tmp_path.glob("*.json"))) == 1 and not list(tmp_path.glob("*.part"))


def test_only_the_cta_is_kept():
    assert B.is_ours({"network": "CTA"}) and B.is_ours({"operator": "Chicago Transit Authority"}) and B.is_ours({"network": "Pace; CTA"}) and B.is_ours({"network": "CTA Bus"})
    assert not B.is_ours({"network": "Pace"}) and not B.is_ours({}) and not B.is_ours({"operator": "Octa Lines"}) and not B.is_ours({"name": "CTA 9"})
    assert not B.in_service({"state": "proposed"}) and B.in_service({})
    t = B.operator_table([_rel(1, []), _rel(2, [], ref="X9"), _rel(3, [], network="Pace", ref="250"), dict(type="relation", id=4, tags={})]).set_index("network_or_operator")
    assert t.loc["CTA", "relations"] == 2 and t.loc["CTA", "distinct_refs"] == 2 and t.loc["CTA", "kept"] and not t.loc["Pace", "kept"] and not t.loc[B.NO_NAME, "kept"]


def test_unordered_and_reversed_ways_become_one_line():
    data = {"elements": [_way(1, [(0, 0), (100, 0)]), _way(2, [(300, 0), (200, 0)]), _way(3, [(100, 0), (150, 0), (200, 0)])]}
    lines = B.assemble([2, 1, 3, 1], B.ways_of(data), UP)
    assert len(lines) == 1 and lines[0].length == pytest.approx(300, abs=0.01) and B.groups_apart(lines) == 1


def test_gaps_and_broken_ways():
    w = B.ways_of({"elements": [_way(1, [(0, 0), (100, 0)]), _way(2, [(500, 0), (600, 0)]), _way(3, [(5, 5)]), dict(type="way", id=4, geometry=[None, None]), _way(5, [(700, 0), (700, 0)])]})
    assert B.groups_apart(B.assemble([1, 2], w, UP)) == 2 and B.assemble([5], w, UP) == [] and B.groups_apart([]) == 0
    shapes, broken, _ = B.route_shapes([_rel(10, [1, 2, 3, 4, 99]), _rel(11, [98], ref="8")], w)
    assert shapes["way_ids"].tolist() == [[1, 2]] and shapes["weight"].tolist() == [1.0]
    b = broken.set_index("relation_id")
    assert b.loc[10, "members_without_line"] == 3 and b.loc[11, "ways_used"] == 0


def test_platforms_and_stops_are_left_out():
    w = B.ways_of({"elements": [_way(1, [(0, 0), (100, 0)]), _way(2, [(0, 9), (9, 9)]), _way(3, [(0, 9), (9, 9)], public_transport="platform")]})
    assert B.way_list(_rel(1, [1, 2, 3], roles=["", "platform", ""]), w) == ([1], [], 0)


def test_two_directions_share_the_passes():
    w = B.ways_of({"elements": [_way(1, [(0, 0), (100, 0)]), _way(2, [(100, 0), (200, 0)], oneway="yes"), _way(3, [(200, 30), (100, 0)], oneway="yes")]})
    s, _, dropped = B.route_shapes([_rel(1, [1, 2], to="East"), _rel(2, [1, 3], to="West"), _rel(3, [1, 2], to="East")], w)
    assert dropped == [3] and s["weight"].tolist() == [0.5, 0.5] and s["relations_of_ref"].tolist() == [2, 2]


def test_one_relation_for_both_directions():
    w = B.ways_of({"elements": [_way(1, [(0, 0), (100, 0)]), _way(2, [(100, 0), (200, 0)]), _way(3, [(200, 200), (100, 0)], oneway="yes")]})
    s, _, _ = B.route_shapes([_rel(1, [1, 2, 3], roles=["", "forward", ""])], w)
    assert s["way_ids"].tolist() == [[1, 2, 3], [1]] and s["weight"].tolist() == [0.5, 0.5]
    loop, _, _ = B.route_shapes([_rel(1, [3])], w)
    assert loop["weight"].tolist() == [1.0]


def test_refs_are_cleaned_and_missing_refs_are_marked():
    w = B.ways_of({"elements": [_way(1, [(0, 0), (100, 0)])]})
    s, _, _ = B.route_shapes([_rel(1, [1], ref=" x9 "), _rel(2, [1], ref="X9", to="b"), _rel(3, [1], ref=None, name="Shuttle")], w)
    assert sorted(s["ref"].unique()) == ["NAME:Shuttle", "X9"] and s.loc[s["has_ref"], "ref"].nunique() == 1


def test_clip_and_cell_lengths_add_up():
    w = B.ways_of({"elements": [_way(1, [(-1000, 0), (2000, 0)])]})
    s, _, _ = B.route_shapes([_rel(1, [1])], w)
    info, lines = B.shape_lines(s, w, shapely.box(X0, Y0 - 50, X0 + 5000, Y0 + 50), UP)
    assert info["km_total"].iloc[0] == pytest.approx(3.0, abs=1e-4) and info["km_city"].iloc[0] == pytest.approx(2.0, abs=1e-4)
    cells = B.shape_cells(info["shape_id"], lines, C.H3_RESOLUTION, DOWN)
    assert cells["length_m"].sum() == pytest.approx(2000, abs=0.1) and cells["cell"].nunique() > 3
    info, lines = B.shape_lines(s, w, shapely.box(X0, Y0 + 500, X0 + 10, Y0 + 510), UP)
    assert info["km_city"].iloc[0] == 0 and B.shape_cells(info["shape_id"], lines, 9, DOWN).empty


def test_coverage_has_the_shape_the_simulator_needs(tmp_path):
    w = B.ways_of({"elements": [_way(1, [(0, 0), (400, 0)]), _way(2, [(400, 0), (1500, 0)], oneway="yes"), _way(3, [(1500, 100), (400, 0)], oneway="yes")]})
    s, _, _ = B.route_shapes([_rel(1, [1, 2], to="E"), _rel(2, [1, 3], to="W"), _rel(3, [1], ref="20")], w)
    info, lines = B.shape_lines(s, w, _area(), UP)
    info = B.add_trips(info)
    cells = B.shape_cells(info["shape_id"], lines, C.H3_RESOLUTION, DOWN)
    pieces = _pieces([(200, 10), (1400, 10), (1400, 90), (200, 100)])
    t = B.coverage_tables(info, lines, cells, pieces, UP)
    assert t["piece_trips"]["T_wd"].tolist() == [200, 50, 50, 0]
    t["piece_trips"].to_csv(tmp_path / "piece_trips.csv.gz", index=False)
    t["cover_cells"].to_csv(tmp_path / "cover_cells_res9.csv.gz", index=False)
    t["jitter"].to_csv(tmp_path / "jitter_res9_sd5.csv.gz", index=False)
    cov = B.load_coverage(pieces, tmp_path)
    assert set(cov) == {"res", "cells", "N", "Lbar_m", "piece_cell", "f", "stay", "alt"} and cov["f"].shape == (4, 3) and cov["f"][3].max() == 0
    assert list(cov["cells"][cov["piece_cell"]]) == pieces["cell"].tolist()
    truth = pd.DataFrame({"piece_idx": [0, 1], "appear_day": [0, 0], "repair_day": [366, 366]})
    r = P.simulate_passes(1, truth, cov, share=B.equipped_share(10), d=0.5, fa_per_km=0.0, start_date="2024-01-01", days=366)
    c = cov["piece_cell"][0]
    assert r["n_pass"].shape == (366, len(cov["cells"])) and r["n_pass"][:, c].mean() == pytest.approx(0.1 * cov["N"][0][c], rel=0.1)
    assert r["diag"]["pothole_passes"] == pytest.approx(366 * (20 + 5), rel=0.1)


def test_capped_pieces_by_hand():
    cov = dict(N=np.array([[10, 0], [10, 0], [10, 0]]), piece_cell=np.array([0, 0, 1, 0]))
    t = pd.DataFrame({"T_wd": [5.0, 20.0, 5.0, 0.0], "T_sat": [5.0, 20.0, 5.0, 0.0], "T_sun": [5.0, 20.0, 5.0, 0.0]})
    c = B.capped_pieces(t, cov)
    assert c["covered"] == 3 and c["capped_share"] == pytest.approx(1 / 3) and c["no_cell_share"] == pytest.approx(1 / 3) and c["passes_lost_share"] == pytest.approx(15 / 30)
    assert B.capped_pieces(t * 0, cov)["passes_lost_share"] is None


def test_weights_must_add_up():
    with pytest.raises(ValueError):
        B.add_trips(pd.DataFrame({"ref": ["9", "9"], "weight": [0.5, 0.4]}))
    t = B.add_trips(pd.DataFrame({"ref": ["9", "9"], "weight": [0.5, 0.5]}))
    assert t["trips_weekday"].sum() == C.CHICAGO_BUS_SLOTS


def test_sweep_shares():
    assert [B.equipped_share(n) for n in C.CHICAGO_BUS_PASSES_SWEEP] == [0.01, 0.03, 0.05, 0.10] and C.CHICAGO_BUS_PASSES in C.CHICAGO_BUS_PASSES_SWEEP
    with pytest.raises(ValueError):
        B.equipped_share(101)


def test_relations_are_read_once():
    d = json.loads(json.dumps({"elements": [_rel(1, [1]), _rel(1, [1]), _way(1, [(0, 0), (1, 0)])]}))
    assert len(B.relations_of(d)) == 1 and list(B.ways_of(d)) == [1] and B.relations_of({}) == []

"""Phase 5: script 24 (Chicago road cells and cell graph). No internet: small hand-made graphs, lines and report
tables stand in for the downloads."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("roads24", ROOT / "scripts" / "24_chicago_roads_cells.py")
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
from irat import config as C  # noqa: E402

LOOP = (41.8781, -87.6298)      # a point in the Chicago Loop


def _graph():
    import networkx as nx
    G = nx.MultiDiGraph(crs="EPSG:4326")
    for n, (x, y) in {1: (-87.630, 41.878), 2: (-87.628, 41.878), 3: (-87.626, 41.878), 4: (-87.628, 41.880)}.items():
        G.add_node(n, x=x, y=y)
    G.add_edge(1, 2, 0, highway="primary", length=166.0, oneway=False, reversed=False)       # two-way
    G.add_edge(2, 1, 0, highway="primary", length=166.0, oneway=False, reversed=True)
    G.add_edge(2, 3, 0, highway=["residential", "trunk"], length=166.0, oneway=True, reversed=False)
    G.add_edge(2, 4, 0, highway="service", service="alley", length=222.0, oneway=True, reversed=False)
    return G


# ---------------- road classes ----------------
def test_feature_class_mapping():
    assert s.feature_class("motorway_link") == "motorway_trunk"
    assert s.feature_class("trunk") == "motorway_trunk"
    assert s.feature_class("primary_link") == "primary"
    assert s.feature_class("tertiary") == "tertiary"
    assert s.feature_class("living_street") == "residential"
    assert s.feature_class("service", "alley") == "alley"
    assert s.feature_class("service", ["alley", "driveway"]) == "alley"
    assert s.feature_class("service", None) == "other"
    assert s.feature_class("service", float("nan")) == "other"
    assert s.feature_class("unclassified") == "other"


def test_edges_two_way_once_and_alley_kept():
    e = s.edges_from_graph(_graph())
    assert len(e) == 3 and e["edge_id"].is_unique
    assert sorted(e["feature_class"]) == ["alley", "motorway_trunk", "primary"]       # list tag -> most important one
    assert sorted(e["road_class"]) == ["arterial", "arterial", "other"]


# ---------------- geometry joins ----------------
def test_inside_polygon_join():
    import shapely
    poly = shapely.box(-87.7, 41.8, -87.6, 41.9)
    got = s.inside_polygon([41.85, 41.85, 41.95], [-87.65, -87.5, -87.65], poly)
    assert list(got) == [True, False, False]
    assert len(s.inside_polygon([], [], poly)) == 0


def test_query_polygon_is_wider():
    import shapely
    p = shapely.box(-87.7, 41.8, -87.6, 41.9)
    q = s.query_polygon(p)
    assert q.contains(p) and q.area > p.area
    with pytest.raises(ValueError):
        s.query_polygon(shapely.Polygon())


def test_sample_positions_ends_and_spacing():
    idx, d = s.sample_positions([25.0, 10.0, 0.0, 3.0], 10.0)
    for i, L in enumerate([25.0, 10.0, 3.0]):
        j = [0, 1, 3][i]
        di = d[idx == j]
        assert di[0] == 0.0 and di[-1] == pytest.approx(L)              # both ends present
        assert np.diff(di).max() <= 10.0 + 1e-9                         # never more than the step
    assert (idx == 2).sum() == 1                                        # zero-length line: one point
    with pytest.raises(ValueError):
        s.sample_positions([5.0], 0.0)


# ---------------- cell table (piece -> cell join) ----------------
def test_cell_table_adds_up():
    t = s.cell_table(["a", "a", "b"], ["primary", "alley", "primary"], [10.0, 5.0, 7.0])
    assert len(t) == 2 and t["road_m"].sum() == 22.0
    a = t.set_index("cell").loc["a"]
    assert a["m_primary"] == 10.0 and a["m_alley"] == 5.0 and a["road_m"] == 15.0
    assert [c for c in t.columns if c.startswith("m_")] == [f"m_{c}" for c in s.FEATURE_CLASSES]
    with pytest.raises(ValueError):
        s.cell_table(["a"], ["highway"], [1.0])


# ---------------- graph ----------------
def test_cell_steps_within_lines_only():
    st = s.cell_steps([0, 0, 0, 1, 1, 2], ["x", "x", "y", "z", "y", "w"])
    pairs = {(r.cell_a, r.cell_b): r.crossings for r in st.itertuples()}
    assert pairs == {("x", "y"): 1, ("y", "z"): 1}                      # line 0 -> 1 jump (y -> z) not joined
    st2 = s.cell_steps([0, 0, 0], ["b", "a", "b"])
    assert len(st2) == 1 and st2.iloc[0]["crossings"] == 2 and st2.iloc[0]["cell_a"] == "a"
    assert s.cell_steps([0], ["a"]).empty


def test_graph_links_real_h3_neighbours():
    import h3
    c0 = h3.latlng_to_cell(*LOOP, 9)
    ring1 = sorted(h3.grid_ring(c0, 1))
    far = sorted(h3.grid_ring(c0, 2))[0]
    rows = [(min(c0, ring1[0]), max(c0, ring1[0]), 3), (min(c0, far), max(c0, far), 1),
            (min(c0, ring1[1]), max(c0, ring1[1]), 2)]
    steps = pd.DataFrame(rows, columns=["cell_a", "cell_b", "crossings"])
    links, skipped, total = s.graph_links(steps, [c0, ring1[0], far])       # ring1[1] is not a road cell
    assert len(links) == 1 and set(links.iloc[0][["cell_a", "cell_b"]]) == {c0, ring1[0]}
    assert skipped == 1 and total == 4
    assert all(h3.grid_distance(a, b) == 1 for a, b in zip(links["cell_a"], links["cell_b"]))


def test_graph_stats():
    links = pd.DataFrame({"cell_a": ["a", "b"], "cell_b": ["b", "c"], "crossings": [1, 1]})
    g = s.graph_stats(["a", "b", "c", "d"], links)
    assert g["groups"] == 2 and g["largest"] == 3 and g["isolated"] == 1 and g["degree"]["b"] == 2


def test_graph_on_a_real_line_links_neighbours():
    # 1 km east-west through the Loop sampled every 10 m: every step is between H3 neighbours
    import h3
    lon = np.linspace(-87.640, -87.628, 101)
    cells = [h3.latlng_to_cell(LOOP[0], float(x), 9) for x in lon]
    st = s.cell_steps(np.zeros(len(cells), int), cells)
    links, skipped, _ = s.graph_links(st, set(cells))
    assert skipped == 0 and len(links) == len(set(cells)) - 1


# ---------------- 311 reports (report -> cell join) ----------------
def _parsed():
    d = pd.to_datetime
    old = pd.DataFrame({"date": d(["2018-12-17", "2018-12-18", "2018-12-18", "2012-05-01"]),
                        "lat": [41.88, 41.88, 41.88, 0.0], "lon": [-87.63, -87.63, -87.63, 0.0],
                        "dup": [False, False, True, False]})
    new = pd.DataFrame({"date": d(["2018-12-18", "2018-12-19", "2019-02-01", "2019-02-02", "2019-02-03", "2019-02-04"]),
                        "lat": [41.88, 41.88, 41.88, 41.88, 45.0, np.nan], "lon": [-87.63] * 6,
                        "dup": [False, False, True, False, False, False], "canceled": [False, False, False, True, False, False]})
    return old, new


def test_stitched_reports_rules():
    old, new = _parsed()
    p = s.stitched_reports(old, new)
    # old: 2 non-dup up to the switch day (2018-12-18) with coordinates; the 0,0 row dropped
    # new: only 2018-12-19 (the 18th belongs to old; dup, canceled, outside box and missing dropped)
    assert sorted(p["ym"]) == ["2018-12", "2018-12", "2018-12"]
    assert len(p) == 3


def test_universe_reports_years_and_gap():
    cm = pd.DataFrame({"cell": list("abcdef"), "ym": ["2010-12", "2012-01", "2018-12", "2019-01", "2020-12", "2021-01"]})
    u = s.universe_reports(cm)
    assert list(u["cell"]) == ["b", "e"]                       # 2010 too early, gap months out, 2021 after the years


def test_join_cells():
    counts = pd.Series({"a": 5, "b": 2, "c": 1})
    j = s.join_cells(counts, ["a", "c", "z"])
    assert list(j["with_road"].index) == ["a", "c"] and list(j["without_road"].index) == ["b"]
    assert j["without_road"].sum() == 2 and j["road_no_report"] == ["z"]


def test_share_no_division_by_zero():
    assert s.share(1, 0) is None and s.share(1, 4) == 0.25 and s.pct(None) == "n/a"


# ---------------- saved outputs ----------------
def test_saved_outputs_when_present():
    d = C.PROCESSED / "chicago"
    f = d / f"road_cells_res{C.H3_RESOLUTION}.csv.gz"
    if not f.exists():
        pytest.skip("run script 24 first")
    import h3
    cells = pd.read_csv(f)
    p = pd.read_csv(d / "road_pieces_chicago.csv.gz")
    g = pd.read_csv(d / f"cell_graph_res{C.H3_RESOLUTION}.csv.gz")
    assert cells["cell"].is_unique and (cells["road_m"] > 0).all()
    assert cells["road_m"].sum() == pytest.approx(p["length_m"].sum(), rel=1e-3)
    m = [c for c in cells.columns if c.startswith("m_")]
    assert np.allclose(cells[m].sum(axis=1), cells["road_m"], atol=0.1)
    rc = set(cells["cell"])
    assert g["cell_a"].isin(rc).all() and g["cell_b"].isin(rc).all() and (g["cell_a"] < g["cell_b"]).all()
    sample = g.sample(min(len(g), 500), random_state=0)
    assert all(h3.grid_distance(a, b) == 1 for a, b in zip(sample["cell_a"], sample["cell_b"]))

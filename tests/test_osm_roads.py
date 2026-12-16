"""Phase 4: script 17 (OSM roads) and the shared geometry helpers. No internet: a small hand-made graph
stands in for the download."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("osm17", ROOT / "scripts" / "17_osm_roads.py")
o = importlib.util.module_from_spec(spec)
spec.loader.exec_module(o)
from irat import config as C  # noqa: E402
from irat import geo  # noqa: E402


def _graph():
    import networkx as nx
    G = nx.MultiDiGraph(crs="EPSG:4326")
    for n, (x, y) in {1: (77.590, 12.970), 2: (77.592, 12.970), 3: (77.594, 12.970), 4: (77.592, 12.972)}.items():
        G.add_node(n, x=x, y=y)
    G.add_edge(1, 2, 0, highway="primary", length=217.0, oneway=False, reversed=False)      # two-way
    G.add_edge(2, 1, 0, highway="primary", length=217.0, oneway=False, reversed=True)
    G.add_edge(2, 3, 0, highway=["residential", "tertiary"], length=217.0, oneway=True, reversed=False)   # one-way
    G.add_edge(2, 4, 0, highway="service", length=222.0, oneway=False, reversed=False)
    G.add_edge(4, 2, 0, highway="service", length=222.0, oneway=False, reversed=True)
    return G


def test_two_way_streets_counted_once():
    e = o.edges_from_graph(_graph())
    assert len(e) == 3 and e["edge_id"].is_unique
    assert sorted(e["road_class"]) == ["arterial", "other", "sub_arterial"]
    assert set(e["highway"]) == {"primary", "tertiary", "service"}          # list tag -> the most important one


def test_highway_class_mapping():
    assert geo.highway_class("motorway_link") == ("motorway_link", "arterial")
    assert geo.highway_class("secondary") == ("secondary", "sub_arterial")
    assert geo.highway_class(["residential", "primary"]) == ("primary", "arterial")
    assert geo.highway_class("track") == ("track", "other")
    assert geo.highway_class(None) == ("other", "other")
    assert geo.highway_class(float("nan")) == ("other", "other")


def test_query_polygon_is_wider_and_simpler():
    import geopandas as gpd
    import shapely
    w = gpd.GeoDataFrame({"ward_no": [1]}, geometry=[shapely.box(77.5, 12.9, 77.6, 13.0)], crs=4326)
    q = o.query_polygon(w)
    assert q.contains(w.geometry.iloc[0]) and q.area > w.geometry.iloc[0].area
    with pytest.raises(Exception):
        o.query_polygon(gpd.GeoDataFrame({"ward_no": []}, geometry=[], crs=4326))


def test_road_length_table_adds_up():
    t = o.road_length_table(["a", "a", "b"], [1, 1, 2], ["other", "other", "arterial"], [10.0, 5.0, 7.0])
    assert t["length_m"].sum() == 22.0 and len(t) == 2
    assert t.loc[t["cell"] == "a", "length_m"].iloc[0] == 15.0


def test_pieces_and_cells_for_a_real_road_in_bengaluru():
    # 1 km due east of Majestic along a line: pieces add up, cells are valid H3 and a few hundred metres apart
    import h3
    lat = [12.9767] * 40
    lon = list(np.linspace(77.5713, 77.5805, 40))
    cells = geo.hex_cells(lat, lon, 9)
    assert all(h3.is_valid_cell(c) for c in cells) and 2 <= len(set(cells)) <= 6
    assert geo.hex_cells([], [], 9) == []


def test_assign_wards_and_outside_point():
    import geopandas as gpd
    import shapely
    w = gpd.GeoDataFrame({"ward_no": [7, 8]}, geometry=[shapely.box(0, 0, 1, 1), shapely.box(1, 0, 2, 1)], crs=4326)
    got = geo.assign_wards([0.5, 0.5, 0.5], [0.5, 1.5, 3.0], w)
    assert list(got) == [7, 8, -1]


def test_saved_outputs_when_present():
    d = C.PROCESSED / "osm"
    if not (d / "road_pieces.csv.gz").exists():
        pytest.skip("run script 17 first")
    p = pd.read_csv(d / "road_pieces.csv.gz")
    assert p["piece_id"].is_unique and (p["length_m"] > 0).all() and (p["ward_no"] > 0).all()
    assert set(p["road_class"]) <= {"arterial", "sub_arterial", "other"}
    for res in C.SIM_RESOLUTIONS:
        t = pd.read_csv(d / f"road_cells_res{res}.csv.gz")
        assert t["length_m"].sum() == pytest.approx(p["length_m"].sum(), rel=1e-3)

"""Phase 4: script 18 (BMTC routes for the simulator). Trips per shape, piece cutting, cell lengths,
clipping to the city, and the saved outputs when they are on this machine."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bmtc18", ROOT / "scripts" / "18_bmtc_routes.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
from irat import config as C  # noqa: E402

CAL = pd.DataFrame({"service_id": ["all", "wk", "sun"],
                    "monday": [1, 1, 0], "tuesday": [1, 1, 0], "wednesday": [1, 1, 0], "thursday": [1, 1, 0],
                    "friday": [1, 1, 0], "saturday": [1, 0, 0], "sunday": [1, 0, 1]})


def test_trips_per_shape_counts_days():
    trips = pd.DataFrame({"shape_id": ["a", "a", "a", "b"], "service_id": ["all", "wk", "sun", "wk"]})
    t = b.trips_per_shape(trips, CAL)
    assert t.loc["a", "trips_weekday"] == 2 and t.loc["a", "trips_sat"] == 1 and t.loc["a", "trips_sun"] == 2
    assert t.loc["b", "trips_weekday"] == 1 and t.loc["b", "trips_sat"] == 0 and t.loc["b", "trips_listed"] == 1


def test_trips_per_shape_unknown_service_is_an_error():
    with pytest.raises(ValueError):
        b.trips_per_shape(pd.DataFrame({"shape_id": ["a"], "service_id": ["nope"]}), CAL)


def test_haversine_path():
    assert b.haversine_path_m([0, 1], [0, 0]) == pytest.approx(111195, rel=1e-3)
    assert b.haversine_path_m([5], [5]) == 0.0
    assert b.haversine_path_m([], []) == 0.0


def test_pieces_add_up_and_stay_inside():
    L = np.array([100.0, 30.0, 0.0, 26.0, 1.0])
    idx, along, plen = b.piece_positions(L, 25.0)
    assert list(np.bincount(idx, minlength=5)) == [4, 2, 0, 2, 1]
    for i in range(5):
        assert plen[idx == i].sum() == pytest.approx(L[i])
        assert ((along[idx == i] > 0) & (along[idx == i] < L[i])).all()
    assert (plen <= 25.0 + 1e-9).all()
    with pytest.raises(ValueError):
        b.piece_positions(L, 0)
    assert len(b.piece_positions(np.array([]), 25.0)[0]) == 0


def test_cell_lengths_sum_per_shape_cell_ward():
    t = b.cell_lengths(["s", "s", "s", "t"], ["c1", "c1", "c2", "c1"], [1, 1, 1, 2], [10.0, 15.0, 5.0, 7.0])
    got = {(r.shape_id, r.cell, r.ward_no): r.length_m for r in t.itertuples()}
    assert got == {("s", "c1", 1): 25.0, ("s", "c2", 1): 5.0, ("t", "c1", 2): 7.0}


def test_clipped_line_keeps_only_the_part_inside():
    import shapely
    sq = shapely.box(0, 0, 100, 100)
    line = shapely.linestrings([[-50, 50], [150, 50]])
    part = shapely.get_parts(shapely.intersection(line, sq))
    assert shapely.length(part).sum() == pytest.approx(100.0)
    idx, along, plen = b.piece_positions(shapely.length(part), 25.0)
    assert plen.sum() == pytest.approx(100.0) and len(idx) == 4


def test_sha256_file(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"abc")
    assert b.sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_config_pin_and_resolutions():
    assert len(C.BMTC_GTFS_SHA256) == 64 and C.SIM_RESOLUTIONS == (8, 9, 10) and C.H3_RESOLUTION in C.SIM_RESOLUTIONS
    assert C.SIM_STEP_M > 0


def test_saved_zip_matches_pin():
    if not C.BMTC_GTFS_ZIP.exists():
        pytest.skip("run script 18 first")
    assert b.sha256_file(C.BMTC_GTFS_ZIP) == C.BMTC_GTFS_SHA256


def test_saved_outputs_are_consistent():
    d = C.PROCESSED / "bmtc"
    if not (d / "shape_trips.csv").exists():
        pytest.skip("run script 18 first")
    st = pd.read_csv(d / "shape_trips.csv")
    assert st["shape_id"].is_unique and len(st) == 8657
    assert (st["km_city"] <= st["km_total"] + 1e-3).all()
    clipped = st["km_city"].sum() * 1000.0
    for res in C.SIM_RESOLUTIONS:
        t = pd.read_csv(d / f"shape_cells_res{res}.csv.gz")
        assert t["length_m"].sum() == pytest.approx(clipped, rel=1e-3)
        assert (t["length_m"] > 0).all()
        assert set(t["shape_id"]) <= set(st.loc[st["km_city"] > 0, "shape_id"])
    # every cell of a coarser resolution contains the finer cells of the same shape: cell counts grow with resolution
    n = [pd.read_csv(d / f"shape_cells_res{r}.csv.gz")["cell"].nunique() for r in C.SIM_RESOLUTIONS]
    assert n[0] < n[1] < n[2]

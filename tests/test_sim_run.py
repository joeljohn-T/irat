"""Phase 4: one simulated year end to end (irat/sim_run.py) on a tiny made-up city, and the tuning rule."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from irat import config as C
from irat import sim_map as M
from irat import sim_passes as P
from irat import sim_run as R
from irat import sim_truth as S

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("sim21", ROOT / "scripts" / "21_sim_map.py")
s21 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s21)


class FakeInputs:
    """19 cells in a disk, one road piece in each, every piece on a busy route."""

    def __init__(self):
        import h3
        cells = sorted(h3.grid_disk(h3.latlng_to_cell(12.97, 77.59, 9), 2))
        n = len(cells)
        self.pieces = pd.DataFrame({"piece_id": range(n), "ward_no": 1, "length_m": 25.0})
        self.counts = pd.Series({1: 100}, name="fms_potholes")
        self.standing = 30
        ct = pd.DataFrame({"cell": cells, "N_wd": 60, "N_sat": 60, "N_sun": 60, "Lbar_m": 300.0})
        self._cov = P.build_coverage(9, cells, np.full((n, 3), 60.0), ct, np.ones(n), np.array([None] * n, dtype=object))
        self._cent = M.cell_centres_m(list(self._cov["cells"]))

    def cov(self, res, sd):
        return self._cov, self._cent

    def probs(self, mode):
        return S.piece_probabilities(self.pieces["ward_no"].to_numpy(), self.pieces["length_m"].to_numpy(), mode, self.counts)


def test_default_cfg_rejects_unknown_setting():
    assert R.default_cfg(share=0.1)["share"] == 0.1
    with pytest.raises(KeyError):
        R.default_cfg(shre=0.1)


def test_run_seed_structure_and_accurate_detector():
    cfg = R.default_cfg(d=0.99, fa=0.0, share=1.0, repair_median=20, gps_sd=0.0)
    rows = R.run_seed(1, cfg, FakeInputs(), dict(map=[0.5], b1=[1.0], b2=[(1.0, 3)]))
    df = pd.DataFrame(rows)
    assert sorted(df["method"]) == ["B1", "B2", "map"]
    for c in ("fa_cell_days", "appear_median", "detect_route_never", "repair_median_cens", "repair_never"):
        assert c in df.columns
    m = df[df["method"] == "map"].iloc[0]
    assert m["appear_n"] > 0 and m["appear_never"] <= 0.1 and m["detect_route_never"] <= 0.1      # near-perfect detector, no false alarms
    assert m["fa_cell_days"] < 0.05 * 19 * C.SIM_DAYS
    again = pd.DataFrame(R.run_seed(1, cfg, FakeInputs(), dict(map=[0.5], b1=[1.0], b2=[(1.0, 3)])))
    pd.testing.assert_frame_equal(df, again)                                                         # same seed, same numbers


def test_pick_matched_rule():
    t = pd.DataFrame({
        "method": ["map", "map", "B1", "B1", "B2", "B2", "B2"],
        "param": ["0.5", "0.9", "1.0", "4.0", "(1.0, 5)", "(4.0, 5)", "(4.0, 20)"],
        "fa_cell_days": [1000, 300, 5000, 1050, 1060, 990, 1500],
        "repair_median_cens": [1, 2, 365, 365, 30, 10, 3],
        "appear_median_cens": [1, 2, 0, 0, 0, 0, 0]})
    pick, g = R.pick_matched(t, 1000.0, 0.10)
    assert pick["map"] == "0.5" and pick["B1"] == "4.0"             # B1: only the 4.0 setting is within 10% of the target
    assert pick["B2"] == "(4.0, 5)"                                 # lowest repair delay among those within 10% (1500 is too many)
    assert R.pick_matched(t, 100.0, 0.10)[0]["B1"] is None          # nothing reaches a target of 100


def test_script_21_grids_and_tuning_seed_rule():
    q = s21.grids(True)
    full = s21.grids(False)
    assert len(full["b2"]) == len(C.B2_THRESHOLD_GRID) * len(C.B2_CLEAR_GRID) and len(full["b1"]) == len(C.B1_THRESHOLD_GRID)
    assert len(q["b1"]) < len(full["b1"]) and set(q["map"]) == set(C.MAP_THRESHOLD_GRID)
    assert C.MATCH_FA_THRESHOLD in C.MAP_THRESHOLD_GRID


def test_saved_summary_of_script_21_has_no_problems():
    import json
    f = C.RESULTS / "phase4_21_map" / "summary_21.json"
    if not f.exists():
        pytest.skip("script 21 has not been run here")
    d = json.loads(f.read_text())
    assert d["problems"] == [] and set(d["seeds"]) <= set(C.SIM_SEEDS_TUNE)

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import page_facts as P

SAVED = P.RESULTS / P.SUMMARY


def passes(*rows):
    return [(f"d{i}", pd.Series(km), set(marked)) for i, (km, marked) in enumerate(rows)]


def test_one_mark_raises_the_belief_by_the_rule_of_script_61():
    catch, rate, km = 0.6, 2.0, 0.3
    q = 1 - np.exp(-rate * km)
    odds = C.MAP_PRIOR / (1 - C.MAP_PRIOR)
    got = P.belief(["a", "b", "c"], passes(({"a": km, "b": km}, ["a"])), catch, rate, True)
    up, down = odds * (1 - (1 - catch) * (1 - q)) / q, odds * (1 - catch)
    assert got == pytest.approx([up / (1 + up), down / (1 + down), C.MAP_PRIOR])


def test_the_old_formula_is_the_one_of_the_demo():
    catch, rate, km = 0.6, 2.0, 0.3
    q = 1 - np.exp(-rate * km)
    odds = C.MAP_PRIOR / (1 - C.MAP_PRIOR)
    got = P.belief(["a", "b"], passes(({"a": km, "b": km}, ["a"])), catch, rate, False)
    up, down = odds * catch / q, odds * (1 - catch) / (1 - q)
    assert got == pytest.approx([up / (1 + up), down / (1 + down)])


def test_belief_adds_up_over_drives_and_stops_at_the_limit():
    once, twice = (P.belief(["a"], passes(*[({"a": 0.05}, ["a"])] * n), 0.6, 1.0, True)[0] for n in (1, 2))
    many = P.belief(["a"], passes(*[({"a": 0.05}, ["a"])] * 50), 0.6, 1.0, True)[0]
    assert once < twice < 1 and many / (1 - many) == pytest.approx(C.MAP_ODDS_CLIP)


def test_drive_passes_keep_marks_and_length_with_their_own_drive():
    route = pd.DataFrame(dict(drive=[1, 1, 2, 2], lat=[10.0, 10.001, 11.0, 11.001], lon=[20.0] * 4))
    tracks = pd.DataFrame(dict(drive=[1, 2, 2], cell=["x", "y", None]))
    got = P.drive_passes(route, tracks)
    assert [p[0] for p in got] == ["d1", "d2"] and [p[2] for p in got] == [{"x"}, {"y"}]
    assert [p[1].sum() for p in got] == pytest.approx([0.1112, 0.1112], abs=0.0005)


def test_flagged_counts_by_hand():
    assert P.flagged_counts([0.9, 0.5, 0.49, 0.7, 0.1], [3, 0, 8, 1, 0]) == dict(flagged=3, marks_in_flagged=4, flagged_without_a_mark=1)


def test_already_done_joins_on_the_row_number():
    selected = pd.DataFrame(dict(fms_row=[4, 0, 2], ranked_list=[1, 0, 1], greedy_per_rupee=[0, 0, 0], OR_Tools_CP_SAT=[1, 1, 0]))
    got = P.already_done(selected, ["Work Done", "Rejected", "Open", "Closed", "Resolved"])
    assert (got["potholes"], got["done"]) == (3, 2)
    assert got["picked"] == {"ranked list": dict(repairs=2, done=1), "greedy per rupee": dict(repairs=0, done=0), "OR-Tools CP-SAT": dict(repairs=2, done=2)}


@pytest.mark.skipif(not SAVED.exists(), reason="run scripts/69_page_facts.py first")
def test_saved_numbers():
    s = json.loads(SAVED.read_text(encoding="utf-8"))
    rows = s["demo"]["settings"]
    assert s["problems"] == [] and [rows[k]["flagged"] for k in ("shown", "measured", "measured_old_formula")] == [14, 1, 9]
    assert rows["shown"]["false_per_km"] == C.SIM_FA_PER_KM and (rows["measured"]["catch"], rows["measured"]["false_per_km"]) == C.RATE_PAIRS["main"]
    assert s["repairs"]["picked"]["OR-Tools CP-SAT"] == dict(repairs=2000, done=671) and s["repairs"]["done"] == 2411

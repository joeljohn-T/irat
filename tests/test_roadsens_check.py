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

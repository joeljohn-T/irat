import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from irat import compare as V
from irat import config as C
from irat import dash as D
from irat import dashfig as F

HAVE = all(p.exists() for p in V.saved_files()) and not D.missing_files()
need_run = pytest.mark.skipif(not HAVE, reason="run scripts/46_dashboard_bundle.py and scripts/50_minor_vs_major.py first")


def toy():
    count = np.array([[1, 1, 1, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 0, 0, 0]])
    old = np.array([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], bool)
    new = np.array([[1, 1, 1, 1, 0], [0, 0, 1, 1, 0], [0, 0, 1, 0, 0], [0, 0, 1, 0, 0], [0, 0, 1, 0, 0]], bool)
    return old, new, count


def test_repair_events_by_hand():
    old, new, count = toy()
    e = V.repair_events(old, new, count).set_index("cell")
    assert e.index.tolist() == [0, 1, 2] and (e["day"] == 1).all()
    assert e["outcome"].tolist() == ["both", "new_only", "old_only"]
    assert e["old_days"].tolist() == [1, -1, 0] and e["new_days"].tolist() == [0, 0, -1]
    assert e["empty_until"].tolist() == [5, 3, 3] and e["empty_days"].tolist() == [4, 2, 2]


def test_a_flag_that_drops_only_when_the_next_pothole_is_there_does_not_count_as_cleared():
    count = np.array([[1], [0], [2], [2]])
    old = np.array([[1], [1], [0], [0]], bool)
    new = np.array([[1], [1], [1], [1]], bool)
    assert V.repair_events(old, new, count)["outcome"].tolist() == ["neither"]


def test_a_flag_still_up_at_the_end_of_the_year_is_never_cleared():
    count = np.array([[1], [0], [0]])
    up = np.ones((3, 1), bool)
    e = V.repair_events(up, up, count)
    assert e["outcome"].tolist() == ["neither"] and e["empty_until"].tolist() == [3]


def test_shares_and_no_division_by_zero():
    old, new, count = toy()
    s = V.shares(V.repair_events(old, new, count))
    assert s["repairs"] == 3 and s["old_cleared"] == 2 and s["new_cleared"] == 2 and s["counts"] == dict(new_only=1, both=1, old_only=1, neither=0)
    empty = V.shares(V.repair_events(old, new, np.zeros_like(count)))
    assert empty["repairs"] == 0 and np.isnan(empty["old_share"]) and np.isnan(empty["new_share"])
    assert np.isnan(V.missed_share(V.daily(old, new, np.zeros_like(count)), "old"))
    with pytest.raises(ValueError):
        V.repair_events(old[:2], new, count)


def test_flag_periods_go_out_and_back_unchanged():
    rng = np.random.default_rng(3)
    f = rng.random((40, 12)) > 0.5
    f[:, 0], f[:, 1] = False, True
    cells = [f"c{i}" for i in range(12)]
    runs = V.to_runs(f, cells)
    assert (runs["end"] > runs["start"]).all() and np.array_equal(V.from_runs(runs, cells, 40), f)
    with pytest.raises(ValueError):
        V.from_runs(runs, cells[:3], 40)


def test_daily_counts_and_day_state_by_hand():
    old, new, count = toy()
    d = V.daily(old, new, count).iloc[0]
    assert (d["with_pothole"], d["old_flagged"], d["old_false"], d["old_missed"], d["new_missed"]) == (4, 3, 0, 1, 0)
    n = D.day_counts(V.day_state(old, count, 1))
    assert n == dict(flagged=2, false_alarm=2, hit=0, missed=0, with_pothole=0)


def test_spans():
    assert V.spans([1, 1, 0, 1]) == [(0, 2), (3, 4)] and V.spans([0, 0]) == [] and V.spans([]) == []


def test_the_example_is_the_middle_of_its_group():
    e = pd.DataFrame(dict(day=[30, 40, 50, 5], cell=[0, 1, 2, 3], empty_days=[5, 20, 90, 20], outcome=["both"] * 4))
    assert V.typical(e, 365)["cell"].tolist() == [1] and V.typical(e.iloc[:0], 365).empty


def test_before_after_chart_draws_one_row_each_even_when_nothing_is_flagged():
    d = pd.DataFrame(dict(from_repair=[-1, 0, 1], potholes=[1, 0, 0], old_flag=[True, True, False], new_flag=[False] * 3))
    fig = F.before_after(d, [("potholes", "p", D.INK), ("old_flag", "o", D.AMBER), ("new_flag", "n", D.ACCENT)], V.spans)
    assert [list(t.x) for t in fig.data] == [[1], [2], [0]] and [list(t.base) for t in fig.data] == [[-1], [-1], [-1]]


@need_run
def test_saved_results_agree_with_each_other_and_with_the_bundle():
    s = D.read_json("summary_50.json", C.CMP_RESULTS)
    daily = pd.read_csv(C.CMP_RESULTS / "daily.csv")
    events = pd.read_csv(C.CMP_RESULTS / "repairs.csv")
    assert s["problems"] == [] and s["seed"] in C.SIM_SEEDS_TEST and s["seed"] not in C.SIM_SEEDS_TUNE
    again = V.shares(events)
    assert again["counts"] == s["counts"] and again["repairs"] == s["repairs"]
    cells = D.read_table("city/map_cells_101_P2.csv")
    old = V.from_runs(pd.read_csv(C.CMP_RESULTS / "old_flags.csv.gz"), cells["cell"].tolist(), C.SIM_DAYS)
    count = D.read_table("city/potholes_101_P2.csv.gz").iloc[:, 2:].to_numpy()
    assert int(old.sum()) == int(daily["old_flagged"].sum()) and int((old & (count == 0)).sum()) == s["old_false"] == int(daily["old_false"].sum())
    assert int(daily["new_flagged"].sum()) == int(cells["flagged_days"].sum()) and s["new_false"] == int(cells["false_alarm_days"].sum())


@need_run
def test_claims_on_the_page_hold_in_the_data():
    s = D.read_json("summary_50.json", C.CMP_RESULTS)
    assert s["new_share"] > s["old_share"] and s["new_false"] < s["old_false"] and s["new_missed_share"] > s["old_missed_share"]
    decide = D.read_table("tables/phase4_methods_22.csv")
    assert D.central_metric(decide, "map", "repair_never")["mean"] < D.central_metric(decide, "B1", "repair_never")["mean"]
    m = D.read_result("phase2_comparison/test_results.csv").set_index("model")["map50"]
    assert abs(m["yolo11s"] - m["yolov8s"]) < 0.5
    methods = D.read_table("tables/phase4_methods_22.csv")
    b1 = D.central_metric(methods, "B1", "fa_cell_days")["mean"]
    assert b1 > D.central_metric(methods, "map", "fa_cell_days")["mean"]


@need_run
def test_the_two_repair_shares_differ_only_because_of_which_spots_are_counted():
    post = D.read_table("city/posterior_101_P2.csv.gz").iloc[:, 2:].to_numpy()
    count = D.read_table("city/potholes_101_P2.csv.gz").iloc[:, 2:].to_numpy()
    cells = D.read_table("city/map_cells_101_P2.csv")["cell"].tolist()
    new = post >= C.MATCH_FA_THRESHOLD
    old = V.from_runs(D.read_result("old_flags.csv.gz", C.CMP_RESULTS), cells, C.SIM_DAYS)
    s = D.read_json("summary_50.json", C.CMP_RESULTS)
    year = D.read_table("city/seed101_metrics.csv").set_index("method").loc["map"]
    own = V.repair_events(new, new, count)
    assert len(own) == year["repair_n"] and 1 - own["new_clears"].mean() == pytest.approx(year["repair_never"])
    shared = own[old[own["day"] - 1, own["cell"]]]
    assert len(shared) == s["repairs"] and shared["new_clears"].mean() == pytest.approx(s["new_share"])


@need_run
def test_the_page_runs_with_every_choice():
    import re
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "views" / "compare.py"), default_timeout=90).run()
    assert not at.exception
    joined = " ".join(re.sub("<[^>]+>", " ", m.value) for m in at.markdown if "<style>" not in m.value)
    assert re.findall(r"\b(?:C0|F[0-4]|B[0-3]|P[12]|T[12]|CP-SAT|posterior|rho|nan)\b", joined) == [] and "main finding" not in joined.lower()
    for block in [m.value for m in at.markdown if 'class="stat"' in m.value]:
        assert all('class="chip chip-' in part for part in block.split('<div class="stat">')[1:])
    for day in (0, 364):
        at.slider(key="compare_day").set_value(day).run()
        assert not at.exception
    for k in V.OUTCOMES:
        if D.read_json("summary_50.json", C.CMP_RESULTS)["counts"][k]:
            at.radio(key="outcome").set_value(k).run()
            assert not at.exception


def test_the_page_says_what_to_run_when_the_results_are_missing(tmp_path, monkeypatch):
    if D.missing_files():
        pytest.skip("the dashboard bundle is not built")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(C, "CMP_RESULTS", tmp_path / "none")
    at = AppTest.from_file(str(ROOT / "app" / "views" / "compare.py"), default_timeout=90).run()
    assert not at.exception and any("50_minor_vs_major.py" in m.value for m in at.markdown)

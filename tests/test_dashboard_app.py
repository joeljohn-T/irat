import ast
import copy
import io
import json
import re
import shutil
import sys
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from irat import config as C
from irat import dash as D
from irat import dashfig as F
from irat import visual as V

VIEWS = ["overview", "demo", "city_map", "predict", "decide", "fairness", "evidence"]
ALL_VIEWS = VIEWS[:1] + ["compare", "potholes", "route"] + VIEWS[1:2] + ["replay"] + VIEWS[2:]
APP_FILES = [ROOT / "app" / "dashboard.py", ROOT / "app" / "common.py"] + [ROOT / "app" / "views" / f"{v}.py" for v in ALL_VIEWS]
CODE_FILES = APP_FILES + [ROOT / "irat" / "dash.py", ROOT / "irat" / "dashfig.py", ROOT / "irat" / "visual.py", ROOT / "irat" / "replay.py", ROOT / "irat" / "clips.py", ROOT / "irat" / "route.py", ROOT / "irat" / "compare.py", ROOT / "scripts" / "50_minor_vs_major.py", ROOT / "irat" / "checks.py", ROOT / "scripts" / "51_claim_checks.py", ROOT / "scripts" / "49_bangladesh_demo.py", ROOT / "scripts" / "48_pothole_clips.py", ROOT / "scripts" / "47a_visual_check.py", ROOT / "irat" / "page_facts.py", ROOT / "scripts" / "69_page_facts.py", ROOT / "tests" / "test_page_facts.py", ROOT / "scripts" / "70_bus_coverage.py", ROOT / "tests" / "test_bus_coverage.py", ROOT / "tests" / "test_fresh_copy.py", ROOT / "tests" / "test_readme_numbers.py", ROOT / "irat" / "checked_map.py", ROOT / "scripts" / "74_checked_map_year.py", ROOT / "tests" / "test_checked_map.py", Path(__file__)]
HAVE_BUNDLE = not D.missing_files() and (D.bundle_root() / "tables" / "phase7_tests_39.csv").exists()
HAVE_DEMO = HAVE_BUNDLE and (D.bundle_root() / "tables" / "demo_tracks_45.csv").exists()
need_bundle = pytest.mark.skipif(not HAVE_BUNDLE, reason="the dashboard bundle is not built; run scripts/46_dashboard_bundle.py")
need_demo = pytest.mark.skipif(not HAVE_DEMO, reason="the tables of the retired demo page are only in the full bundle; run scripts/46_dashboard_bundle.py")
RUN_VIEWS = [pytest.param(v, marks=need_demo) if v == "demo" else v for v in VIEWS]


def labels_frame():
    return pd.DataFrame([
        dict(file="a.csv", column="id", role="key", label="", note=""),
        dict(file="a.csv", column="x", role="metric", label="Measured", note="n"),
        dict(file="a.csv", column="y", role="metric", label="Assumed", note=""),
        dict(file="b.csv", column="id", role="key", label="", note=""),
        dict(file="b.csv", column="*", role="metric", label="Simulated", note=""),
    ])


def test_chip_for_every_label_and_refusal_of_others():
    for k in D.LABELS:
        h = D.chip_html(k)
        assert f"chip-{k.lower()}" in h and k in h
    with pytest.raises(ValueError):
        D.chip_html("Guess")


def test_stat_html_escapes_text_and_always_has_a_chip():
    h = D.stat_html("a <b>", "1 < 2", "Demo", "n & m")
    assert "<b>" not in h and "&lt;b&gt;" in h and "1 &lt; 2" in h and "n &amp; m" in h and "chip-demo" in h
    assert D.stat_row_html([("a", "1", "Measured"), ("b", "2", "Assumed", "x")]).count('class="chip ') == 2
    assert "chip-simulated" in D.verdict_html("v", "Simulated", "n")


def test_every_label_has_a_meaning_and_legend_shows_all():
    assert set(D.LABEL_MEANING) == set(D.LABELS) == set(D.LABEL_CLASS)
    legend = D.legend_html()
    assert all(k in legend for k in D.LABELS)


def test_fmt_kinds_and_missing_values():
    assert D.fmt(1234567.4, "int") == "1,234,567"
    assert D.fmt(0.1234, "pct") == "12.3%"
    assert D.fmt(1412, "rs") == "Rs 1,412"
    assert D.fmt(-0.16258, "dec2") == "-0.16"
    assert D.fmt(0.5, "signed2") == "+0.50"
    assert D.fmt(np.nan) == "-" and D.fmt(None) == "-" and D.fmt(pd.NA) == "-"
    assert D.fmt_interval(-0.1626, -0.2949, -0.0178) == "-0.16 (-0.29 to -0.02)"
    with pytest.raises(ValueError):
        D.fmt(1, "bogus")


def test_book_lookup_and_weakest_label():
    bk = D.Book(labels_frame())
    assert bk.label("a.csv", "x") == "Measured" and bk.role("a.csv", "id") == "key" and bk.note("a.csv", "x") == "n"
    assert bk.table_label("a.csv") == "Assumed"
    assert bk.table_label("a.csv", ["x"]) == "Measured"
    assert bk.table_label("a.csv", ["id"]) == ""
    assert bk.whole_file_label("b.csv") == "Simulated" and bk.whole_file_label("a.csv") == ""
    assert bk.has("a.csv") and not bk.has("z.csv")
    with pytest.raises(KeyError):
        bk.label("a.csv", "nope")
    assert D.label_counts(bk) == dict(Measured=1, Simulated=1, Assumed=1, Demo=0)


def test_book_lookup_keeps_the_first_row_when_a_column_is_listed_twice():
    twice = pd.concat([labels_frame(), pd.DataFrame([dict(file="a.csv", column="x", role="key", label="Demo", note="z")])], ignore_index=True)
    bk = D.Book(twice)
    assert (bk.label("a.csv", "x"), bk.role("a.csv", "x"), bk.note("a.csv", "x"), bk.note("a.csv", "nope")) == ("Measured", "metric", "n", "")


def test_shared_map_is_not_copied_and_draws_the_same_map(tmp_path):
    shape = dict(type="FeatureCollection", features=[dict(type="Feature", properties=dict(ward_no=1), geometry=dict(type="Polygon", coordinates=[[[0, 0], [1, 0], [1, 1], [0, 0]]]))])
    (tmp_path / "m.geojson").write_text(json.dumps(shape))
    shared = D.read_map("m.geojson", tmp_path)
    assert shared == shape and copy.deepcopy(shared) is shared
    view = dict(lon=0.5, lat=0.5, zoom=5)
    wards = pd.DataFrame(dict(ward_no=[1], v=[0.5]))
    assert F.ward_map(shared, wards, "v", view, "v").to_json() == F.ward_map(shape, wards, "v", view, "v").to_json()
    assert F.map_layout(go.Figure(), view, F.geojson_layers(shared)).to_json() == F.map_layout(go.Figure(), view, F.geojson_layers(shape)).to_json()


def test_frozen_arrays_cannot_be_changed():
    a = D.frozen(np.array([1, 2]))
    with pytest.raises(ValueError):
        a[0] = 5


def test_share_span_by_hand():
    t = pd.DataFrame(dict(mode=["a", "a", "b", "b"], v=[0.531, 0.59, 0.05, 0.048]))
    assert D.share_span(t, "a", "v") == "53 to 59%" and D.share_span(t, "b", "v") == "5%" and D.share_span(t, "a", "v", unit=" points") == "53 to 59 points"


def test_weakest_order():
    assert D.weakest(["Measured", "Simulated"]) == "Simulated"
    assert D.weakest(["Measured", "Demo", "Simulated"]) == "Demo"
    assert D.weakest(["Demo", "Assumed"]) == "Assumed"
    assert D.weakest(["", ""]) == ""


def test_labelled_frame_renames_only_metric_columns_and_missing_labels_are_found():
    bk = D.Book(labels_frame())
    df = pd.DataFrame(dict(id=[1], x=[2.0], y=[3.0], z=[4.0]))
    assert D.missing_labels(df, bk, "a.csv") == ["z"]
    out = D.labelled_frame(df[["id", "x", "y"]], bk, "a.csv")
    assert list(out.columns) == ["id", "x [Measured]", "y [Assumed]"]


def test_plain_names_and_renamed_values_leave_unknown_codes_alone():
    assert D.plain("C") == "Belief" and D.plain("something_new") == "something_new" and D.plain("F0", D.MODE_NAMES) == "Bus cameras"
    df = pd.DataFrame(dict(mode=["F0", "zz"], v=[1, 2]))
    out = D.rename_values(df, mode=D.MODE_NAMES)
    assert out["mode"].tolist() == ["Bus cameras", "zz"] and df["mode"].tolist() == ["F0", "zz"] and out["v"].tolist() == [1, 2]
    for names in (D.MODE_NAMES, D.MAP_NAMES, D.CHICAGO_MODEL_NAMES, D.WARD_MODEL_NAMES, D.SCORE_NAMES, D.SCHEDULER_NAMES, D.PLACEMENT_NAMES, D.GAP_TEST_NAMES, D.WARD_TYPE_NAMES, D.WARD_MEASURE_NAMES, D.ROAD_NAMES):
        assert len(set(names.values())) == len(names)
    assert set(D.MODE_NAMES) == set(C.FAIR_MODES)


def test_answer_box_needs_a_label_on_every_line_and_escapes_text():
    h = D.answer_html([("a <b>", "1 < 2", "Demo"), ("c", "d", "Measured")])
    assert h.count("<li>") == h.count('class="chip ') == 2 and "&lt;b&gt;" in h and "1 &lt; 2" in h
    with pytest.raises(ValueError):
        D.answer_html([("a", "b", "")])


def test_year_shares_by_hand_and_without_division_by_zero():
    post = np.array([[0.9, 0.9, 0.1, 0.1], [0.9, 0.1, 0.1, 0.1]])
    count = np.array([[1, 0, 2, 0], [1, 1, 0, 0]])
    assert D.year_shares(post, count) == dict(right=pytest.approx(2 / 3), missed=pytest.approx(0.5), with_pothole=pytest.approx(0.5))
    none = D.year_shares(np.zeros((1, 2)), np.zeros((1, 2)))
    assert np.isnan(none["right"]) and np.isnan(none["missed"]) and none["with_pothole"] == 0


def test_place_share_runs_from_zero_to_one_and_survives_one_ward():
    assert D.place_share([5, 1, 9]).tolist() == [0.5, 0.0, 1.0] and D.place_share([2, 2]).tolist() == [0.5, 0.5] and D.place_share([7]).tolist() == [0.0]


def test_long_chart_names_are_wrapped_not_changed():
    assert F.wrapped(["Buses + van sent by prediction", "map"]) == ["Buses + van sent<br>by prediction", "map"]


def test_read_result_returns_none_when_the_file_is_missing(tmp_path):
    pd.DataFrame(dict(a=[1])).to_csv(tmp_path / "x.csv", index=False)
    assert D.read_result("x.csv", tmp_path)["a"].tolist() == [1] and D.read_result("y.csv", tmp_path) is None


def test_ramps():
    assert D.ramp_is_monotone(D.SEQUENTIAL) and V.ramp_greyscale_ok()
    assert not D.ramp_is_monotone(D.DIVERGING)
    assert len(D.sequential_scale()) == len(D.SEQUENTIAL) and D.sequential_scale()[0][0] == 0 and D.sequential_scale()[-1][0] == 1
    assert D.diverging_scale()[1][1] == "#F5F5F4"


def test_map_view_centres_and_zooms_and_refuses_nothing():
    v = D.map_view([77.4, 77.8], [12.8, 13.2])
    assert v["lon"] == pytest.approx(77.6) and v["lat"] == pytest.approx(13.0) and 8 < v["zoom"] < 13
    tight = D.map_view([77.6, 77.601], [13.0, 13.001])
    assert tight["zoom"] > v["zoom"] and tight["zoom"] <= 18
    single = D.map_view([77.6], [13.0])
    assert np.isfinite(single["zoom"])
    with pytest.raises(ValueError):
        D.map_view([], [])


def test_cell_day_state_and_counts():
    post = np.array([[0.1, 0.6, 0.9, 0.2], [0.7, 0.6, 0.1, 0.2]])
    count = np.array([[0, 0, 1, 1], [1, 0, 0, 0]])
    s = D.cell_day_state(post, count, 0)
    assert s["flagged"].tolist() == [False, True, True, False]
    assert s["false_alarm"].tolist() == [False, True, False, False]
    assert s["hit"].tolist() == [False, False, True, False]
    assert s["missed"].tolist() == [False, False, False, True]
    assert D.day_counts(s) == dict(flagged=2, false_alarm=1, hit=1, missed=1, with_pothole=2)
    s1 = D.cell_day_state(post, count, 1, threshold=0.65)
    assert s1["flagged"].tolist() == [True, False, False, False]


def test_share_known_has_no_division_by_zero():
    out = D.share_known([1, 2, 0], [2, 0, 0])
    assert out[0] == 0.5 and np.isnan(out[1]) and np.isnan(out[2])


def test_dates():
    assert D.date_for_day(0) == C.SIM_START_DATE == "2027-04-01"
    assert D.date_for_day(364) == "2028-03-30"


def test_central_metric_and_scheduler_pick():
    methods = pd.DataFrame(dict(method=["map", "map"], metric=["a", "a"], variant=["central", "res8"], mean=[1.0, 2.0]))
    assert D.central_metric(methods, "map", "a")["mean"] == 1.0
    with pytest.raises(KeyError):
        D.central_metric(methods, "map", "b")
    grid = pd.DataFrame(dict(budget_share=[0.1, 0.25], crew=[1000, 2000], scheduler=["x", "x"], repaired=[5, 6]))
    assert D.pick_scheduler_row(grid, 0.25, 2000, "x")["repaired"] == 6
    assert D.grid_options(grid) == ([0.1, 0.25], [1000, 2000])
    with pytest.raises(KeyError):
        D.pick_scheduler_row(grid, 0.5, 2000, "x")


def fair_rows():
    keys = ("fa_cell_days", "detect_route_never", "repair_never", "unflagged_share", "changes_per_cell_year")
    return pd.DataFrame([dict(method=m, metric=k, case=c, mean=10 * i + j + (0 if c == "central_P2" else 500)) for i, m in enumerate(D.FAIR_NAMES) for j, k in enumerate(keys) for c in ("central_P2", "hidden")])


def test_fair_metric_and_table_by_hand():
    t = fair_rows()
    assert D.fair_metric(t, "B1", "repair_never") == 12.0 and D.fair_metric(t, "B1", "repair_never", "hidden") == 512.0
    with pytest.raises(KeyError):
        D.fair_metric(t, "B1", "speed")
    with pytest.raises(KeyError):
        D.fair_metric(pd.concat([t, t]), "B1", "repair_never")
    f = D.fair_frame(t)
    assert f["Method"].tolist() == list(D.FAIR_NAMES.values()) and f.iloc[1, 1:].tolist() == [10.0, 1100.0, 1200.0, 1300.0, 14.0]


def test_words_about_the_fair_test_hold_in_its_saved_results():
    t = D.read_result(f"{C.FAIR_RESULTS.name}/methods_60.csv")
    c = D.read_result(f"{C.FAIR_RESULTS.name}/compare_60.csv")
    m = lambda method, metric: D.fair_metric(t, method, metric)
    params = t[t["case"] == "central_P2"].groupby("method")["param"].first()
    assert params["share"] == "(14, 0.3, 2)" and params["share_fine"] == "(3, 0.25, 2)"
    assert all(abs(m(x, "fa_cell_days") / m("map", "fa_cell_days") - 1) < 0.1 for x in D.FAIR_NAMES)
    assert m("map", "detect_route_never") < 0.2 * m("B1", "detect_route_never")
    assert abs(m("share_fine", "detect_route_never") - m("map", "detect_route_never")) < 0.01
    assert m("share_fine", "repair_never") < m("map", "repair_never") and m("share_fine", "unflagged_share") > m("map", "unflagged_share")
    assert 1.9 < m("share_fine", "changes_per_cell_year") / m("map", "changes_per_cell_year") < 2.5
    v = c.groupby(["case", "baseline"])["verdict"].first()
    assert v[("central_P2", "B1")] == "WIN" and v[("central_P2", "share_fine")] == "MIXED" and v[("rough_20", "B1")] == "MIXED"
    assert not c["may_claim_share"].any()


def test_ward_repair_counts():
    sel = pd.DataFrame(dict(ward_no=[1, 1, 2], a=[1, 1, 0]))
    assert D.ward_repair_counts(sel, "a").to_dict() == {1: 2, 2: 0}
    with pytest.raises(KeyError):
        D.ward_repair_counts(sel, "b")


def test_sc_st_ward_table_merges_names_and_picks_the_mode():
    w35 = pd.DataFrame(dict(ward_no=[1, 2], ward_name=["A", "B"]))
    w39 = pd.DataFrame(dict(ward_no=[1, 2, 1], placement=["P2", "P2", "P1"], trait=[0.1, 0.2, 0.1], in_bottom_fifth=[False, True, False], potholes=[10.0, 20.0, 1.0],
                            known_F0=[5.0, 6.0, 1.0], share_F0=[0.5, 0.3, 1.0]))
    out = D.sc_st_ward_table(w35, w39, "P2", "F0")
    assert out["ward_name"].tolist() == ["A", "B"] and out["known_share"].tolist() == [0.5, 0.3]


def rerun_rows():
    head = [dict(placement=p, share=x, method=m, mode=k) for p in ("P1", "P2") for x in (0.0, 0.5) for m, k in (("none", "C0"), ("M3", "F0"), ("S2", "F0"))]
    return pd.DataFrame(head)


def test_rerun_helpers_by_hand():
    keep = D.rerun_main(rerun_rows())
    assert len(keep) == 4 and set(keep["method"]) == {"none", "M3"} and set(keep["share"]) == {0.5}
    city = rerun_rows().assign(known=0.6, known_strict=0.2, known_spot=0.1, fa_cell_days=1.0, checks_done=2.0)
    wards = pd.concat([rerun_rows().assign(ward_no=n, potholes=pot, known=kn) for n, pot, kn in ((1, 10, 5), (2, 30, 3), (3, 0, 0))], ignore_index=True)
    out = D.rerun_modes(city, wards, [1, 2])
    assert len(out) == 4 and np.allclose(out["group_known"], 8 / 40) and set(out["city_seen"]) == {0.2} and set(out["city_spot"]) == {0.1}
    assert D.rerun_modes(city, wards, [3])["group_known"].isna().all()
    names = pd.DataFrame(dict(ward_no=[1, 2, 3], ward_name=["a", "b", "c"], sc_st_share=[0.1, 0.2, 0.3]))
    w = D.rerun_ward_table(names, wards, "P1", "F0")
    assert w["known_share"].tolist()[:2] == [0.5, 0.1] and np.isnan(w["known_share"].iloc[2]) and w["ward_name"].tolist() == ["a", "b", "c"]


def test_rerun_settings_equal_the_lock_of_script_64():
    lock = D.read_json("phase7_64_rerun/lock_64.json", C.RESULTS)
    assert (lock["main_share"], lock["main_method"], lock["main_count"]) == (D.RERUN_SHARE, D.RERUN_METHOD, D.RERUN_COUNT)
    assert (lock["checks"], lock["error"], lock["late_days"]) == (D.RERUN_CHECKS, D.RERUN_WRONG, D.RERUN_LATE_DAYS)
    assert set(lock["modes"]) == set(D.RERUN_NAMES) and set(lock["methods"]) == set(D.RERUN_METHODS) and lock["rate_pair"] == list(C.RATE_PAIRS["main"])


@need_bundle
def test_fairness_page_words_hold_in_script_64():
    tests, city, wards = (D.read_result(D.RERUN_FILES[k]) for k in ("tests", "city", "wards"))
    old = D.read_table("tables/phase7_wards_39.csv")
    low = old.loc[old["in_bottom_fifth"], "ward_no"].unique()
    assert sorted(low.tolist()) == D.read_json("phase7_64_rerun/lock_64.json", C.RESULTS)["bottom_fifth_wards"]
    now, added = D.rerun_modes(city, wards, low), D.rerun_additions(tests)
    assert len(now) == 8 and len(added) == 4
    main = D.rerun_main(wards).groupby(["placement", "mode"])[["potholes", "known"]].sum()
    assert np.allclose(now.set_index(["placement", "mode"])["city_known"], main["known"] / main["potholes"])
    group = now.set_index(["placement", "mode"])["group_known"]
    for r in added.itertuples():
        assert group[(r.placement, r.mode)] - group[(r.placement, "F0")] == pytest.approx(r.group_diff)
    assert D.share_span(now, "C0", "city_known") == "5%" and D.share_span(now, "F0", "city_seen") == "21 to 23%" and D.share_span(now, "F0", "city_known") == "50 to 56%"
    on_time, late = (added[added["mode"] == k] for k in ("F3", "F3_late"))
    assert (on_time["verdict"] == "HELPS").all() and (on_time["fa_change"] == 0).all() and (on_time["group_diff"] > 0).all()
    assert (late["verdict"] == "HARMS").all() and (late["fa_change"] > C.FAIR_FIX_FA_GUARD).all() and set(late["why"]) == {"false alarm cell-days"}
    results = {}
    for pl in ("P1", "P2"):
        rows = D.rerun_gap_rows(tests, pl).set_index("test")["verdict"]
        assert len(rows) == 4 and rows["T1 rho C0"] == "GAP" and rows["T1 rho F0"] == "NO GAP FOUND" and rows["T1 F0 minus C0"] in D.VERDICT_NAMES
        steady = D.rerun_steady(tests, pl)
        assert steady.shape == (6, 8) and steady["Result"].nunique() == 1 and set(steady["Its result"]) == {"Gap closed"}
        results[pl] = steady["Result"].iloc[0]
    assert results == dict(P1="Gap closed", P2="Not clear")
    assert set(tests["verdict"]) - {"REVERSE"} <= set(D.VERDICT_NAMES)
    main_key = f"{D.RERUN_SHARE:g}|{D.RERUN_METHOD}|{D.RERUN_COUNT}"
    top = D.read_json(D.RERUN_FILES["summary"], C.RESULTS)["verdicts"][main_key]
    assert (top["T1"], top["T2"], top["F3"]) == ("PLACEMENT-DEPENDENT", "PLACEMENT-DEPENDENT", "FIRM HARMS")
    strict = tests[(tests["method"] == "M3") & (tests["fixed_share"] == 0.5) & (tests["count"] == "known_strict") & (tests["placement"] == "P1") & (tests["test"] == "T2 rho C0 vs F0")]
    assert strict["verdict"].tolist() == ["UNRELATED"]


def test_words_about_ordinary_roads_hold_in_the_saved_results():
    rates = {(r["setting"], r["rate"]): r["value"] for r in D.read_json("phase8_59_ordinary_roads/summary_59.json", C.RESULTS)["rates"] if r["table"] == "windows"}
    assert C.RATE_PAIRS["main"] == pytest.approx((rates[("setting 1", "hit rate, sure")], rates[("setting 1", "false alarms per km")]))
    assert round(C.RATE_PAIRS["main"][1] / C.SIM_FA_PER_KM) == 13 and C.SIM_REPEAT_FA_SHARE == 0
    old = D.read_json("phase9_61_real_rates/summary_61.json", C.RESULTS)["settings"]
    budget = f"{C.RATE_BUDGET_MAIN:g}"
    assert old["main_fixed50"][budget]["map_now"]["status"] != "within budget" and old["main_fixed0"][budget]["map_now"]["found_share"] < 0.1
    results = D.read_result(D.MIXED_FILE)
    r, fooled = D.mixed_road_map(results), D.mixed_road_map(results, "repeat")
    assert bool(r["useful"]) and not bool(fooled["useful"]) and fooled["fails"] == "false alarms" and r["seeds"] == fooled["seeds"] == 20
    assert (r["worn"], r["fixed_share"], D.MIXED_WRONG) == (0.5, D.RERUN_SHARE, D.RERUN_WRONG)
    assert [D.fmt(r[k], "pct0") for k in ("found_share", "false_share", "rule_found", "spot_right")] == ["70%", "7%", "41%", "83%"] and D.fmt(fooled["false_share"], "pct0") == "15%"
    with pytest.raises(KeyError):
        D.mixed_road_map(results[results["setting"] != D.MIXED_SETTING])


def test_one_row_refuses_none_and_two():
    t = pd.DataFrame(dict(a=["x", "x", "y"], b=[0.1, 0.2, 0.1], v=[1, 2, 3]))
    assert D.one_row(t, a="x", b=0.2)["v"] == 2 and D.one_row(t, a="y")["v"] == 3
    for values in (dict(a="x"), dict(a="z")):
        with pytest.raises(KeyError):
            D.one_row(t, **values)


def test_words_from_the_audit_hold_in_the_saved_results():
    chance = D.read_result("phase9_65_claim_limits/detect_chance_65.csv").set_index("test")
    assert (round(100 * chance.loc["script 59, setting 1", "chance_rate"]), round(chance.loc["script 06, X clips", "chance_mean"])) == (32, 11)
    kinds = D.read_result("phase9_65_claim_limits/detect_road_kind_65.csv")
    assert [round(x, 1) for x in D.road_kind_rates(kinds)] == [0.7, 12.1]
    rule = D.read_result("phase9_65_claim_limits/decide_simple_rule_65.csv")
    assert 0 <= rule["short_of_cpsat"].min() and rule["short_of_cpsat"].max() < 0.0003 and rule["inside_limits"].all()
    blocks = D.read_result("phase9_65_claim_limits/fairness_blocks_65.csv")
    b = blocks[(blocks["placement"] == "P1") & (blocks["count"] == D.RERUN_COUNT) & (blocks["resampled"] != "single wards")]
    assert (int((b["low"] <= 0).sum()), len(b)) == (17, 48)
    history = D.read_result("phase9_65_claim_limits/transfer_differences_65.csv").set_index(["model", "versus", "metric"])
    assert history.loc[("Chicago", "ward average, 6-month half-life", "spearman"), "high"] < 0
    season = D.read_result("phase9_65_claim_limits/predict_scores_65.csv").set_index("model")["ap"]
    assert abs(season["B3"] - season["seasonal rule, 18 months"]) < 0.002
    last = D.read_result("phase9_66_clean_test/scores_66.csv").set_index("method")["ap_inside_month"]
    assert last["old"] < last["R"] < last["M"] < last["R"] + 0.005
    city = D.rerun_main(D.read_result(D.RERUN_FILES["city"]))
    assert D.share_span(city, "F0", "known_spot") == "15 to 16%" and D.share_span(city, "C0", "known_spot") == "5%"
    posthoc = D.read_result("phase9_68_severity_fusion/results_68.csv")
    gap = D.one_row(posthoc, part="Fusion, all sessions, sessions resampled", what="camera minus everything")
    assert gap["low"] < 0 < gap["high"]


OLD_WORDS = ("can really see", "works in Bengaluru", "almost nothing about depth", "does not tell depth", "The solver gets more", "every file the dashboard was built from")


@pytest.mark.parametrize("view", [v for v in ALL_VIEWS if v not in V.RETIRED_PAGES])
def test_words_the_audit_dropped_are_gone(view):
    text = (ROOT / "app" / "views" / f"{view}.py").read_text(encoding="utf-8")
    assert not [w for w in OLD_WORDS if w in text]


@need_bundle
@pytest.mark.parametrize("view,words", [
    ("overview", ("would match 32%", "0.7 false alarms per km on good roads and 12.1 on worn ones", "finds 41%", "becomes 15%", "within 0.03%", "34% of the picked", "15 to 16% at their own spot")),
    ("city_map", ("from only 2 alarms", "finds 41%", "83% hold a pothole", "rise to 15%")),
    ("compare", ("no link was found, but 27%", "scores 0.323", "-0.07 to +0.14")),
    ("route", ("assumes 0.5 false alarms per km", "camera raised 6.7", "only 1 of the 75 cells")),
    ("predict", ("not simple history", "scores 0.60", "0.507", "0.510", "0.512")),
    ("decide", ("the solver repairs 2,000 potholes. Going down a ranked list repairs 1,536", "0.03% below", "671 of the 2,000", "34%")),
    ("fairness", ("15 to 16% at their own spot", "17 of 48 groupings", "0.7 on good ones, 12.1 on worn ones")),
    ("evidence", ("data bundle only",)),
])
def test_pages_say_what_the_audit_asked_for(view, words):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "views" / f"{view}.py"), default_timeout=90).run()
    assert not at.exception
    joined = " ".join(re.sub("<[^>]+>", " ", m.value) for m in at.markdown)
    assert [w for w in words if w not in joined] == []


@need_bundle
@pytest.mark.parametrize("view", [v for v in ALL_VIEWS if v not in ("compare", "replay", "potholes")])
def test_pages_no_longer_show_the_second_city(view):
    from streamlit.testing.v1 import AppTest
    assert "chennai" not in (ROOT / "app" / "views" / f"{view}.py").read_text(encoding="utf-8").lower()
    if view == "fairness":
        at = AppTest.from_file(str(ROOT / "app" / "views" / "fairness.py"), default_timeout=90).run()
        assert not at.exception and any("Small roads are the blind spot" in m.value for m in at.markdown)


def test_the_clip_page_gives_the_chance_level_and_the_range_of_its_own_test():
    from irat import clips
    text = (ROOT / "app" / "views" / "potholes.py").read_text(encoding="utf-8")
    assert 'K.chance("script 06, X clips")' in text and "detect_clip_interval_65.csv" in text
    likely = D.read_result("phase9_65_claim_limits/detect_clip_interval_65.csv").iloc[0]
    assert (likely["top"], likely["bottom"], D.fmt(likely["low"], "pct0"), D.fmt(likely["high"], "pct0")) == (33, 68, "31%", "67%")
    if clips.missing_inputs():
        pytest.skip("the video clips are not on this computer")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "views" / "potholes.py"), default_timeout=90).run()
    joined = " ".join(m.value for m in at.markdown)
    assert not at.exception and "would match about 11" in joined and "31% to 67%" in joined


@need_bundle
def test_a_missing_result_gives_a_message_and_not_an_error(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    for name in (D.RERUN_FILES["city"], f"{C.FAIR_RESULTS.name}/methods_60.csv"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(C.RESULTS) / name, tmp_path / name)
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    at = AppTest.from_file(str(ROOT / "app" / "views" / "overview.py"), default_timeout=90).run()
    assert not at.exception and "not on this computer" in " ".join(m.value for m in at.markdown)


@need_bundle
@pytest.mark.parametrize("view,words", [("overview", "On good roads"), ("city_map", "good roads only"), ("compare", "good roads only")])
def test_pages_with_the_old_map_say_that_it_holds_for_good_roads(view, words):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "views" / f"{view}.py"), default_timeout=90).run()
    assert not at.exception and words in " ".join(m.value for m in at.markdown)


def test_font_faces_cover_every_file_and_the_files_exist():
    css = D.font_face_css()
    for f in D.font_files():
        assert f in css and (ROOT / "app" / "static" / f).exists()
        assert (ROOT / "app" / "static" / f).stat().st_size > 5000
    for name in ("space-grotesk", "ibm-plex-sans", "ibm-plex-mono"):
        assert "SIL Open Font License" in (ROOT / "app" / "static" / f"OFL-{name}.txt").read_text()
    assert {D.FONT_DISPLAY, D.FONT_BODY, D.FONT_MONO} == {"Space Grotesk", "IBM Plex Sans", "IBM Plex Mono"}


def test_streamlit_config_is_offline_and_uses_the_palette():
    text = (ROOT / ".streamlit" / "config.toml").read_text()
    assert "enableStaticServing = true" in text and "gatherUsageStats = false" in text
    assert D.ACCENT in text and D.BG in text and D.INK in text
    css = (ROOT / "app" / "style.css").read_text()
    assert "http" not in css and "@import" not in css
    for colour in (D.BG, D.INK, D.GREY, D.ACCENT):
        assert colour.lower() in css.lower()


def test_palette_has_at_most_three_hues():
    ok, hues = V.hue_check([V.parse_rgb(f"rgb({int(h[1:3], 16)}, {int(h[3:5], 16)}, {int(h[5:7], 16)})") for h in (D.ACCENT, D.AMBER, D.INK, D.GREY, D.BG, D.PANEL, D.LINE)])
    assert ok and len(hues) == 2


def test_visual_helpers():
    assert V.parse_rgb("rgb(15, 118, 110)") == (15, 118, 110)
    assert V.parse_rgb("rgba(0, 0, 0, 0)") is None
    assert V.parse_rgb("rgba(1, 2, 3, 0.5)") == (1, 2, 3)
    assert V.parse_rgb("not a colour") is None
    assert V.is_default_colour((255, 75, 75)) == ["streamlit red"] and V.is_default_colour((13, 110, 253)) == ["bootstrap blue"]
    assert V.is_default_colour((15, 118, 110)) == []
    assert V.is_pure_black_on_white((0, 0, 0), (255, 255, 255)) and not V.is_pure_black_on_white((26, 26, 26), (255, 255, 255))
    assert V.hue_of((26, 26, 26)) is None and V.hue_of((15, 118, 110)) == pytest.approx(175, abs=3)
    many = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    ok, found = V.hue_check(many)
    assert not ok and len(found) == 4
    wrap = V.hue_buckets([(255, 0, 10), (255, 10, 0)])
    assert len(wrap) == 1
    assert V.result_row("p", 1440, "c", None, "d")["result"] == "N/A" and V.result_row("p", 1440, "c", True, "d")["result"] == "PASS" and V.result_row("p", 1, "c", False, "d")["result"] == "FAIL"


def toy_cells():
    return pd.DataFrame(dict(cell=["a", "b", "c"], lon=[77.5, 77.6, 77.7], lat=[12.9, 13.0, 13.1]))


def test_cell_map_has_one_trace_with_all_points_and_the_ramp_limits():
    cells = toy_cells()
    fig = F.cell_map(cells, [0.1, 0.5, 0.9], D.map_view(cells["lon"], cells["lat"]), "Posterior")
    assert len(fig.data) == 1 and len(fig.data[0].lon) == 3
    assert fig.data[0].marker.cmin == 0 and fig.data[0].marker.cmax == 1
    assert fig.layout.map.style == "white-bg"


def test_flag_map_splits_cells_into_four_groups_without_overlap():
    cells = toy_cells()
    state = dict(hit=np.array([True, False, False]), false_alarm=np.array([False, True, False]), missed=np.array([False, False, False]))
    fig = F.flag_map(cells, state, D.map_view(cells["lon"], cells["lat"]))
    assert [len(t.lon) for t in fig.data] == [1, 1, 1, 0]
    names = [t.name for t in fig.data]
    assert "False alarm" in names and len(set(names)) == 4


def test_demo_map_adds_rings_and_tracks_only_when_present():
    cells = toy_cells()
    view = D.map_view(cells["lon"], cells["lat"])
    none = F.demo_map(cells, [0.1, 0.2, 0.3], [False, False, False], pd.DataFrame(columns=["lon", "lat", "drive", "track", "surface"]), view)
    assert len(none.data) == 1
    tr = pd.DataFrame(dict(lon=[77.5], lat=[12.9], drive=[3], track=[1], surface=["dirt"]))
    some = F.demo_map(cells, [0.9, 0.2, 0.3], [True, False, False], tr, view)
    assert [t.name for t in some.data][1:] == ["Flagged cell", "Marked"]


def test_ward_map_uses_ward_numbers_as_ids_and_keeps_nan():
    gj = dict(type="FeatureCollection", features=[dict(type="Feature", properties=dict(ward_no=1), geometry=dict(type="Polygon", coordinates=[[[0, 0], [1, 0], [1, 1], [0, 0]]]))])
    wards = pd.DataFrame(dict(ward_no=[1, 2], v=[0.5, np.nan]))
    fig = F.ward_map(gj, wards, "v", dict(lon=0.5, lat=0.5, zoom=5), "v", vmin=0, vmax=1)
    assert fig.data[0].featureidkey == "properties.ward_no" and list(fig.data[0].locations) == [1, 2] and np.isnan(fig.data[0].z[1])


def test_forest_draws_one_row_per_test_with_the_interval():
    rows = pd.DataFrame(dict(t=["a", "b"], est=[-0.1, 0.2], lo=[-0.3, 0.0], hi=[0.1, 0.4]))
    fig = F.forest(rows, "t", "est", "lo", "hi")
    assert len(fig.data) == 2
    assert fig.data[0].error_x.array[0] == pytest.approx(0.2) and fig.data[0].error_x.arrayminus[0] == pytest.approx(0.2)
    assert fig.layout.yaxis.autorange == "reversed"


def test_bars_with_intervals_and_grouped_stacked_lines():
    fr = pd.DataFrame(dict(m=["a", "b"], v=[1.0, 2.0], lo=[0.5, 1.5], hi=[1.5, 2.5], w=[3.0, 4.0]))
    b = F.bars(fr, "m", "v", error_lo="lo", error_hi="hi")
    assert b.data[0].error_y.array.tolist() == [0.5, 0.5] and b.data[0].error_y.arrayminus.tolist() == [0.5, 0.5]
    assert len(F.grouped_bars(fr, "m", ["v", "w"], ["v", "w"], ["#000000", "#111111"]).data) == 2
    assert F.stacked_bars(fr, "m", ["v", "w"], ["v", "w"], ["#000000", "#111111"]).layout.barmode == "stack"
    assert len(F.lines(fr, "m", ["v"], ["v"], ["#000000"]).data) == 1
    for fig in (b,):
        assert fig.layout.font.family == D.FONT_BODY


def test_geojson_points():
    fc = dict(features=[dict(geometry=dict(coordinates=[[[1, 2], [3, 4]], [[5, 6]]]))])
    assert F.geojson_points(fc).tolist() == [[1, 2], [3, 4], [5, 6]]
    assert len(F.geojson_layers(fc, fc)) == 2 and F.geojson_layers() == []


@need_bundle
def test_bundle_labels_cover_every_column_of_every_table_the_pages_show():
    bk = D.Book.load()
    for f in (D.bundle_root() / "tables").glob("*.csv*"):
        df = pd.read_csv(f, nrows=3)
        assert D.missing_labels(df, bk, f.name) == [], f.name
    for f in ("map_cells_101_P2.csv", "seed101_metrics.csv"):
        assert D.missing_labels(pd.read_csv(D.bundle_root() / "city" / f, nrows=3), bk, f) == []


@need_demo
def test_demo_summary_labels_cover_what_the_demo_page_uses():
    labels = D.read_json("tables/demo_summary_45.json")["labels"]
    for k in ("tracks", "km_per_cell", "flagged", "repair_list", "posterior", "video_time"):
        assert labels[k] in D.LABELS


@need_bundle
def test_daily_flags_from_saved_posterior_stay_close_to_the_exact_total():
    p = D.read_table("city/posterior_101_P2.csv.gz")
    post = p.iloc[:, 2:].to_numpy()
    cells = D.read_table("city/map_cells_101_P2.csv")
    assert list(p.columns[2:]) == cells["cell"].tolist()
    assert abs(int((post >= 0.5).sum()) - int(cells["flagged_days"].sum())) <= 50
    cnt = D.read_table("city/potholes_101_P2.csv.gz").iloc[:, 2:].to_numpy()
    assert int(((post >= 0.5) & (cnt == 0)).sum()) == int(cells["false_alarm_days"].sum())


@need_bundle
def test_claims_written_on_the_pages_hold_in_the_data():
    d30 = D.read_table("tables/phase5_differences_30.csv")
    mean12 = d30[(d30["model"] == "Chicago") & (d30["versus"] == "B1_mean12")].set_index("metric")
    assert mean12.loc["spearman", "low"] < 0 < mean12.loc["spearman", "high"]
    assert mean12.loc["top_share", "low"] < 0 < mean12.loc["top_share", "high"]
    assert mean12.loc["ap", "high"] < 0
    last = d30[(d30["model"] == "Chicago") & (d30["versus"] == "B1_same_month")]
    assert (last["low"] > 0).all()
    fixes = D.read_table("tables/phase7_fixes_39.csv")
    vans = fixes[fixes["mode"].isin(["F1", "F2", "F4"])]
    assert (vans["fa_change"] > 1.0).all() and (vans["verdict"] == "HARMS").all()
    f3 = fixes[fixes["mode"] == "F3"]
    assert (f3["fa_change"].between(0.0, 0.1)).all() and (f3["verdict"] == "HELPS").all()
    sens = D.read_table("tables/phase7_sensitivity_40.csv")
    for col in ("F1_verdict", "F2_verdict", "F3_verdict", "F4_verdict"):
        for pl, g in sens.groupby("placement"):
            assert g[col].nunique() == 1
        assert set(sens[sens[col].isna()]["variant"]) == {"partial_density", "weighted_population"}
    assert D.read_json("tables/phase7_summary_39.json")["overall"]["F3 against F0"] == "FIRM HELPS"
    bands = D.read_table("tables/phase6_bands_32.csv")
    assert (bands[["high", "medium", "low"]].sum(axis=1) == 8422).all()
    grid = D.read_table("tables/phase6_grid_33.csv")
    assert D.grid_options(grid) == ([0.1, 0.25, 0.5], [1000, 2000, 4000]) and int(grid["central"].sum()) == 3


@need_bundle
def test_plain_answers_on_the_pages_hold_in_the_data():
    methods = D.read_table("tables/phase4_methods_22.csv")
    for metric in ("fa_cell_days", "detect_route_never", "repair_never"):
        assert D.central_metric(methods, "map", metric)["mean"] < D.central_metric(methods, "B1", metric)["mean"]
    m30 = D.read_table("tables/phase5_metrics_30.csv").set_index("model")["spearman"]
    assert m30["B0"] < m30["Chicago"] and abs(m30["Chicago"] - m30["B1_mean12"]) < 0.01
    d30 = D.read_table("tables/phase5_differences_30.csv")
    row = d30[(d30["model"] == "Chicago") & (d30["versus"] == "B0") & (d30["metric"] == "spearman")].iloc[0]
    assert row["low"] > 0
    pred = D.read_table("tables/phase5_transfer_predictions_30.csv.gz")
    assert pred["Chicago_count"].sum() > 5 * pred["y_count"].sum()
    m29 = D.read_table("tables/phase5_metrics_29.csv").set_index("model")["ap"]
    assert m29[["B2", "B3", "MLP", "G"]].min() > m29[["B0", "B1_same_month", "B1_mean12"]].max() and m29[["B2", "B3", "MLP", "G"]].max() - m29[["B2", "B3", "MLP", "G"]].min() < 0.01
    tests = D.read_table("tables/phase7_tests_39.csv").set_index(["placement", "test"])["verdict"]
    for pl in ("P1", "P2"):
        assert tests[(pl, "T1 rho C0")] == "GAP" and tests[(pl, "T1 rho F0")] == "NO GAP FOUND"
    assert {tests[("P1", "T1 F0 minus C0")], tests[("P2", "T1 F0 minus C0")]} == {"FIXES", "INCONCLUSIVE"}
    fixes = D.read_table("tables/phase7_fixes_39.csv")
    assert set(fixes.loc[fixes["verdict"] == "HARMS", "why"]) == {"false alarm cell-days"} and (fixes["group_diff"] > 0).all()
    grid = D.read_table("tables/phase6_grid_33.csv")
    wide = grid.pivot_table(index=["budget_share", "crew"], columns="scheduler", values="total_score")
    tied = wide[wide["OR-Tools CP-SAT"] / wide["ranked list"] - 1 < 0.005]
    ranked = grid[grid["scheduler"] == "ranked list"].set_index(["budget_share", "crew"])["binding"]
    assert len(tied) and (ranked.loc[tied.index] == "crew").all()
    sens = D.read_table("tables/phase6_schedule_summary_34.csv")
    assert (sens["gain_over_ranked"] > 0).all()


@need_demo
def test_most_marks_on_the_brazil_drives_are_on_dirt_road_as_the_page_says():
    marks = D.paved_marks(D.read_table("tables/demo_tracks_45.csv"))
    assert marks == dict(all=88, asphalt=6, dirt=73)
    first = D.read_table("tables/demo_tracks_45.csv").query("drive == 3")
    assert D.paved_marks(first) == dict(all=43, asphalt=3, dirt=35)
    assert D.paved_marks(first.iloc[:0]) == dict(all=0, asphalt=0, dirt=0)


def test_ward_gap_words_by_hand():
    assert D.ward_gap_word(-0.3, -0.1) == "Less" and D.ward_gap_word(0.1, 0.3) == "More" and D.ward_gap_word(-0.1, 0.1) == "No clear link"
    assert D.ward_gap_word(-0.3, -0.1, 0.06) == "Less, not certain" and D.ward_gap_word(-0.3, -0.1, 0.05) == "Less" and D.ward_gap_word(-0.1, 0.1, 0.9) == "No clear link"
    assert D.ward_gap_word(float("nan"), 0.1) == "Not known"


@need_bundle
def test_ward_gap_table_matches_the_saved_results_and_the_page_text():
    gaps = D.read_table("tables/phase7_gaps_36.csv")
    assert set(D.WARD_TYPE_NAMES) == set(C.FAIR_TRAITS) and set(D.WARD_MEASURE_NAMES) == set(C.FAIR_MEASURES_MAIN)
    t = D.ward_gap_table(gaps).set_index("What was measured")
    assert t["More SC/ST residents"].tolist() == ["Less, not certain (-0.17)", "Less (-0.32)", "No clear link (+0.10)", "More, not certain (+0.17)"]
    bus = t.loc["Share of roads a bus passes"]
    assert bus["Lower literacy"] == "Less (-0.34)" and bus["More crowded"] == "Less (-0.36)" and t.shape == (4, 4)
    main = gaps[gaps["measure"].isin(C.FAIR_MEASURES_MAIN)]
    assert (main["holm_p"].notna() == (main["trait"] == C.FAIR_PRIMARY_TRAIT)).all()
    low = main[main["trait"] == "literate_share"]
    assert np.allclose(low["rho"], -low["raw_rho"])
    survey = main[(main["trait"] == "sc_st_share") & (main["measure"] == "underreport_ratio")].iloc[0]
    assert survey["n_wards"] == 188


@need_bundle
def test_every_code_shown_in_a_table_has_a_plain_name():
    t = D.read_table
    checks = [("tables/phase7_modes_39.csv", "mode", D.MODE_NAMES), ("tables/phase7_tests_39.csv", "test", D.GAP_TEST_NAMES), ("tables/phase7_tests_39.csv", "verdict", D.VERDICT_NAMES),
              ("tables/phase7_modes_39.csv", "rho_label", D.VERDICT_NAMES), ("tables/phase7_fixes_39.csv", "verdict", D.VERDICT_NAMES), ("tables/phase7_sensitivity_40.csv", "T1", D.VERDICT_NAMES),
              ("tables/phase7_sensitivity_40.csv", "T2", D.VERDICT_NAMES), ("tables/phase6_comparison_32.csv", "verdict", D.VERDICT_NAMES), ("tables/phase6_grid_33.csv", "scheduler", D.SCHEDULER_NAMES),
              ("tables/phase5_metrics_29.csv", "model", D.CHICAGO_MODEL_NAMES), ("tables/phase5_metrics_30.csv", "model", D.WARD_MODEL_NAMES),
              ("tables/phase4_methods_22.csv", "method", D.MAP_NAMES), ("tables/phase7_moran_36.csv", "variable", D.NEIGHBOUR_NAMES), ("tables/phase7_moran_36.csv", "kind", D.NEIGHBOUR_KINDS)]
    for name, column, names in checks:
        assert set(t(name)[column].dropna()) <= set(names), (name, column)


def test_minor_and_major_numbers_come_from_the_saved_results():
    base = D.read_result("phase2_baseline/baseline_results.csv")
    detect = D.read_result("phase2_comparison/test_results.csv").set_index("model")["map50"]
    test = base[base["split"] == "test"].set_index("scoring")["map50"]
    assert test["standard"] == detect["yolov8s"] == 45.57 and test["cut_030"] == 51.22 and detect["yolo11s"] == 45.76
    f1 = D.read_result("phase3_13_fusion/scores_13.csv")
    f1 = f1[f1["scope"] == "all sessions"].set_index("arm")["f1"]
    assert f1["weighted"] <= f1["camera"]


@need_bundle
@pytest.mark.parametrize("view", [v for v in RUN_VIEWS if v != "evidence"])
def test_pages_open_with_a_plain_answer_and_show_no_codes(view):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "views" / f"{view}.py"), default_timeout=90).run()
    assert not at.exception
    text = [re.sub("<[^>]+>", " ", m.value) for m in at.markdown if "<style>" not in m.value]
    joined = " ".join(text)
    assert any('class="answer"' in m.value for m in at.markdown)
    assert re.findall(r"\b(?:C0|F[0-4]|B[0-3]|P[12]|T[12]|CP-SAT|posterior|rho|nan)\b", joined) == []
    assert "main finding" not in joined.lower() and "fleet of" not in joined.lower()
    frames = [str(c) for d in at.dataframe for c in d.value.columns] + [str(x) for d in at.dataframe for c in d.value.select_dtypes(["object", "string"]) for x in d.value[c].dropna()]
    assert [x for x in frames if re.search(r"^(?:C0|F[0-4]|B[0-3]|P[12]|T[12])\b|_", x) and "[" in x] == []
    assert [x for x in frames if x != "TOPSIS" and re.fullmatch(r"C0|F[0-4]|B[0-3].*|P[12]|[A-Z][A-Z -]{5,}", x)] == []


@need_bundle
@pytest.mark.parametrize("view", RUN_VIEWS)
def test_every_page_runs_and_every_stat_has_a_chip(view):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "views" / f"{view}.py"), default_timeout=90).run()
    assert not at.exception, [e.value for e in at.exception]
    blocks = [m.value for m in at.markdown if 'class="stat"' in m.value]
    for block in blocks:
        parts = block.split('<div class="stat">')[1:]
        assert parts and all('class="chip chip-' in part for part in parts)
    assert "chip chip-" in " ".join(m.value for m in at.markdown)


@need_bundle
def test_controls_work_on_every_page_that_has_them():
    from streamlit.testing.v1 import AppTest
    if HAVE_DEMO:
        at = AppTest.from_file(str(ROOT / "app" / "views" / "demo.py"), default_timeout=90).run()
        for n in (1, 2, 3):
            at.select_slider[0].set_value(n).run()
            assert not at.exception
    at = AppTest.from_file(str(ROOT / "app" / "views" / "city_map.py"), default_timeout=90).run()
    for day in (0, 364):
        at.slider[0].set_value(day).run()
        assert not at.exception
    at.checkbox[1].check().run()
    assert not at.exception
    at.radio(key="which_map").set_value("First map, good roads").run()
    assert not at.exception
    at.radio(key="cell_colour").set_value("Belief").run()
    assert not at.exception
    at = AppTest.from_file(str(ROOT / "app" / "views" / "predict.py"), default_timeout=90).run()
    for r in at.radio:
        r.set_value(r.options[-1]).run()
        assert not at.exception
    at.selectbox[0].set_value("Bengaluru").run()
    assert not at.exception
    at = AppTest.from_file(str(ROOT / "app" / "views" / "decide.py"), default_timeout=90).run()
    at.select_slider[0].set_value(0.1).run()
    at.select_slider[1].set_value(4000).run()
    assert not at.exception
    for opt in at.radio[0].options:
        at.radio[0].set_value(opt).run()
        assert not at.exception
    at = AppTest.from_file(str(ROOT / "app" / "views" / "fairness.py"), default_timeout=90).run()
    for pl in ("P1", "P2"):
        at.radio[0].set_value(pl).run()
        assert not at.exception
        for mode in at.selectbox[1].options:
            at.selectbox[1].set_value(mode).run()
            assert not at.exception
    for trait in C.FAIR_TRAITS:
        at.selectbox(key="ward_type").set_value(trait).run()
        assert not at.exception
    assert len(at.selectbox) == 2
    at = AppTest.from_file(str(ROOT / "app" / "views" / "evidence.py"), default_timeout=90).run()
    for f in at.selectbox[0].options[:5]:
        at.selectbox[0].set_value(f).run()
        assert not at.exception


def test_pages_show_tables_and_numbers_only_through_the_labelled_helpers():
    banned = {"metric", "table", "write", "json", "data_editor", "dataframe", "caption", "plotly_chart", "pyplot", "line_chart", "bar_chart", "area_chart", "map", "scatter_chart"}
    for v in ALL_VIEWS + ["dashboard"]:
        path = ROOT / "app" / ("views" if v != "dashboard" else "") / f"{v}.py"
        tree = ast.parse(path.read_text())
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st" and n.attr in banned:
                raise AssertionError(f"{path.name} calls st.{n.attr} directly")
    common = ast.parse((ROOT / "app" / "common.py").read_text())
    used = {n.attr for n in ast.walk(common) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st"}
    assert {"dataframe", "plotly_chart"} <= used


def test_every_page_starts_with_a_header_and_the_style():
    for v in ALL_VIEWS:
        text = (ROOT / "app" / "views" / f"{v}.py").read_text()
        assert "K.style()" in text and "K.header(" in text, v


def test_chicago_notice_is_shown_where_the_chicago_data_is_used():
    assert D.CHICAGO_NOTICE.startswith("This site provides applications using data that has been modified") and D.CHICAGO_NOTICE.endswith("own risk.")
    for v in ("evidence", "predict"):
        assert "K.note(D.CHICAGO_NOTICE)" in (ROOT / "app" / "views" / f"{v}.py").read_text()


def test_roadsens_authors_are_credited_where_their_videos_are_used():
    assert "Khandakar" in D.ROADSENS_CREDIT and "10.6084/m9.figshare.30341143" in D.ROADSENS_CREDIT and "added for this project" in D.ROADSENS_CREDIT
    for v in ("potholes", "route", "evidence"):
        assert "K.note(D.ROADSENS_CREDIT)" in (ROOT / "app" / "views" / f"{v}.py").read_text()


def test_navigation_lists_every_page_file():
    text = (ROOT / "app" / "dashboard.py").read_text()
    for v in ALL_VIEWS:
        assert (f"views/{v}.py" in text) == (v not in V.RETIRED_PAGES), v
    assert not (ROOT / "app" / "pages").exists()


def test_app_does_not_read_forbidden_files_or_raw_data():
    for p in APP_FILES + [ROOT / "irat" / "dash.py"]:
        text = p.read_text().lower()
        for bad in (".kml", "grievance", "work_orders", "ward 24", "fix_my_street", "data/raw", "pvs_osm", "video_environment", "http://", "https://"):
            assert bad not in text, (p.name, bad)


def test_code_files_have_no_comments_or_docstrings():
    for p in CODE_FILES:
        text = p.read_text()
        assert tokenize.COMMENT not in [t.type for t in tokenize.generate_tokens(io.StringIO(text).readline)], p.name
        assert not [n for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(n)], p.name
    assert "/*" not in (ROOT / "app" / "style.css").read_text()


def test_new_files_do_not_name_the_assistant_or_its_maker():
    words = ("cla" + "ude", "anthro" + "pic")
    for p in CODE_FILES + [ROOT / "app" / "style.css", ROOT / ".streamlit" / "config.toml"]:
        low = p.read_text().lower()
        assert not [w for w in words if w in low], p.name


def test_new_config_lines_have_no_comments():
    lines = (ROOT / "irat" / "config.py").read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("DASH_APP_PORT"))
    assert len(lines[start:]) == 9 and all("#" not in l for l in lines[start:])
    assert C.DASH_APP_PORT == 8599 and C.DASH_VISUAL_WIDTHS == (1440, 1920) and C.DASH_MAX_HUES == 3 and C.DASH_VISUAL_DIR.name == "phase8_47_visual"


def test_requirements_name_the_dashboard_packages():
    text = (ROOT / "requirements.txt").read_text()
    assert "streamlit" in text and "plotly" in text


def test_visual_check_script_loads_and_covers_every_page_and_width():
    import importlib.util
    spec = importlib.util.spec_from_file_location("check47a", ROOT / "scripts" / "47a_visual_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(mod.main) and callable(mod.check_page) and "stDataFrame" in mod.JS
    names = [f.stem for f in (ROOT / "app" / "views").glob("*.py")]
    assert sorted(n.replace("_", "-") for n in names) == sorted(V.PAGES + V.RETIRED_PAGES)

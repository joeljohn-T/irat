import ast
import importlib.util
import io
import json
import math
import tokenize

import numpy as np
import pandas as pd
import pytest

from irat import config as C
from irat import fair_baselines as F
from irat import hard_misses as H
from irat import sim_eval as E
from irat import sim_map as M
from irat import sim_run as R
from test_repeated_misses import SmallCity

HAVE_DATA = all(p.exists() for p in H.input_files())
SETTINGS = {"map": dict(param="0.5", status="reference"), "B1": dict(param="8.0", status="matched"), "B2": dict(param="(4.0, 2)", status="matched"),
            "share": dict(param="(7, 0.3, 2)", status="matched"), "share_fine": dict(param="(7, 0.3, 2)", status="matched"), "share_alt": dict(param="(14, 0.2, 1)", status="matched")}
CASE = {c["name"]: c for c in F.cases()}


def case_rows(*args):
    return F.score_case(*args)[0]


def column(values):
    return np.array(values, np.int32)[:, None]


def rule(n_pass, n_seen, days, share, least):
    return F.share_flags(column(n_pass), column(n_seen), days, share, least, np.array([True]))[:, 0].astype(int).tolist()


def slow_rule(n_pass, n_seen, days, share_tenths, least, route):
    out = np.zeros(n_pass.shape, bool)
    for t in range(n_pass.shape[0]):
        for c in range(n_pass.shape[1]):
            passes = sum(int(n_pass[u, c]) for u in range(t - days + 1, t + 1) if u >= 0)
            seen = sum(int(n_seen[u, c]) for u in range(t - days + 1, t + 1) if u >= 0)
            out[t, c] = route[c] and passes > 0 and seen >= least and 20 * seen >= share_tenths * passes
    return out


def test_window_sums_by_hand():
    x = column([1, 2, 3, 4])
    assert F.window_sums(x, 1)[:, 0].tolist() == [1, 2, 3, 4]
    assert F.window_sums(x, 3)[:, 0].tolist() == [1, 3, 6, 9]
    assert F.window_sums(x, 30)[:, 0].tolist() == [1, 3, 6, 10]
    with pytest.raises(ValueError):
        F.window_sums(x, 0)


def test_a_report_counts_for_exactly_the_days_of_the_window():
    assert rule([1, 1, 1, 1, 1, 1], [0, 1, 0, 0, 0, 0], 3, 0.05, 1) == [0, 1, 1, 1, 0, 0]


def test_the_start_of_the_year_uses_only_the_days_that_exist():
    assert rule([2, 2, 2], [1, 0, 0], 30, 0.5, 1) == [1, 0, 0]


def test_no_passes_is_never_flagged():
    assert rule([0, 0, 0], [0, 0, 0], 3, 0.05, 1) == [0, 0, 0]
    with np.errstate(all="raise"):
        assert rule([0, 4, 0, 0], [0, 4, 0, 0], 2, 0.9, 1) == [0, 1, 1, 0]


@pytest.mark.parametrize("share", C.FAIR_FINE_SHARES)
def test_exact_ties_are_flagged_and_one_report_less_is_not(share):
    for passes in range(20, 2001, 20):
        seen = round(share * 100) * passes // 100
        assert rule([passes], [seen], 7, share, 1) == [1] and rule([passes], [seen - 1], 7, share, 1) == [0]


def test_three_of_ten_at_thirty_percent():
    assert rule([10], [3], 3, 0.3, 2) == [1] and rule([11], [3], 3, 0.3, 2) == [0]


def test_the_least_number_of_reports():
    assert rule([1, 1, 1], [1, 1, 1], 3, 0.3, 2) == [0, 1, 1] and rule([1, 1, 1], [1, 1, 1], 3, 0.3, 3) == [0, 0, 1]


def test_cells_off_the_routes_are_never_flagged():
    x = np.full((3, 2), 5, np.int32)
    assert F.share_flags(x, x, 3, 0.3, 2, np.array([True, False])).tolist() == [[True, False]] * 3


def test_impossible_rules_are_refused():
    x = column([1])
    for share, least in ((0.0, 1), (1.1, 1), (0.3, 0)):
        with pytest.raises(ValueError):
            F.share_rule(x, x, share, least, np.array([True]))


def test_share_rule_equals_a_slow_version():
    rng = np.random.default_rng(1)
    n_pass = rng.poisson(1.2, (45, 12)).astype(np.int32)
    n_seen = rng.binomial(n_pass, 0.3).astype(np.int32)
    route = rng.random(12) < 0.8
    for days, share, least in F.fine_grid()[::3] + F.share_grid():
        assert np.array_equal(F.share_flags(n_pass, n_seen, days, share, least, route), slow_rule(n_pass, n_seen, days, round(share * 20), least, route))


def test_extra_scores_by_hand():
    flags = np.array([[1, 0, 1], [0, 0, 1], [1, 1, 1]], bool)
    seeable = np.array([[1, 1, 1], [1, 0, 1], [0, 2, 1]])
    r = F.extra_scores(flags, seeable, np.array([True, True, False]))
    assert r["unflagged_share"] == pytest.approx(2 / 4) and r["strict_fa_cell_days"] == 1 and r["changes_per_cell_year"] == pytest.approx(3 / 2)


def test_extra_scores_without_anything_to_divide_by():
    r = F.extra_scores(np.ones((3, 2), bool), np.zeros((3, 2), int), np.array([True, True]))
    assert math.isnan(r["unflagged_share"]) and r["strict_fa_cell_days"] == 6 and r["changes_per_cell_year"] == 0
    r = F.extra_scores(np.ones((3, 2), bool), np.ones((3, 2), int), np.zeros(2, bool))
    assert math.isnan(r["unflagged_share"]) and math.isnan(r["changes_per_cell_year"]) and r["strict_fa_cell_days"] == 0


def test_strict_false_alarms_include_the_cells_with_only_potholes_no_bus_can_see():
    year = F.Year(1, R.default_cfg(), SmallCity())
    year.count_cov = np.zeros_like(year.count)
    row = year.row("map", 0.5)
    assert row["strict_fa_cell_days"] == row["flagged_cell_days"] > row["fa_cell_days"] and math.isnan(row["unflagged_share"])


@pytest.mark.parametrize("cfg", [{}, dict(map_d=0.25, map_fa=0.26)])
@pytest.mark.parametrize("options", [None, H.HiddenPotholes(C.FAIR_HIDDEN), H.RoughRoads(0.4, "stays_rough")])
def test_map_and_old_baselines_equal_the_earlier_code(cfg, options):
    city, cfg = SmallCity(), R.default_cfg(**cfg)
    old = R.run_seed(2, cfg, city, dict(map=[0.5], b1=[4.0], b2=[(4.0, 2)]), pass_options=options)
    year = F.Year(2, cfg, city, options)
    new = [year.row(m, p) for m, p in (("map", 0.5), ("B1", 4.0), ("B2", (4.0, 2)))]
    pd.testing.assert_frame_equal(pd.DataFrame(old), pd.DataFrame(new)[list(old[0])])


def test_a_shared_cache_changes_nothing():
    city, cache = SmallCity(), {}
    year = F.Year(3, R.default_cfg(), city)
    for m, p in F.tuning_parts()["clusters4"]:
        assert year.row(m, p, cache) == pytest.approx(year.row(m, p), nan_ok=True)


def test_unknown_method_is_refused():
    with pytest.raises(ValueError):
        F.Year(1, R.default_cfg(), SmallCity()).flags("share_alt", (3, 0.1, 1))


def test_grids_are_the_agreed_ones():
    g = F.tuning_grid()
    assert [len(g[m]) for m in ("map", "B1", "B2", "share")] == [10, 11, 55, 686] and len(F.share_grid()) == 192
    assert C.FAIR_THRESHOLDS == (0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512) and C.FAIR_CLEAR == (1, 2, 5, 10, 20)
    assert C.FAIR_DAYS == (3, 7, 14, 30) and C.FAIR_SHARES == (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9) and C.FAIR_LEAST == (1, 2, 3, 4, 6, 8)
    assert C.FAIR_FINE_DAYS == (3, 5, 7, 10, 14, 21, 30) and C.FAIR_FINE_SHARES == (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9) and C.FAIR_FINE_LEAST == (1, 2, 3, 4, 5, 6, 8)
    assert [p for p in F.fine_grid() if p in set(F.share_grid())] == F.share_grid()
    assert [p for m, p in F.tuning_parts()["map_share"] if m == "share"] == F.share_grid() and not {p for _, p in F.tuning_parts()["share_fine"]} & set(F.share_grid())
    listed = [x for part in F.tuning_parts().values() for x in part]
    assert len(listed) == len(set(listed)) == 762 and set(listed) == {(m, p) for m, ps in g.items() for p in ps}
    assert all(F.parse(str(p)) == p for ps in g.values() for p in ps)


def test_a_finer_grid_without_the_approved_one_is_refused(monkeypatch):
    monkeypatch.setattr(C, "FAIR_FINE_DAYS", (3, 5, 7, 10, 21, 30))
    with pytest.raises(ValueError):
        F.fine_grid()


def curve(method, rows):
    cols = ["fa_cell_days", "repair_median_cens", "appear_median_cens", "detect_route_never", "unflagged_share"]
    return pd.DataFrame([dict(zip(cols, r), method=method, param=f"p{i}", grid_order=i) for i, r in enumerate(rows)])


def test_two_sided_band_and_its_edges():
    assert F.in_band([89.9, 90, 100, 110, 110.1], 100).tolist() == [False, True, True, True, False]


def test_pick_takes_the_fastest_clearing_setting_inside_the_band():
    t = curve("B1", [(50, 0, 0, 0.1, 0), (95, 3, 1, 0.1, 0), (105, 2, 9, 0.5, 0), (111, 0, 0, 0.1, 0)])
    assert F.pick(t, "B1", 100) == dict(param="p2", status="matched")


def test_pick_tie_breaks_in_order():
    assert F.pick(curve("B1", [(100, 2, 5, 0.1, 0), (100, 2, 4, 0.9, 0)]), "B1", 100)["param"] == "p1"
    assert F.pick(curve("B1", [(100, 2, 4, 0.3, 0), (91, 2, 4, 0.2, 0)]), "B1", 100)["param"] == "p1"
    assert F.pick(curve("B1", [(100, 2, 4, 0.3, 0), (91, 2, 4, 0.3, 0)])[::-1], "B1", 100)["param"] == "p0"
    assert F.pick(curve("B1", [(100, math.nan, 4, 0.3, 0), (91, 99, 4, 0.3, 0)]), "B1", 100)["param"] == "p1"


def test_pick_from_below_when_the_grid_skips_the_band():
    t = curve("B2", [(200, 0, 0, 0.1, 0), (80, 5, 1, 0.2, 0), (60, 4, 1, 0.3, 0)])
    assert F.pick(t, "B2", 100) == dict(param="p2", status="matched from below")


def test_pick_not_matched():
    missing = curve("B2", [(300, 0, 0, 0.1, 0), (200, 9, 9, 0.9, 0), (100, 0, 0, 0.91, 0), (10, 0, 0, 0.99, 0)])
    assert F.pick(missing, "B2", 100) == dict(param="p1", status="not matched")
    assert F.pick(missing.iloc[:2], "B2", 100) == dict(param="p1", status="not matched")
    assert F.pick(curve("B2", [(300, 0, 0, 0.1, 0), (100, 0, 0, 0.9, 0)]), "B2", 100)["status"] == "matched"
    with pytest.raises(ValueError):
        F.pick(missing.iloc[2:], "B2", 100)
    with pytest.raises(ValueError):
        F.pick(missing, "B1", 100)


def test_second_share_pick():
    t = curve("share", [(100, 0, 0, 0.3, 0.1), (95, 5, 5, 0.1, 0.4), (105, 6, 6, 0.1, 0.3), (105, 6, 6, 0.1, 0.3), (150, 9, 9, 0.0, 0.0)])
    assert F.pick(t, "share", 100)["param"] == "p0" and F.pick_alt(t, 100) == dict(param="p2", status="matched")
    assert F.pick_alt(t.iloc[:1], 100)["param"] == "p0"
    assert F.pick_alt(curve("share", [(80, 1, 1, 0.3, 0.1), (200, 0, 0, 0.1, 0.1)]), 100) == dict(param="p0", status="matched from below")


def raw_table(seeds=(1, 2)):
    rows = []
    for s in seeds:
        for m, ps in F.tuning_grid().items():
            for i, p in enumerate(ps):
                fa = 100.0 if (m, p) == ("map", 0.5) else 60.0 + 5 * i
                rows.append(dict(seed=s, method=m, param=str(p), fa_cell_days=fa + (1 if s == 1 else -1), detect_route_never=0.2 + i / 1000, repair_never=0.1, unflagged_share=0.3, repair_median_cens=float(i % 7), appear_median_cens=2.0,
                                 changes_per_cell_year=1.0, detect_route_median=math.nan if s == 1 else 4.0))
    return pd.DataFrame(rows)


def small_curves(rows):
    cols = ["method", "param", "fa_cell_days", "repair_median_cens", "appear_median_cens", "detect_route_never", "unflagged_share"]
    approved = {str(p) for p in F.share_grid()}
    t = pd.DataFrame([dict(zip(cols, r)) for r in rows])
    return t.assign(grid_order=range(len(t)), grid=[F.APPROVED if m != "share" or p in approved else F.FINE_ONLY for m, p in zip(t["method"], t["param"])])


def test_each_share_pick_uses_its_own_grid():
    fixed = [("map", "0.5", 100, 0, 0, 0.1, 0.1), ("B1", "8.0", 100, 0, 0, 0.1, 0.1), ("B2", "(8.0, 2)", 100, 0, 0, 0.1, 0.1)]
    t = small_curves(fixed + [("share", "(5, 0.3, 2)", 100, 1, 1, 0.3, 0.1), ("share", "(7, 0.3, 2)", 100, 3, 1, 0.2, 0.1), ("share", "(7, 0.35, 2)", 95, 9, 9, 0.1, 0.1), ("share", "(7, 0.4, 2)", 100, 4, 1, 0.1, 0.2)])
    got, target = F.pick_all(t, 0.5)
    assert target == 100 and {n: got[n]["param"] for n in F.SHARE_PICKS} == dict(share="(7, 0.3, 2)", share_fine="(5, 0.3, 2)", share_alt="(7, 0.35, 2)") and F.same_picks(got) == []
    got = F.pick_all(small_curves(fixed + [("share", "(7, 0.3, 2)", 80, 3, 1, 0.2, 0.1), ("share", "(7, 0.35, 2)", 95, 9, 9, 0.1, 0.1)]), 0.5)[0]
    assert got["share"] == dict(param="(7, 0.3, 2)", status="matched from below") and got["share_fine"] == got["share_alt"] == dict(param="(7, 0.35, 2)", status="matched")
    assert F.same_picks(got) == [["share_fine", "share_alt"]]


def test_claim_needs_a_win_against_all_three_share_picks():
    win = dict(B1="LOSE", B2="LOSE", share="WIN", share_fine="WIN", share_alt="WIN")
    assert F.may_claim(win) and not any(F.may_claim(dict(win, **{n: v})) for n in F.SHARE_PICKS for v in ("TIE", "MIXED", "LOSE", "UNDECIDED"))
    t = scored(850, 1000)
    assert F.compare_case(t, SETTINGS)["may_claim_share"].all()
    t.loc[t["method"] == "share_alt", "fa_cell_days"] -= 150
    got = F.compare_case(t, SETTINGS)
    assert not got["may_claim_share"].any() and set(got[got["baseline"] == "share"]["verdict"]) == {"WIN"} and set(got[got["main"]]["baseline"]) == {"B1", "B2", "share"}


def test_equal_picks_are_scored_once(monkeypatch):
    calls, real = [], F.Year.row
    monkeypatch.setattr(F.Year, "row", lambda self, m, p, cache=None, outcomes=None: calls.append((m, p)) or real(self, m, p, cache, outcomes))
    t = case_rows(1, CASE["central_P2"], SETTINGS, SmallCity(), "trial").set_index("method")
    assert calls == [("map", 0.5), ("B1", 8.0), ("B2", (4.0, 2)), ("share", (7, 0.3, 2)), ("share", (14, 0.2, 1))]
    assert t.loc["share"].equals(t.loc["share_fine"]) and not t.loc["share"].equals(t.loc["share_alt"])


def test_curves_are_means_over_the_seeds_in_grid_order():
    raw = raw_table()
    assert F.target_of(raw, 0.5) == 100
    c = F.curve_table(raw.sample(frac=1, random_state=1), 100.0)
    assert len(c) == 762 and c["param"].tolist() == [str(p) for ps in F.tuning_grid().values() for p in ps] and (c["seeds"] == 2).all()
    b1 = c[c["method"] == "B1"]
    assert b1["fa_cell_days"].tolist() == [60.0 + 5 * i for i in range(11)] and b1["in_band"].tolist() == [False] * 6 + [True] * 5
    settings, target = F.pick_all(c, 0.5)
    assert target == 100 and set(settings) == set(F.METHODS) and settings["map"]["param"] == "0.5" and settings["B1"]["param"] == "64.0"
    band = F.band_table(c, settings)
    assert (c["grid"] == F.APPROVED).sum() == 268 and set(c[c["grid"] == F.FINE_ONLY]["method"]) == {"share"}
    assert " ".join(band["picked_as"]).split() and set(" ".join(band["picked_as"]).split()) <= set(F.SHARE_PICKS) and len(band) == c[c["method"] == "share"]["in_band"].sum()
    assert (band["param"] == [str((d, s, m)) for d, s, m in zip(band["window_days"], band["share"], band["least"])]).all()
    with pytest.raises(ValueError):
        F.target_of(raw[raw["method"] == "B1"], 0.5)


@pytest.mark.parametrize("values,want,strict", [((-0.10, -0.12, -0.08), "BETTER", "BETTER"), ((-0.06, -0.10, -0.02), "BETTER", "LEVEL"), ((-0.06, -0.13, 0.01), "LEVEL", "LEVEL"), ((-0.04, -0.045, -0.035), "LEVEL", "LEVEL"),
                                                ((-0.05, -0.06, -0.04), "LEVEL", "LEVEL"), ((-0.06, -0.12, 0.0), "LEVEL", "LEVEL"), ((-0.07, -0.09, -0.05), "BETTER", "LEVEL"), ((0.05, 0.04, 0.06), "LEVEL", "LEVEL"),
                                                ((0.06, 0.01, 0.11), "WORSE", "LEVEL"), ((0.06, 0.0, 0.12), "LEVEL", "LEVEL"), ((0.10, 0.08, 0.12), "WORSE", "WORSE"), ((0.0, -0.01, 0.01), "LEVEL", "LEVEL"),
                                                ((-0.1, math.nan, math.nan), "UNDECIDED", "UNDECIDED"), ((math.nan,) * 3, "UNDECIDED", "UNDECIDED")])
def test_one_score_against_its_margin(values, want, strict):
    assert F.call(*values, 0.05) == want and F.call_strict(*values, 0.05) == strict


def test_verdict_of_several_scores():
    assert F.verdict(["BETTER", "LEVEL"]) == "WIN" and F.verdict(["WORSE", "LEVEL"]) == "LOSE" and F.verdict(["BETTER", "WORSE"]) == "MIXED" and F.verdict(["LEVEL"] * 4) == "TIE"
    assert F.verdict(["BETTER", "UNDECIDED"]) == "UNDECIDED" and F.verdict([]) == "UNDECIDED"


def test_the_false_alarm_margin_is_a_share_of_the_baseline():
    assert F.margin_of("fa_cell_days", 2000.0) == pytest.approx(200) and F.margin_of("fa_cell_days", 0.0) == 0
    assert all(F.margin_of(m, 2000.0) == 0.05 for m in F.SCORES[1:])
    assert F.fa_matched(100, 110) and F.fa_matched(100, 90) and not F.fa_matched(100, 110.1) and not F.fa_matched(100, 89) and not F.fa_matched(0, 1) and F.fa_matched(0, 0)


def scored(map_fa, base_fa, never=(0.1, 0.1)):
    rows = []
    for s in (1, 2, 3):
        for m in F.METHODS:
            mine = m == "map"
            rows.append(dict(seed=s, method=m, fa_cell_days=(map_fa if mine else base_fa) + s, detect_route_never=never[0 if mine else 1], repair_never=0.2, unflagged_share=0.3, repair_all_n=50, repair_uncleared_all=0.02 * s if mine else 0.05, repair_both_n=math.nan if mine else 10, repair_both_map=math.nan if mine else 0.1 * s,
                             repair_both_own=math.nan if mine else 0.4, **{k: 1.0 for k in F.BESIDE}))
    return pd.DataFrame(rows)


def test_comparison_by_hand():
    t = F.compare_case(scored(850, 1000), SETTINGS)
    assert len(t) == 20 and (t["verdict"] == "WIN").all() and not t["fa_within_tol"].any() and (t["pairs"] == 3).all()
    fa = t[(t["baseline"] == "B1") & (t["metric"] == "fa_cell_days")].iloc[0]
    assert (fa["map_mean"], fa["baseline_mean"], fa["diff"], fa["margin"], fa["call"]) == (852, 1002, -150, pytest.approx(100.2), "BETTER") and fa["param"] == "8.0"
    t = F.compare_case(scored(950, 1000), SETTINGS)
    assert (t["verdict"] == "TIE").all() and t["fa_within_tol"].all()
    t = F.compare_case(scored(850, 1000, (0.2, 0.1)), SETTINGS)
    assert (t["verdict"] == "MIXED").all()
    t = F.compare_case(scored(1000, 1000, (0.2, 0.1)), SETTINGS)
    assert (t["verdict"] == "LOSE").all() and (t["verdict_strict"] == "LOSE").all()
    t = F.compare_case(scored(850, 1000).query("seed == 1"), SETTINGS)
    assert (t["verdict"] == "UNDECIDED").all()


def test_comparison_is_paired_by_seed_whatever_the_row_order():
    t = scored(900, 1000)
    a, b = F.compare_case(t, SETTINGS), F.compare_case(t.sample(frac=1, random_state=3), SETTINGS)
    pd.testing.assert_frame_equal(a, b)
    broken = t[~((t["method"] == "B1") & (t["seed"] == 2))]
    with pytest.raises(ValueError):
        F.compare_case(broken, SETTINGS)
    t.loc[(t["method"] == "B1") & (t["seed"] == 2), "repair_never"] = math.nan
    got = F.compare_case(t, SETTINGS)
    assert got[(got["baseline"] == "B1") & (got["metric"] == "repair_never")]["pairs"].tolist() == [2]


def test_method_table_has_every_score():
    t = F.method_case(scored(850, 1000), SETTINGS)
    assert len(t) == len(F.METHODS) * (len(F.SCORES) + len(F.BESIDE) + len(F.REPAIR_BESIDE)) and t["in_verdict"].sum() == 4 * len(F.METHODS)
    assert t[(t["method"] == "map") & (t["metric"] == "fa_cell_days")]["mean"].iloc[0] == 852


def test_cases_and_constants():
    assert list(CASE) == ["central_P2", "central_P1", "hidden", "rough_20", "rough_40", "rough_60", "rough_80", "belief_x0.5", "belief_x2"]
    assert CASE["hidden"]["params"] == [13 / 68] and H.visible_chance(C.SIM_DETECT_PER_PASS, C.FAIR_HIDDEN) == pytest.approx(33 / 55)
    assert [CASE[f"rough_{s}"]["params"] for s in (20, 40, 60, 80)] == [[s, "stays_rough", 14.3] for s in (0.2, 0.4, 0.6, 0.8)]
    half, double = CASE["belief_x0.5"]["cfg"], CASE["belief_x2"]["cfg"]
    assert half["map_d"] == pytest.approx(33 / 136) and half["map_fa"] == pytest.approx(0.26) and double["map_d"] == pytest.approx(66 / 68) and double["map_d"] < 1 and double["map_fa"] == pytest.approx(1.04)
    assert [c["source"] for c in F.cases()] == [None] * 7 + ["central_P2"] * 2 and [c["cfg"]["mode"] for c in F.cases()].count("P1") == 1
    assert C.FAIR_SEEDS == tuple(range(221, 241)) and not set(C.FAIR_SEEDS) & (set(C.SIM_SEEDS_TUNE) | set(F.SPENT)) and len(F.SPENT) == 40
    assert C.FAIR_MARGINS == dict(fa_cell_days=0.10, detect_route_never=0.05, repair_never=0.05, unflagged_share=0.05) and (C.FAIR_TOL, C.FAIR_MAX_NEVER) == (0.10, 0.90)


def test_a_belief_above_one_is_refused(monkeypatch):
    monkeypatch.setattr(C, "FAIR_BELIEFS", (0.5, 3.0))
    with pytest.raises(ValueError):
        F.cases()


def test_seed_rules():
    F.check_seeds(C.FAIR_SEEDS, "test")
    F.check_seeds(C.SIM_SEEDS_TUNE, "tune")
    F.check_seeds((1, 2, 3), "trial")
    for seeds, stage in (((101,), "test"), ((120, 221), "test"), ((201,), "test"), ((220,), "test"), ((1,), "test"), ((5, 221), "test"), ((300,), "test"), ((), "test"), ((221,), "tune"), ((240,), "trial"), ((101,), "tune"), ((201,), "trial"), ((1,), "other")):
        with pytest.raises(ValueError):
            F.check_seeds(seeds, stage)


def test_the_scoring_functions_refuse_wrong_seeds_themselves():
    with pytest.raises(ValueError):
        case_rows(1, CASE["central_P2"], SETTINGS, None, "test")
    with pytest.raises(ValueError):
        case_rows(221, CASE["central_P2"], SETTINGS, None, "trial")
    with pytest.raises(ValueError):
        F.tune_rows(221, [("map", 0.5)], None)


def same_but_the_pairing(t):
    return t.drop(columns=["case", "repair_both_n", "repair_both_map", "repair_both_own"])


def test_belief_cases_reuse_the_same_potholes_and_passes():
    city = SmallCity()
    source = F.score_case(1, CASE["central_P2"], SETTINGS, city, "trial")
    wrong = case_rows(1, CASE["belief_x2"], SETTINGS, city, "trial", source)
    a, b = source[0].set_index("method"), wrong.set_index("method")
    assert set(a["year_sha"]) == set(b["year_sha"]) and list(b.index) == list(F.METHODS) and (b["case"] == "belief_x2").all()
    pd.testing.assert_frame_equal(same_but_the_pairing(a.loc[list(F.BASELINES)]), same_but_the_pairing(b.loc[list(F.BASELINES)]))
    assert not same_but_the_pairing(a.loc[["map"]]).equals(same_but_the_pairing(b.loc[["map"]]))
    direct = pd.DataFrame(R.run_seed(1, R.default_cfg(**CASE["belief_x2"]["cfg"]), city, dict(map=[0.5]))).iloc[0]
    assert all(b.loc["map", k] == direct[k] for k in F.SCORES[:3])


def slow_repairs(flags, count, route):
    out = {}
    days = len(count)
    for c in range(count.shape[1]):
        for t in range(1, days):
            if not (route[c] and count[t, c] == 0 and count[t - 1, c] > 0):
                continue
            cleared = False
            for u in range(t, days):
                if count[u, c] > 0:
                    break
                if not flags[u, c]:
                    cleared = True
                    break
            out[t, c] = bool(flags[t - 1, c]), bool(flags[t - 1, c]) and not cleared
    return out


def slow_both(a, b, count, route):
    x, y = slow_repairs(a, count, route), slow_repairs(b, count, route)
    both = [k for k in x if x[k][0] and y[k][0]]
    return len(both), sum(x[k][1] for k in both), sum(y[k][1] for k in both)


def test_belief_cases_pair_the_baselines_with_their_own_map():
    city = SmallCity()
    source = F.score_case(1, CASE["central_P2"], SETTINGS, city, "trial")
    central = source[0].set_index("method")
    pair = ["repair_both_n", "repair_both_map", "repair_both_own"]
    for name in ("belief_x0.5", "belief_x2"):
        got = case_rows(1, CASE[name], SETTINGS, city, "trial", source).set_index("method")
        year = F.Year(1, R.default_cfg(**CASE[name]["cfg"]), city)
        mine = year.flags("map", 0.5)
        for base in F.BASELINES:
            n, a, b = slow_both(mine, year.flags(F.rule_of(base), F.parse(SETTINGS[base]["param"])), year.count, year.route_cell)
            want = [n, a / n, b / n] if n else [0, math.nan, math.nan]
            assert got.loc[base, pair].astype(float).tolist() == pytest.approx(want, nan_ok=True)
        assert not got.loc[list(F.BASELINES), pair].equals(central.loc[list(F.BASELINES), pair])


def test_belief_cases_refuse_other_passes_seeds_or_settings():
    city = SmallCity()
    central, outcomes = F.score_case(1, CASE["central_P2"], SETTINGS, city, "trial")
    for bad in (central.assign(seed=2), central.assign(year_sha="x"), central[central["method"] != "B1"], central.assign(param="1.0")):
        with pytest.raises(ValueError):
            F.score_case(1, CASE["belief_x2"], SETTINGS, city, "trial", (bad, outcomes))
    with pytest.raises(ValueError):
        F.score_case(1, CASE["belief_x2"], SETTINGS, city, "trial")


def test_repairs_by_hand():
    count = np.array([[1, 1, 0, 2, 1], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, 0, 0, 0]])
    route = np.array([True, True, True, True, False])
    flags = np.array([[1, 1, 1, 0, 1], [1, 1, 1, 1, 1], [0, 1, 1, 1, 1], [1, 0, 1, 1, 1]], bool)
    events = F.repair_events(count, route)
    assert list(zip(events["day"].tolist(), events["cell"].tolist())) == [(1, 0), (1, 1), (1, 3)]
    mine = F.repair_outcome(flags, events, route)
    assert mine["flagged"].tolist() == [True, True, False] and mine["uncleared"].tolist() == [False, True, False]
    assert F.all_repairs(mine) == dict(repair_all_n=3, repair_uncleared_all=pytest.approx(1 / 3))
    other = F.repair_outcome(np.ones_like(flags), events, route)
    assert other["uncleared"].tolist() == [True, True, True]
    assert F.both_flagged(mine, other) == dict(repair_both_n=2, repair_both_map=0.5, repair_both_own=1.0)
    assert F.both_flagged(other, mine) == dict(repair_both_n=2, repair_both_map=1.0, repair_both_own=0.5)


def test_repairs_equal_a_slow_loop():
    rng = np.random.default_rng(4)
    count = (rng.random((60, 15)) < 0.3).astype(int) * rng.integers(1, 3, (60, 15))
    route = rng.random(15) < 0.8
    a, b = rng.random((60, 15)) < 0.75, rng.random((60, 15)) < 0.6
    events = F.repair_events(count, route)
    x, y = (F.repair_outcome(f, events, route) for f in (a, b))
    slow = slow_repairs(a, count, route)
    assert [slow[k] for k in zip(events["day"], events["cell"])] == list(zip(x["flagged"].tolist(), x["uncleared"].tolist())) and len(slow) == len(events["day"]) > 50
    n, p, q = slow_both(a, b, count, route)
    assert F.both_flagged(x, y) == dict(repair_both_n=n, repair_both_map=p / n, repair_both_own=q / n) and p > 0 and q > 0


def test_repairs_without_anything_to_divide_by():
    route = np.array([True])
    none = F.repair_outcome(np.ones((3, 1), bool), F.repair_events(np.zeros((3, 1), int), route), route)
    r = F.all_repairs(none)
    assert r["repair_all_n"] == 0 and math.isnan(r["repair_uncleared_all"])
    events = F.repair_events(column([1, 0, 0]), route)
    on, off = (F.repair_outcome(np.full((3, 1), v), events, route) for v in (True, False))
    r = F.both_flagged(on, off)
    assert r["repair_both_n"] == 0 and math.isnan(r["repair_both_map"]) and math.isnan(r["repair_both_own"]) and F.all_repairs(off)["repair_uncleared_all"] == 0
    with pytest.raises(ValueError):
        F.both_flagged(on, none)


def test_repairs_agree_with_the_verdict_score():
    t = case_rows(1, CASE["central_P2"], SETTINGS, SmallCity(), "trial")
    assert t["repair_all_n"].nunique() == 1 and (t["repair_n"] <= t["repair_all_n"]).all()
    assert (t["repair_uncleared_all"] * t["repair_all_n"]).tolist() == pytest.approx((t["repair_never"] * t["repair_n"]).tolist())
    is_map = t["method"] == "map"
    assert t.loc[is_map, ["repair_both_n", "repair_both_map", "repair_both_own"]].isna().all(axis=None) and (t["repair_both_n"] <= t["repair_n"])[~is_map].all()


def test_repairs_beside_the_verdict_by_hand():
    t = scored(850, 1000)
    r = F.compare_case(t, SETTINGS).iloc[0]
    assert (r["repair_all_n"], r["repair_both_n"], r["both_pairs"], r["uncleared_all_pairs"]) == (50, 10, 3, 3)
    assert [r[f"both_{k}"] for k in ("map", "baseline", "diff", "low", "high")] == pytest.approx([0.2, 0.4, *E.mean_ci([-0.3, -0.2, -0.1])])
    assert [r[f"uncleared_all_{k}"] for k in ("map", "baseline", "diff", "low", "high")] == pytest.approx([0.04, 0.05, *E.mean_ci([-0.03, -0.01, 0.01])])
    t.loc[(t["method"] == "B1") & (t["seed"] == 2), ["repair_both_map", "repair_both_own"]] = math.nan
    r = F.compare_case(t, SETTINGS).iloc[0]
    assert r["both_pairs"] == 2 and r["both_diff"] == pytest.approx(-0.2)


def test_repairs_beside_the_verdict_never_change_it():
    t = scored(850, 1000)
    other = t.assign(repair_all_n=1, repair_uncleared_all=np.where(t["method"] == "map", 0.9, 0.0), repair_both_n=0, repair_both_map=math.nan, repair_both_own=math.nan)
    a, b = F.compare_case(t, SETTINGS), F.compare_case(other, SETTINGS)
    old = list(a.columns[:a.columns.get_loc("fa_within_tol") + 1]) + ["may_claim_share"]
    pd.testing.assert_frame_equal(a[old], b[old])
    assert not (set(F.REPAIR_BESIDE) | {"repair_both_n"}) & (set(F.SCORES) | set(C.FAIR_MARGINS))


def test_saved_repairs_come_back_and_refuse_other_runs(tmp_path):
    rows, outcomes = F.score_case(1, CASE["central_P2"], SETTINGS, SmallCity(), "trial")
    path, sha = tmp_path / "a.npz", rows["year_sha"].iloc[0]
    F.save_outcomes(outcomes, sha, SETTINGS, path)
    back = F.read_outcomes(path, sha, SETTINGS)
    assert all(np.array_equal(back[m][k], outcomes[m][k]) and back[m][k].dtype == bool for m in F.METHODS for k in ("flagged", "uncleared")) and list(tmp_path.iterdir()) == [path]
    with pytest.raises(ValueError):
        F.read_outcomes(path, "x", SETTINGS)
    with pytest.raises(ValueError):
        F.read_outcomes(path, sha, dict(SETTINGS, B1=dict(param="1.0", status="matched")))


def test_saved_cases_must_have_the_settings_of_the_lock(tmp_path):
    F.case_file(tmp_path, "x", 1).parent.mkdir(parents=True)
    t = scored(850, 1000).query("seed == 1").assign(param=[SETTINGS[m]["param"] for m in F.METHODS])
    for c in CASE:
        F.save_table(t.assign(case=c), F.case_file(tmp_path, c, 1))
    assert len(F.read_cases(tmp_path, [1], SETTINGS)) == len(CASE) * len(F.METHODS)
    with pytest.raises(ValueError, match="other settings"):
        F.read_cases(tmp_path, [1], dict(SETTINGS, share_alt=dict(param="(3, 0.25, 2)", status="matched")))
    F.save_table(t.assign(case="hidden", param="0.6"), F.case_file(tmp_path, "hidden", 1))
    with pytest.raises(ValueError, match="other settings"):
        F.read_cases(tmp_path, [1], SETTINGS)


def test_cases_change_the_passes_and_the_second_share_rule_is_scored_by_itself():
    city = SmallCity()
    t = {n: case_rows(1, CASE[n], SETTINGS, city, "trial") for n in ("central_P2", "hidden", "rough_40")}
    assert len({x["year_sha"].iloc[0] for x in t.values()}) == 3
    assert "hidden_share_real" in t["hidden"] and t["rough_40"]["rough_share_real"].iloc[0] == pytest.approx(8 / 19, abs=1e-9)
    row = t["central_P2"].set_index("method").loc["share_alt"]
    assert row["param"] == "(14, 0.2, 1)" and row["fa_cell_days"] == F.Year(1, R.default_cfg(), city).row("share", (14, 0.2, 1))["fa_cell_days"]


def test_digest_sees_every_array():
    a, b = np.arange(4, dtype=np.int32), np.arange(4, dtype=np.int64)
    assert F.digest(a, b) == F.digest(b, a) and F.digest(a, b) != F.digest(a, b + 1) and F.digest(a) != F.digest(a, a)


def test_saved_tables_come_back_exactly(tmp_path):
    t = pd.DataFrame(dict(param=["0.5", "(7, 0.3, 2)"], x=[0.1 + 0.2, 1 / 3]))
    F.save_table(t, tmp_path / "a.csv")
    assert (F.read_table(tmp_path / "a.csv")["x"] == t["x"]).all() and F.read_table(tmp_path / "a.csv")["param"].tolist() == t["param"].tolist() and not (tmp_path / "a.tmp").exists()


def test_incomplete_runs_are_noticed(tmp_path):
    raw = raw_table((1,))
    F.tune_file(tmp_path, "x", 1).parent.mkdir(parents=True)
    for part, listed in F.tuning_parts().items():
        keys = {(m, str(p)) for m, p in listed}
        F.save_table(raw[[k in keys for k in zip(raw["method"], raw["param"])]], F.tune_file(tmp_path, part, 1))
    assert len(F.read_tuning(tmp_path, [1])) == 762
    F.save_table(F.read_table(F.tune_file(tmp_path, "clusters4", 1)).iloc[1:], F.tune_file(tmp_path, "clusters4", 1))
    with pytest.raises(ValueError):
        F.read_tuning(tmp_path, [1])


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "FAIR_RESULTS", tmp_path / "study")
    (tmp_path / "study").mkdir()
    F.curve_table(raw_table(), 100.0).to_csv(tmp_path / "study" / "curves_60.csv", index=False)
    return tmp_path / "study"


@pytest.mark.skipif(not HAVE_DATA, reason="simulator tables are not here")
def test_lock_holds_everything_and_refuses_changes(study, monkeypatch):
    curves, path = study / "curves_60.csv", study / "lock_60.json"
    lock = F.make_lock(curves, 0.5, C.FAIR_SEEDS)
    assert {"settings", "tuning_rule", "target_fa_cell_days", "margins", "verdict_rule", "claim_rule", "beside_rule", "versions", "tuning_seeds", "test_seeds", "cases", "inputs_sha256", "code_sha256", "tuning_sha256"} <= set(lock)
    assert set(lock["code_sha256"]) == set(F.CODE) and len(lock["inputs_sha256"]) == len(H.input_files()) and lock["target_fa_cell_days"] == 100
    with pytest.raises(ValueError, match="no lock"):
        F.check_lock(path, lock)
    assert F.write_lock(path, lock) is True and F.write_lock(path, lock) is False
    F.check_lock(path, F.make_lock(curves, 0.5, C.FAIR_SEEDS))
    for key, value in (("settings", dict(lock["settings"], B1=dict(param="1.0", status="matched"))), ("test_seeds", list(range(222, 242))), ("margins", dict(lock["margins"], repair_never=0.01)), ("verdict_rule", "x"), ("claim_rule", "x"), ("beside_rule", "x"), ("grid", {}), ("tuning_rule", "x"),
                       ("inputs_sha256", dict(lock["inputs_sha256"], a="b")), ("code_sha256", dict(lock["code_sha256"], a="b")), ("cases", lock["cases"][:-1]), ("trial", True)):
        with pytest.raises(ValueError, match=key):
            F.check_lock(path, dict(lock, **{key: value}))
        with pytest.raises(ValueError, match=key):
            F.write_lock(path, dict(lock, **{key: value}))
    monkeypatch.setattr(C, "FAIR_MARGINS", dict(C.FAIR_MARGINS, unflagged_share=0.5))
    with pytest.raises(ValueError, match="margins"):
        F.check_lock(path, F.make_lock(curves, 0.5, C.FAIR_SEEDS))


@pytest.mark.skipif(not HAVE_DATA, reason="simulator tables are not here")
def test_no_lock_is_written_after_runs_exist(study):
    lock = F.make_lock(study / "curves_60.csv", 0.5, C.FAIR_SEEDS)
    folder = F.case_file(study, "x", 1).parent
    folder.mkdir(parents=True)
    (folder / "x_1.csv").write_text("a\n")
    with pytest.raises(ValueError, match="without a lock"):
        F.write_lock(study / "lock_60.json", lock)


def script():
    spec = importlib.util.spec_from_file_location("script_60", C.ROOT / "scripts" / "60_fair_baselines.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_without_a_step_only_prints_the_usage(study, monkeypatch, capsys):
    def never(*a, **k):
        raise AssertionError("nothing may run")
    s = script()
    for name in ("run_tuning", "run_cases", "score_case", "write_lock", "check_lock", "make_lock"):
        monkeypatch.setattr(F, name, never)
    monkeypatch.setattr(H, "load_inputs", never)
    for argv in ([], ["--workers", "1"], ["--minutes", "5"]):
        assert s.main(argv) == 0
        text = capsys.readouterr().out
        assert text.startswith("usage") and "--step" in text and "OK " not in text


@pytest.mark.skipif(not HAVE_DATA, reason="simulator tables are not here")
def test_other_library_versions_warn_and_do_not_refuse(study, capsys):
    path = study / "lock_60.json"
    lock = F.make_lock(study / "curves_60.csv", 0.5, C.FAIR_SEEDS)
    assert set(lock["versions"]) == {"python", "numpy", "pandas", "scipy", "scikit_learn"} and all(lock["versions"].values())
    F.write_lock(path, dict(lock, versions=dict(lock["versions"], scikit_learn="0.1")))
    saved = path.read_text()
    F.check_lock(path, lock)
    assert F.write_lock(path, lock) is False and path.read_text() == saved
    assert F.other_versions(path, lock) == [f"scikit_learn 0.1 in the lock, {lock['versions']['scikit_learn']} here"]
    script().warn_versions(path, lock)
    assert capsys.readouterr().out.startswith("WARNING")
    with pytest.raises(ValueError, match="margins"):
        F.check_lock(path, dict(lock, margins={}))


@pytest.mark.skipif(not HAVE_DATA, reason="simulator tables are not here")
def test_script_refuses_to_test_without_or_against_the_lock(study, monkeypatch):
    def never(*a, **k):
        raise AssertionError("nothing may be scored")
    monkeypatch.setattr(F, "run_cases", never)
    monkeypatch.setattr(F, "score_case", never)
    s = script()
    with pytest.raises(SystemExit, match="no lock"):
        s.main(["--step", "test"])
    F.write_lock(study / "lock_60.json", F.make_lock(study / "curves_60.csv", F.map_threshold(), C.FAIR_SEEDS))
    with pytest.raises(AssertionError):
        s.main(["--step", "test"])
    text = (study / "curves_60.csv").read_text().replace("Simulated", "Simulated ")
    (study / "curves_60.csv").write_text(text)
    with pytest.raises(SystemExit, match="tuning_sha256"):
        s.main(["--step", "test"])
    (study / "curves_60.csv").unlink()
    with pytest.raises(SystemExit, match="tune first"):
        s.main(["--step", "test"])
    with pytest.raises(SystemExit):
        s.main(["--step", "tune", "--trial"])


@pytest.mark.skipif(not HAVE_DATA, reason="simulator tables are not here")
def test_seed_1_gives_the_known_numbers():
    year = F.Year(1, R.default_cfg(), H.load_inputs()[0])
    for method, param, want in (("map", 0.5, (13299, 0.096, 0.154, 0.247)), ("share", (7, 0.3, 2), (10410, 0.118, 0.080, 0.320))):
        r = year.row(method, param)
        assert r["fa_cell_days"] == want[0] and [r[k] for k in F.SCORES[1:]] == pytest.approx(want[1:], abs=0.0005)


@pytest.mark.skipif(not HAVE_DATA, reason="simulator tables are not here")
def test_comparison_with_script_21_notices_a_difference():
    old = pd.read_csv(H.TUNE_DIR / "tuning_grid.csv", dtype={"param": str}, float_precision="round_trip")
    assert F.same_as_script_21(old, C.SIM_SEEDS_TUNE) == dict(rows=155, of=155, map_rows=50, map_gap=0.0, base_rows=105, base_gap=0.0, ok=True)
    is_map = old["method"] == "map"
    assert not F.same_as_script_21(old.assign(repair_never=old["repair_never"] + 1e-6 * is_map), C.SIM_SEEDS_TUNE)["ok"]
    assert not F.same_as_script_21(old.assign(fa_cell_days=old["fa_cell_days"] * np.where(is_map, 1, 1.006)), C.SIM_SEEDS_TUNE)["ok"]
    assert not F.same_as_script_21(old[~is_map], C.SIM_SEEDS_TUNE)["ok"]


def test_new_files_have_no_comments_or_docstrings():
    for path in (C.ROOT / "irat" / "fair_baselines.py", C.ROOT / "scripts" / "60_fair_baselines.py", C.ROOT / "tests" / "test_fair_baselines.py"):
        text = path.read_text(encoding="utf-8")
        assert not [t for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type == tokenize.COMMENT]
        assert not [n for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(n)]
    lines = (C.ROOT / "irat" / "config.py").read_text(encoding="utf-8").splitlines()
    start = lines.index("CHK_BLOCKS = (15, 25, 40)") + 1
    assert [l.split(" = ")[0] for l in lines[start:start + 16]] == ["FAIR_SEEDS", "FAIR_THRESHOLDS", "FAIR_CLEAR", "FAIR_DAYS", "FAIR_SHARES", "FAIR_LEAST", "FAIR_FINE_DAYS", "FAIR_FINE_SHARES", "FAIR_FINE_LEAST", "FAIR_TOL", "FAIR_MAX_NEVER", "FAIR_MARGINS", "FAIR_HIDDEN", "FAIR_ROUGH", "FAIR_BELIEFS", "FAIR_RESULTS"]
    assert not any("#" in l for l in lines[start:start + 16])


@pytest.mark.skipif(not (C.FAIR_RESULTS / "curves_60.csv").exists(), reason="run scripts/60_fair_baselines.py --step tune first")
def test_saved_tuning_follows_the_rule():
    curves = F.read_table(C.FAIR_RESULTS / "curves_60.csv")
    settings, target = F.pick_all(curves, F.map_threshold())
    assert len(curves) == 762 and (curves["grid"] == F.APPROVED).sum() == 268 and (curves["seeds"] == 5).all() and target == pytest.approx(13009.6, abs=0.05)
    band = pd.read_csv(C.FAIR_RESULTS / "band_60.csv", dtype={"param": str})
    named = {n: p for p, names in zip(band["param"], band["picked_as"].fillna("")) for n in names.split()}
    assert named == {n: settings[n]["param"] for n in F.SHARE_PICKS} and settings["share"]["param"] == "(14, 0.3, 2)"
    assert band["fa_cell_days"].between(0.9 * target, 1.1 * target).all()
    if (C.FAIR_RESULTS / "lock_60.json").exists():
        lock = json.loads((C.FAIR_RESULTS / "lock_60.json").read_text(encoding="utf-8"))
        assert lock["settings"] == settings and lock["test_seeds"] == list(C.FAIR_SEEDS) and lock["tuning_sha256"] == H.fingerprint(C.FAIR_RESULTS / "curves_60.csv") and lock["trial"] is False


@pytest.mark.skipif(not (C.FAIR_RESULTS / "summary_60.json").exists(), reason="run scripts/60_fair_baselines.py first")
def test_saved_result_60_follows_its_rule():
    s = json.loads((C.FAIR_RESULTS / "summary_60.json").read_text(encoding="utf-8"))
    t = pd.read_csv(C.FAIR_RESULTS / "compare_60.csv", dtype={"param": str})
    runs = F.read_table(C.FAIR_RESULTS / "runs_60.csv.gz")
    assert s["problems"] == [] and s["trial"] is False and s["seeds"] == list(C.FAIR_SEEDS) and set(runs["seed"]) == set(C.FAIR_SEEDS)
    assert len(t) == len(CASE) * len(F.BASELINES) * len(F.SCORES) and len(runs) == len(CASE) * len(F.METHODS) * len(C.FAIR_SEEDS)
    for (case, base), g in t.groupby(["case", "baseline"]):
        x = runs[runs["case"] == case]
        for r in g.itertuples():
            d = E.paired(x, "map", base, r.metric)
            margin = F.margin_of(r.metric, x[x["method"] == base][r.metric].mean())
            assert d == pytest.approx((r.diff, r.low, r.high)) and F.call(*d, margin) == r.call
        assert F.verdict(g["call"]) == g["verdict"].iloc[0] == s["verdicts"][case][base]
    assert s["map_beats_share_rule"] == {n: F.may_claim(v) for n, v in s["verdicts"].items()}

"""Phase 4: simulated potholes (irat/sim_truth.py and config sweeps). Small made-up inputs only."""
import math

import numpy as np
import pandas as pd
import pytest

from irat import config as C
from irat import sim_truth as S


def _fms():
    return pd.DataFrame({
        "Type_of_Wo": ["Pothole", "Pothole", "Pothole", "Pothole", "Road Cutting", None, "Pothole"],
        "Status": ["Assigned", "Work Done", "Rejected", "Transferred", "Assigned", "Assigned", "Resolved"],
        "Ward_Name": ["A (10)", "A (10)", "A (10)", "B (20)", "B (20)", "B (20)", "B (20)"],
        "Open_Date": ["01/05/2022"] * 7,
        "commentdat": ["01/05/2022", "11/05/2022", "01/05/2022", "01/05/2022", "01/05/2022", "01/05/2022", "21/05/2022"],
    })


def test_mean_from_median_and_geometric_median():
    assert S.mean_from_median(45) == pytest.approx(45 / math.log(2))
    with pytest.raises(ValueError):
        S.mean_from_median(0)
    life = np.random.default_rng(1).geometric(1 / S.mean_from_median(45), size=200_000)
    assert abs(np.median(life) - 45) <= 1.0          # the median of the delays is the median that was asked for
    assert abs(life.mean() - S.mean_from_median(45)) < 0.6


def test_day_months_and_monsoon_days():
    m = S.day_months(C.SIM_START_DATE, C.SIM_DAYS)
    assert len(m) == 365 and (m[:30] == 4).all() and m[0] == 4
    assert np.isin(m, C.SIM_MONSOON_MONTHS).sum() == 183       # 30+31+31+30+31+30 days of June to November


def test_arrival_rates():
    months = np.array([5, 6, 7, 12])
    r = S.arrival_rates(8523, 65.0, 1.0, months, (6, 7), 3.0)
    base = 8523 / 65.0
    assert r == pytest.approx([base, 3 * base, 3 * base, base])
    r2 = S.arrival_rates(8523, 65.0, 2.0, months, (6, 7), 1.0)
    assert r2 == pytest.approx([2 * base] * 4)
    with pytest.raises(ValueError):
        S.arrival_rates(1, 0.0, 1.0, months, (6,), 1.0)


def test_parse_ward_and_fms_counts():
    w = S.parse_fms_ward(pd.Series(["Anjanapura (196)", "X (1)", "no number", "Y (12) extra", None]))
    assert w.iloc[0] == 196 and w.iloc[1] == 1 and w.isna().tolist()[2:] == [True, True, True]
    p = S.fms_potholes(_fms())
    assert len(p) == 3                                  # Rejected, Transferred, Road Cutting and untyped rows dropped
    c = S.fms_ward_counts(_fms())
    assert c.to_dict() == {10: 2, 20: 1}


def test_fms_done_by_kaplan_meier():
    d = _fms()
    # kept rows: A Assigned (open, censored 18 Jun = 48 d), A Work Done (10 d), B Resolved (20 d)
    got = S.fms_done_by(d, [5, 10, 20, 100])
    assert got[5] == 0.0
    assert got[10] == pytest.approx(1 / 3)
    # after the first event 2 are at risk: the Resolved one at 20 d is 1 of 2
    assert got[20] == pytest.approx(1 - (2 / 3) * (1 / 2))
    assert got[100] == got[20]


def _pieces():
    ward = np.array([1, 1, 1, 2, 2, 3])
    length = np.array([10.0, 20.0, 20.0, 25.0, 25.0, 50.0])
    return ward, length


def test_p2_even_per_km():
    ward, length = _pieces()
    p = S.piece_probabilities(ward, length, "P2")
    assert p.sum() == pytest.approx(1.0)
    assert p == pytest.approx(length / length.sum())


def test_p1_follows_fms_share_and_length_inside_ward():
    ward, length = _pieces()
    counts = pd.Series({1: 6, 2: 2, 9: 50}, name="fms")     # ward 9 has no road, ward 3 has no FMS potholes
    p = S.piece_probabilities(ward, length, "P1", counts)
    assert p.sum() == pytest.approx(1.0)
    by_ward = pd.Series(p).groupby(ward).sum()
    assert by_ward[1] == pytest.approx(6 / 8) and by_ward[2] == pytest.approx(2 / 8) and by_ward[3] == 0.0
    assert p[1] / p[0] == pytest.approx(2.0)                # inside a ward: proportional to length


def test_probability_errors():
    ward, length = _pieces()
    with pytest.raises(ValueError):
        S.piece_probabilities(ward, length, "P3")
    with pytest.raises(ValueError):
        S.piece_probabilities(ward, length * 0, "P2")
    with pytest.raises(ValueError):
        S.piece_probabilities(ward, length, "P1", pd.Series({77: 3}))


def test_draw_pieces_matches_probabilities():
    p = np.array([0.0, 0.7, 0.3])
    x = S.draw_pieces(np.random.default_rng(3), p, 100_000)
    assert (x != 0).all()
    assert abs((x == 1).mean() - 0.7) < 0.01


def _truth(seed=1, mode="P2", mult=1.0, scale=1.0, delay=20.0, days=365, standing=3000):
    ward, length = np.repeat(np.arange(50), 20), np.full(1000, 25.0)
    probs = S.piece_probabilities(ward, length, mode, pd.Series(np.arange(1, 51), index=np.arange(50)))
    months = S.day_months(C.SIM_START_DATE, days)
    rates = S.arrival_rates(standing, delay, scale, months, C.SIM_MONSOON_MONTHS, mult)
    return S.make_truth(seed, probs, standing, delay, rates, scale), rates


def test_same_seed_same_truth_other_seed_differs():
    a, _ = _truth(5)
    b, _ = _truth(5)
    c, _ = _truth(6)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) != len(c) or not a["piece_idx"].equals(c["piece_idx"])


def test_p1_and_p2_share_counts_and_dates_not_places():
    a, _ = _truth(7, "P1")
    b, _ = _truth(7, "P2")
    assert a["appear_day"].equals(b["appear_day"]) and a["repair_day"].equals(b["repair_day"])
    assert not a["piece_idx"].equals(b["piece_idx"])


def test_truth_structure():
    t, _ = _truth(2)
    n0 = int(t["initial"].sum())
    assert (t.loc[t["initial"], "appear_day"] == 0).all()
    assert (t.loc[~t["initial"], "appear_day"] >= 1).all()      # new potholes start on day 1 or later
    assert (t["repair_day"] > t["appear_day"]).all()
    assert abs(n0 - 3000) < 5 * math.sqrt(3000)
    assert t["piece_idx"].between(0, 999).all()


def test_steady_state_stock_equals_standing():
    stocks = []
    for s in range(5):
        t, _ = _truth(100 + s, mult=1.0, standing=3000, delay=20.0)
        stocks.append(S.stock_by_day(t["appear_day"], t["repair_day"], 365).mean())
    assert abs(np.mean(stocks) - 3000) < 0.02 * 3000


def test_monsoon_raises_arrivals_by_the_multiplier():
    t, rates = _truth(3, mult=3.0)
    new = t[~t["initial"]]
    months = S.day_months(C.SIM_START_DATE, 365)
    wet = np.isin(months, C.SIM_MONSOON_MONTHS)
    n_wet = new["appear_day"].isin(np.flatnonzero(wet)).sum() / wet.sum()
    n_dry = new["appear_day"].isin(np.flatnonzero(~wet)).sum() / (~wet).sum()
    assert n_wet / n_dry == pytest.approx(3.0, rel=0.08)


def test_scale_doubles_stock_and_arrivals():
    a, _ = _truth(4, scale=1.0)
    b, _ = _truth(4, scale=2.0)
    assert len(b) / len(a) == pytest.approx(2.0, rel=0.06)


def test_stock_by_day_against_brute_force():
    appear = np.array([0, 0, 2, 3, 3])
    repair = np.array([1, 5, 4, 10, 4])
    got = S.stock_by_day(appear, repair, 6)
    want = [sum(a <= t < r for a, r in zip(appear, repair)) for t in range(6)]
    assert got.tolist() == want                                  # repair_day beyond the run (10) is censored


def test_short_delay_rejected():
    with pytest.raises(ValueError):
        S.make_truth(1, np.array([1.0]), 10, 0.5, np.ones(5))


def test_seeds_do_not_overlap():
    assert len(C.SIM_SEEDS_TUNE) == 5 and len(C.SIM_SEEDS_TEST) == 20
    assert not set(C.SIM_SEEDS_TUNE) & set(C.SIM_SEEDS_TEST)
    assert len(set(C.SIM_SEEDS_TUNE)) == 5 and len(set(C.SIM_SEEDS_TEST)) == 20


def test_sweeps_contain_the_central_values():
    assert C.SIM_REPAIR_MEDIAN_DAYS in C.SIM_REPAIR_MEDIAN_SWEEP
    assert C.SIM_ARRIVAL_SCALE in C.SIM_ARRIVAL_SWEEP and C.SIM_MONSOON_MULT in C.SIM_MONSOON_SWEEP


# ---------------- script 19 ----------------
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("sim19", ROOT / "scripts" / "19_sim_truth.py")
s19 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s19)


def test_run_truth_matches_direct_calls():
    ward, length = np.repeat(np.arange(10), 10), np.full(100, 25.0)
    probs = S.piece_probabilities(ward, length, "P2")
    t, stock = s19.run_truth(9, "P2", probs, 500, 45, 1.0, 3.0)
    mean = S.mean_from_median(45)
    rates = S.arrival_rates(500, mean, 1.0, S.day_months(C.SIM_START_DATE, C.SIM_DAYS), C.SIM_MONSOON_MONTHS, 3.0)
    pd.testing.assert_frame_equal(t, S.make_truth(9, probs, 500, mean, rates, 1.0))
    assert len(stock) == C.SIM_DAYS and stock[0] == int(t["initial"].sum())


def test_saved_summary_has_no_problems():
    f = C.RESULTS / "phase4_19_truth" / "summary_19.json"
    if not f.exists():
        pytest.skip("script 19 has not been run here")
    d = json.loads(f.read_text())
    assert d["problems"] == [] and d["fms_potholes"] == 8523

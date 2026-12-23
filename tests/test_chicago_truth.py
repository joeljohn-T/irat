import importlib.util
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("truth55", ROOT / "scripts" / "55_chicago_truth.py")
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
from irat import chicago_truth as T
from irat import config as C
from irat import sim_truth as S

LAT, LON = 41.88, -87.63
CELL = h3.latlng_to_cell(LAT, LON, C.H3_RESOLUTION)


def _raw(**over):
    row = dict(sr_number="A", created_date="2022-03-01T10:00:00.000", closed_date="2022-03-05T09:00:00.000", status="Completed", origin="Internet", duplicate="False", latitude=str(LAT), longitude=str(LON))
    row.update(over)
    return row


def _reasons(rows, cells=(CELL,)):
    rep = T.parse_reports(pd.DataFrame(rows, columns=T.RAW_COLUMNS))
    return rep, T.drop_reasons(rep, cells)[0].tolist()


def _table(spans, piece=None):
    a, b = zip(*spans)
    return pd.DataFrame({"created_date": pd.to_datetime(list(a)), "closed_date": pd.to_datetime(list(b)), "piece_idx": piece or list(range(len(spans)))})


def test_every_drop_reason():
    rows = [_raw(), _raw(sr_number="B", status="Canceled"), _raw(sr_number="C", status="Open", closed_date=None), _raw(sr_number="D", status="Paused"), _raw(sr_number="E", duplicate="True"),
            _raw(sr_number="F", closed_date=None), _raw(sr_number="G", closed_date="2022-02-27T10:00:00.000"), _raw(sr_number="H"), _raw(sr_number="A", created_date="2022-03-02T10:00:00.000"),
            _raw(sr_number="I", created_date="2022-03-01T11:00:00.000", latitude=None), _raw(sr_number="J", created_date="2022-03-01T12:00:00.000", latitude="40.0"),
            _raw(sr_number="K", closed_date="2022-03-01T10:20:00.000"), _raw(sr_number="L", created_date="2022-03-01T13:00:00.000", latitude="41.70"), _raw(sr_number="M", created_date="bad")]
    _, r = _reasons(rows)
    assert r == ["kept", "canceled", "never_closed", "other_status", "flagged_duplicate", "completed_without_closing_date", "closed_before_created", "exact_duplicate", "exact_duplicate",
                 "no_coordinates", "outside_box", "closed_within_1_day", "no_road_cell", "no_created_date"]
    assert set(r) == set(T.REASONS)


def test_a_kept_pothole_always_has_a_whole_day():
    _, r = _reasons([_raw(created_date="2022-03-01T23:00:00.000", closed_date="2022-03-02T22:59:00.000"), _raw(sr_number="B", created_date="2022-03-01T23:00:00.000", closed_date="2022-03-02T23:01:00.000")])
    assert r == ["closed_within_1_day", "kept"]


def test_a_dropped_report_does_not_make_a_later_one_a_duplicate():
    _, r = _reasons([_raw(duplicate="True"), _raw(sr_number="B")])
    assert r == ["flagged_duplicate", "kept"]


def test_drop_table_adds_up():
    t = T.drop_table([2021, 2021, 2022], ["kept", "canceled", "kept"], [2021, 2022, 2023]).set_index("year")
    assert t["reports"].tolist() == [2, 1, 0] and t["kept"].tolist() == [1, 1, 0] and t["canceled"].tolist() == [1, 0, 0]


def test_year_truth_days_and_convention():
    t = _table([("2021-12-20", "2022-01-03"), ("2022-01-01", "2022-01-02"), ("2022-12-31", "2023-02-01"), ("2021-05-01", "2022-01-01"), ("2023-01-01", "2023-01-05"), ("2021-01-01", "2024-01-01")])
    y = T.year_truth(t, 2022, "as_recorded")
    assert y["row"].tolist() == [0, 1, 2, 5]
    assert y["appear_day"].tolist() == [0, 0, 364, 0] and y["repair_day"].tolist() == [2, 1, 396, 730]
    assert y["initial"].tolist() == [True, False, False, True]
    count = T.year_counts(y, np.zeros(4, int), 2022, 1)[:, 0]
    assert count[0] == 3 and count[1] == 2 and count[2] == 1 and count[364] == 2 and len(count) == 365
    assert np.array_equal(count, S.stock_by_day(y["appear_day"], y["repair_day"], 365))


def test_caps_never_lengthen_and_keep_every_row():
    t = _table([("2022-01-01", "2022-01-05"), ("2022-01-01", "2022-01-31"), ("2022-01-01", "2022-02-01"), ("2022-01-01", "2022-04-01"), ("2022-01-01", "2022-04-02"), ("2022-01-01", "2024-01-01")])
    days = {c: (T.repair_dates(t, c) - t["created_date"]).dt.days.tolist() for c in T.CASES}
    assert days == {"cap_90": [4, 30, 31, 90, 90, 90], "as_recorded": [4, 30, 31, 90, 91, 730], "cap_30": [4, 30, 30, 30, 30, 30]}
    assert T.MAIN_CASE == "cap_90" and T.CASES[T.MAIN_CASE] == C.CHICAGO_LONG_OPEN_DAYS and len(T.year_truth(t, 2022)) == 6
    for bad in (0, 1.5):
        with pytest.raises(ValueError):
            T.capped_date(t["created_date"], t["closed_date"], bad)


def test_cap_moves_a_pothole_out_of_the_next_year():
    t = _table([("2021-06-01", "2022-06-01"), ("2021-12-20", "2022-06-01")])
    assert T.year_truth(t, 2022, "as_recorded")["row"].tolist() == [0, 1]
    y = T.year_truth(t, 2022)
    assert y["row"].tolist() == [1] and y["repair_day"].tolist() == [78] and y["initial"].tolist() == [True]
    assert T.year_truth(t, 2022, "cap_30")["repair_day"].tolist() == [18]
    assert T.year_truth(t, 2022, repair=pd.to_datetime(["2021-07-01", "2022-01-02"]))["repair_day"].tolist() == [1]


def test_patch_share_by_open_time():
    b = T.share_by_open_time([1.0, 2, 7, 8, 30, 31, 90, 91, 180, 200], [1, 1, 1, 1, 1, 1, 1, 1, 0, 0])
    assert b["open_days"].tolist() == ["1 to 7", "7 to 30", "30 to 90", "90 to 180", "over 180"] and b["potholes"].tolist() == [2, 2, 2, 2, 1]
    assert b["patch_record_share"].tolist() == [1, 1, 1, 0.5, 0] and T.first_drop(b) == 90
    assert T.first_drop(T.share_by_open_time([2, 8, 31, 91, 200], [1] * 5)) is None
    assert T.first_drop(T.share_by_open_time([8, 31], [1, 0])) is None and T.first_drop(T.share_by_open_time([2, 8], [0, 1])) is None


def test_road_gap_and_tie():
    p = pd.DataFrame({"lat": [41.88, 41.8802], "lon": [-87.63, -87.63], "feature_class": ["primary", "residential"]})
    a, b = T.road_gap([41.88, 41.88011], [-87.63, -87.63], p)
    assert a[0] == 0 and b[0] == pytest.approx(22.2, abs=0.2) and abs(a[1] - b[1]) < C.CHICAGO_TIE_GAP_M < abs(a[0] - b[0])
    assert np.isinf(T.road_gap([41.88], [-87.63], p[:1])[1]).all()


def test_closing_months_say_when_totals_are_incomplete():
    m = T.closing_months(["2024-12-10", "2024-12-11", "2025-02-01", "2025-06-01"], [5, 100, 200, 300], "2024-12-31").set_index("month")
    assert m.index.tolist() == ["2024-12", "2025-02"] and m["long_closings"].tolist() == [1, 1] and m["all_closings_complete"].tolist() == [True, False]
    assert m.loc["2024-12", "long_share"] == 0.5 and np.isnan(m.loc["2025-02", "long_share"])


def test_leap_year_has_366_days():
    assert [T.year_days(y) for y in (2021, 2022, 2023, 2024)] == [365, 365, 365, 366]
    y = T.year_truth(_table([("2024-12-31", "2025-01-10")]), 2024)
    assert y["appear_day"].tolist() == [365]


def test_key_shares_by_hand():
    y = pd.DataFrame({"appear_day": [0, 0, 100], "repair_day": [73, 73, 173]})
    c = T.year_counts(y, np.array([0, 0, 1]), 2021, 4)
    k = T.key_shares(c)
    assert k["cells_ever"] == 0.5 and k["cell_days"] == pytest.approx((73 + 73) / (365 * 4)) and k["standing_per_day"] == pytest.approx(219 / 365)
    assert T.key_shares(c, [True, False, False, False])["cell_days"] == pytest.approx(73 / 365)
    assert T.key_shares(c, [False] * 4)["cell_days"] is None


def test_nearest_piece_distance_in_metres():
    idx, d = T.nearest_piece([41.88], [-87.63], [41.90, 41.881], [-87.63, -87.63])
    assert idx.tolist() == [1] and d[0] == pytest.approx(111.1, abs=0.6)
    assert len(T.nearest_piece([], [], [41.9], [-87.6])[0]) == 0
    with pytest.raises(ValueError):
        T.nearest_piece([41.9], [-87.6], [], [])


def test_batch_days_need_many_closings_and_long_waits():
    d = pd.date_range("2022-01-01", periods=40)
    closed = [x for x in d for _ in range(20)] + [d[20]] * 60 + [d[30]] * 60
    open_days = [5.0] * 800 + [120.0] * 60 + [5.0] * 60
    t = T.closing_days(closed, open_days, "2022-12-31")
    b = T.batch_days(t)
    assert b["day"].tolist() == [d[20]] and b["closings"].tolist() == [80] and b["long_share"].iloc[0] == 0.75 and b["ratio"].iloc[0] == 4.0
    assert len(T.closing_days(closed, open_days, "2022-01-10")) == 10
    assert T.closing_days([], [], "2022-01-10").empty and T.batch_days(T.closing_days([], [], "2022-01-10")).empty


def test_overlap_share():
    a, b = pd.to_datetime(["2022-01-01", "2022-01-05", "2022-01-07", "2022-01-02"]), pd.to_datetime(["2022-01-10", "2022-01-06", "2022-01-08", "2022-01-03"])
    assert T.overlap_share(["p", "p", "p", "q"], a, b) == 0.5
    assert T.overlap_share(["p", "q"], a[:2], b[:2]) == 0.0
    assert T.overlap_share([], [], []) is None


def test_patch_match_needs_place_and_time():
    xy = np.array([[0.0, 0.0], [1000.0, 0.0], [2000.0, 0.0], [3000.0, 0.0]])
    closed = pd.to_datetime(["2022-03-10 12:00:00"] * 4)
    pxy = np.array([[30.0, 0.0], [1000.0, 60.0], [2000.0, 0.0], [3000.0, 0.0]])
    done = pd.to_datetime(["2022-03-10 12:00:01", "2022-03-10 12:00:00", "2022-03-14 12:00:00", "2022-03-13 12:00:00"])
    hit, gap = T.patch_match(xy, closed, pxy, done)
    assert hit.tolist() == [True, False, False, True] and gap[0] == 1.0 and np.isinf(gap[1])
    assert not T.patch_match(xy, closed, pxy[:0], done[:0])[0].any() and len(T.patch_match(xy[:0], closed[:0], pxy, done)[0]) == 0


def test_quantiles_and_share_without_data():
    assert T.quantiles([])["p50"] is None and T.quantiles([])["n"] == 0 and T.quantiles([1.0, 3.0])["p50"] == 2.0
    assert T.share(1, 0) is None and s.pct(None) == "n/a"


def test_missing_months_are_named(tmp_path):
    pd.DataFrame([_raw()]).to_csv(tmp_path / "2022-03.csv.gz", index=False)
    d, gone = T.read_months(tmp_path, ["2022-03", "2022-04"], T.RAW_COLUMNS)
    assert len(d) == 1 and gone == ["2022-04"] and d["file_month"].tolist() == ["2022-03"]
    assert T.read_months(tmp_path, ["2021-01"], T.RAW_COLUMNS)[0].empty


@pytest.mark.skipif(not C.CHICAGO_TRUTH_FILE.exists(), reason="script 55 has not run")
def test_saved_table():
    t = T.load_truth()
    assert (t["closed_date"] > t["created_date"]).all() and t["sr_number"].is_unique and (t["open_days"] > C.CHICAGO_TRUTH_MIN_OPEN_DAYS - 1e-3).all()
    assert (t["repair_cap_90"] == T.repair_dates(t).dt.strftime("%Y-%m-%d")).all() and (t["repair_cap_30"] == T.repair_dates(t, "cap_30").dt.strftime("%Y-%m-%d")).all()
    names = {c.lower() for c in t.columns}
    assert not names & {"name", "phone", "address", "street_address"}

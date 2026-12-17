"""Phase 5: script 23 (Chicago data download and check). No internet: a small fake server stands in for the
Chicago Data Portal, and made-up tables stand in for the saved files."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("chi23", ROOT / "scripts" / "23_chicago_data_check.py")
m23 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m23)
from irat import config as C  # noqa: E402


# ---------------- fake server ----------------
class Resp:
    def __init__(self, status, payload=None, text=""):
        self.status_code, self.payload, self.text = status, payload, text

    def json(self):
        if self.payload is None:
            raise ValueError("no json")
        return self.payload


class FakeServer:
    """Answers count(*) and paged row requests for one fixed list of rows."""

    def __init__(self, rows, refuse_order_id=False, fail_first=0, error_status=None, raise_first=0):
        self.rows, self.refuse, self.fail_first, self.error_status, self.raise_first = rows, refuse_order_id, fail_first, error_status, raise_first
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(dict(params))
        if len(self.calls) <= self.raise_first:
            raise TimeoutError("read timed out")
        if len(self.calls) <= self.fail_first:
            return Resp(503, text="busy")
        if self.error_status:
            return Resp(self.error_status, text="nope")
        if params.get("$select") == "count(*)":
            return Resp(200, [{"count": str(len(self.rows))}])
        if self.refuse and params["$order"] == ":id":
            return Resp(400, text="cannot order by :id")
        off, lim = int(params["$offset"]), int(params["$limit"])
        return Resp(200, self.rows[off:off + lim])


NOSLEEP = lambda s: None  # noqa: E731


def _rows(n, **extra):
    return [dict(request_date=f"2020-03-{1 + i % 28:02d}T10:00:00.000", latitude="41.8", longitude="-87.7", **extra) for i in range(n)]


# ---------------- small formulas ----------------
def test_month_list_and_bounds():
    assert m23.month_list("2018-11", "2019-02") == ["2018-11", "2018-12", "2019-01", "2019-02"]
    assert m23.month_bounds("2018-12") == ("2018-12-01T00:00:00", "2019-01-01T00:00:00")     # year rollover
    assert m23.month_bounds("2020-02")[1] == "2020-03-01T00:00:00"
    assert m23.month_list("2020-01", "2020-01") == ["2020-01"]


def test_build_where_with_and_without_extra_clause():
    s = m23.DATASETS
    w = m23.build_where(s["311_old"], "2015-06")
    assert w == "creation_date >= '2015-06-01T00:00:00' AND creation_date < '2015-07-01T00:00:00'"
    w2 = m23.build_where(s["311_new"], "2020-03")
    assert w2.startswith("sr_short_code='PHF' AND created_date >= '2020-03-01T00:00:00'") and "< '2020-04-01T00:00:00'" in w2


def test_share_and_pct_have_no_division_by_zero():
    assert m23.share(1, 0) is None and m23.share(0, 0) is None and m23.share(1, 4) == 0.25
    assert m23.pct(None) == "n/a" and m23.pct(float("nan")) == "n/a" and m23.pct(0.0123) == "1.23%"


def test_duplicate_flags():
    old = pd.Series(["Completed", "Completed - Dup", "Open", "Open - Dup", None])
    assert list(m23.is_dup_old(old)) == [False, True, False, True, False]
    new = pd.Series(["true", "True", "false", "False", None, " TRUE "])
    assert list(m23.is_dup_new(new)) == [True, True, False, False, False, True]


def test_coord_stats_missing_zero_outside_and_empty():
    box = C.CHICAGO_BOX
    s = m23.coord_stats([41.8, None, 0, 42.5, 41.7], [-87.7, -87.7, -87.7, -87.7, "x"], box)
    assert s == dict(n=5, missing=3, outside=1)           # None lat, lat 0, text lon missing; 42.5 is outside the box
    assert m23.coord_stats([], [], box) == dict(n=0, missing=0, outside=0)


def test_monthly_counts_month_edges_and_zero_fill():
    d = ["2018-12-31T23:59:59", "2019-01-01T00:00:00", "2019-01-15", None, "garbage"]
    c = m23.monthly_counts(d, ["2018-11", "2018-12", "2019-01"])
    assert c.to_dict() == {"2018-11": 0, "2018-12": 1, "2019-01": 2}
    assert m23.monthly_counts([], ["2020-01"]).to_dict() == {"2020-01": 0}


def test_dates_in_mixed_iso_forms_are_all_read():
    d = m23.to_dt(["2018-12-18", "2018-12-18T00:00:00.000", "2018-12-18T07:30:15", "not a date", None])
    assert d.notna().sum() == 3 and d.dropna().dt.normalize().nunique() == 1


def test_lag_stats():
    g = m23.lag_stats(["2020-01-01", "2020-01-03", "2020-01-10", "2020-01-05"], ["2020-01-02", None, "2020-01-08", "2020-01-15"])
    assert g["n"] == 4 and g["no_end"] == 1 and g["negative"] == 1
    assert g["median"] == 1.0                                # lags 1, -2 and 10 days; the row without an end date is not counted
    e = m23.lag_stats([], [])
    assert e["n"] == 0 and e["median"] is None and e["p90"] is None


def test_stitch_dates_switch_day_belongs_to_old_data():
    old = ["2018-12-17", "2018-12-18", "2018-12-18", "2018-12-19"]       # the 19th would be a stray row: dropped
    new = ["2018-12-18", "2018-12-19", "2019-01-02"]                     # the 18th is a legacy row: dropped
    s = m23.stitch_dates(old, new, "2018-12-18")
    assert sorted(s.dt.strftime("%m-%d")) == ["01-02", "12-17", "12-18", "12-18", "12-19"]
    assert len(m23.stitch_dates(old, new, None)) == 3                    # no old data: all new rows


def test_flag_low_months():
    base = pd.Series([100, 110, 90, 105, 95, 100, 120, 100, 20, 100, 100], index=m23.month_list("2018-01", "2018-11"))
    assert m23.flag_low_months(base, 0.25) == ["2018-09"]
    # a long outage does not drag the reference down: the flagged months are left out of the median
    outage = pd.Series([100] * 8 + [10] * 6 + [100], index=m23.month_list("2018-01", "2019-03"))
    assert m23.flag_low_months(outage, 0.25) == m23.month_list("2018-09", "2019-02")
    # fewer than 6 earlier months: nothing flagged; zero median: nothing flagged, no division by zero
    assert m23.flag_low_months(pd.Series([100, 100, 1], index=m23.month_list("2018-01", "2018-03")), 0.25) == []
    assert m23.flag_low_months(pd.Series([0] * 8, index=m23.month_list("2018-01", "2018-08")), 0.25) == []


def test_daily_overlap_and_zero_old():
    o = m23.daily_overlap(["2018-12-01", "2018-12-01", "2018-12-02", "2018-12-30"], ["2018-12-01", "2018-12-03", "2018-12-30"], pd.Timestamp("2018-12-18"))
    assert o == dict(days=1, old=2, new=1, ratio=0.5)         # only 12-01 is in both and up to the 18th
    z = m23.daily_overlap(["2018-12-05"], ["2018-12-06"], pd.Timestamp("2018-12-18"))
    assert z["days"] == 0 and z["ratio"] is None


def test_panel_stats_base_rate():
    cm = pd.DataFrame({"cell": ["a", "a", "b", "c", "a", "b"], "ym": ["2012-01", "2012-01", "2012-02", "2013-01", "2013-01", "2013-02"]})
    # a and b report in 2012-2012 (universe = {a, b}); c is outside it; the duplicate row (a, 2012-01) counts once
    t, n_uni = m23.panel_stats(cm, ["2012-01", "2012-02", "2013-01", "2013-02"], [], (2012, 2012))
    assert n_uni == 2
    r12, r13 = t.set_index("year").loc[2012], t.set_index("year").loc[2013]
    assert r12["cell_months_positive"] == 2 and r12["base_rate"] == pytest.approx(2 / (2 * 2))
    assert r13["cells_reported"] == 3 and r13["base_rate"] == pytest.approx(2 / (2 * 2))     # a and b count, c does not
    t2, _ = m23.panel_stats(cm, ["2012-01", "2012-02", "2013-01", "2013-02"], ["2012-02"], (2012, 2012))
    assert t2.set_index("year").loc[2012, "months"] == 1                       # an excluded month is left out
    t3, n3 = m23.panel_stats(cm.iloc[0:0], ["2012-01"], [], (2012, 2012))
    assert n3 == 0 and (t3["base_rate"].isna().all() or t3.empty)


# ---------------- http and download ----------------
def test_retry_then_success_and_hard_error():
    P = {"$offset": 0, "$limit": 10, "$order": ":id"}
    srv = FakeServer([{"a": 1}], fail_first=2)
    got = m23.http_get_json(srv, "u", P, sleep=NOSLEEP)
    assert got == [{"a": 1}] and len(srv.calls) == 3
    srv = FakeServer([], raise_first=1)
    assert m23.http_get_json(srv, "u", P, sleep=NOSLEEP) == []              # a time-out is retried
    with pytest.raises(m23.ApiError, match="HTTP 404"):
        m23.http_get_json(FakeServer([], error_status=404), "u", P, sleep=NOSLEEP)
    srv = FakeServer([], error_status=503)
    with pytest.raises(m23.ApiError, match="gave up"):
        m23.http_get_json(srv, "u", P, tries=3, sleep=NOSLEEP)
    assert len(srv.calls) == 3


def test_paging_reads_every_row_once_in_order():
    rows = _rows(11, id="x")
    for i, r in enumerate(rows):
        r["id"] = str(i)
    srv = FakeServer(rows)
    got = m23.fetch_rows(srv, m23.DATASETS["patched"], "w", sleep=NOSLEEP, page=4)
    assert [r["id"] for r in got] == [str(i) for i in range(11)]
    offsets = [c["$offset"] for c in srv.calls]
    assert offsets == [0, 4, 8] and all(c["$order"] == ":id" for c in srv.calls)
    assert m23.fetch_rows(FakeServer([]), m23.DATASETS["patched"], "w", sleep=NOSLEEP, page=4) == []
    assert len(m23.fetch_rows(FakeServer(_rows(8)), m23.DATASETS["patched"], "w", sleep=NOSLEEP, page=4)) == 8   # exact multiple of the page


def test_order_fallback_when_server_refuses_id():
    srv = FakeServer(_rows(5), refuse_order_id=True)
    got = m23.fetch_rows(srv, m23.DATASETS["patched"], "w", sleep=NOSLEEP, page=10)
    assert len(got) == 5
    assert srv.calls[-1]["$order"] == "request_date,latitude,longitude"


def test_frame_from_rows_fixed_columns():
    cols = ["a", "b", "c"]
    df = m23.frame_from_rows([{"a": 1}, {"b": 2, "c": 3}], cols)
    assert list(df.columns) == cols and df.shape == (2, 3) and pd.isna(df.loc[0, "b"])
    e = m23.frame_from_rows([], cols)
    assert list(e.columns) == cols and len(e) == 0


def test_download_month_saves_then_uses_cache(tmp_path):
    srv, manifest = FakeServer(_rows(7)), {}
    st, n = m23.download_month(srv, "patched", "2020-03", tmp_path, manifest, sleep=NOSLEEP, page=3)
    assert (st, n) == ("ok", 7)
    p = m23.month_path(tmp_path, "patched", "2020-03")
    assert p.exists() and not list(p.parent.glob("*.part"))
    assert pd.read_csv(p).shape[0] == 7 and list(pd.read_csv(p).columns) == m23.DATASETS["patched"]["columns"]
    assert m23.load_manifest(tmp_path)[("patched", "2020-03")]["rows"] == 7
    n_calls = len(srv.calls)
    st2, _ = m23.download_month(srv, "patched", "2020-03", tmp_path, m23.load_manifest(tmp_path), sleep=NOSLEEP)
    assert st2 == "cached" and len(srv.calls) == n_calls                       # nothing asked of the server


def test_download_month_flags_mismatch_and_redoes_it(tmp_path):
    class Short(FakeServer):                       # says 5 rows, gives 4
        def get(self, url, params=None, headers=None, timeout=None):
            r = super().get(url, params, headers, timeout)
            if params.get("$select") == "count(*)":
                return Resp(200, [{"count": "5"}])
            return r
    manifest = {}
    st, n = m23.download_month(Short(_rows(4)), "patched", "2020-04", tmp_path, manifest, sleep=NOSLEEP)
    assert st == "MISMATCH" and n == 4
    good = FakeServer(_rows(5))
    st2, n2 = m23.download_month(good, "patched", "2020-04", tmp_path, manifest, sleep=NOSLEEP)
    assert (st2, n2) == ("ok", 5)                  # a mismatched month is fetched again, not trusted as cached


def test_read_months_reports_missing_and_changed_files(tmp_path):
    manifest = {}
    for m, n in (("2020-03", 3), ("2020-04", 2)):
        m23.download_month(FakeServer(_rows(n)), "patched", m, tmp_path, manifest, sleep=NOSLEEP)
    df, bad = m23.read_months(tmp_path, "patched", ["2020-03", "2020-04", "2020-05"], manifest)
    assert len(df) == 5 and bad == ["2020-05 missing"]
    p = m23.month_path(tmp_path, "patched", "2020-04")
    pd.read_csv(p, dtype=str).iloc[:1].to_csv(p, index=False, compression="gzip")           # file lost a row
    _, bad2 = m23.read_months(tmp_path, "patched", ["2020-03", "2020-04"], manifest)
    assert len(bad2) == 1 and bad2[0].startswith("2020-04 file 1 manifest 2 server 2")


def test_outside_range_counts_queries_both_ends():
    srv = FakeServer([{"x": 1}] * 3)
    r = m23.outside_range_counts(srv, "311_new", sleep=NOSLEEP)
    assert r == dict(before=3, after=3)
    w = [c["$where"] for c in srv.calls]
    assert all(x.startswith("sr_short_code='PHF' AND created_date") for x in w)
    assert "< '2018-07-01T00:00:00'" in w[0] and ">= '2026-12-01T00:00:00'" in w[1]


# ---------------- end to end on made-up data ----------------
def _fake_raw(rng, jan_drop=True, missing_coord_share=0.0):
    """Saved-file style tables (all text) for a small calendar: old 311 to 2018-12-18, new 311 from the 19th with a
    thin January 2019, patched from March 2018."""
    def coords(n):
        lat = 41.80 + rng.integers(0, 6, n) * 0.01
        lon = -87.70 + rng.integers(0, 6, n) * 0.01
        la = [f"{x:.5f}" for x in lat]
        lo = [f"{x:.5f}" for x in lon]
        k = int(missing_coord_share * n)
        for i in range(k):
            la[i], lo[i] = "", ""
        return la, lo

    old_rows, new_rows, pat_rows = [], [], []
    for mth in m23.month_list("2018-01", "2018-12"):
        last = 18 if mth == "2018-12" else 28
        for i in range(60):
            d = f"{mth}-{1 + i % last:02d}T00:00:00.000"
            old_rows.append(dict(service_request_number=f"O{mth}-{i}", creation_date=d, status=["Completed", "Open", "Completed - Dup"][i % 3],
                                 ward="1", community_area="1"))
    la, lo = coords(len(old_rows))
    old = pd.DataFrame(old_rows).assign(latitude=la, longitude=lo)
    for mth in m23.month_list("2018-12", "2019-06"):
        n = 8 if (mth == "2019-01" and jan_drop) else 60
        first_day = 19 if mth == "2018-12" else 1
        for i in range(n):
            d = f"{mth}-{first_day + i % 9:02d}T08:00:00.000"
            new_rows.append(dict(sr_number=f"N{mth}-{i}", created_date=d, closed_date=f"{mth}-{first_day + i % 9:02d}T20:00:00.000",
                                 status=["Completed", "Open", "Canceled"][i % 3], origin="Phone", duplicate=["false", "false", "true"][i % 3],
                                 legacy_record="false", ward="1", community_area="1"))
    la, lo = coords(len(new_rows))
    new = pd.DataFrame(new_rows).assign(latitude=la, longitude=lo)
    for mth in m23.month_list("2018-03", "2019-06"):
        for i in range(10):
            pat_rows.append(dict(request_date=f"{mth}-{1 + i}T09:00:00.000", completion_date=f"{mth}-{2 + i}T09:00:00.000",
                                 number_of_potholes_filled_on_block="2"))
    la, lo = coords(len(pat_rows))
    pat = pd.DataFrame(pat_rows).assign(latitude=la, longitude=lo)
    return {"311_old": old.reindex(columns=m23.DATASETS["311_old"]["columns"]),
            "311_new": new.reindex(columns=m23.DATASETS["311_new"]["columns"]),
            "patched": pat.reindex(columns=m23.DATASETS["patched"]["columns"])}


@pytest.fixture
def small_calendar(monkeypatch):
    monkeypatch.setattr(C, "CHICAGO_MONTHS", {"311_old": ("2018-01", "2018-12"), "311_new": ("2018-07", "2019-06"), "patched": ("2018-03", "2019-06")})
    monkeypatch.setattr(C, "CHICAGO_UNIVERSE_YEARS", (2018, 2018))
    monkeypatch.setattr(C, "CHICAGO_PANEL_FIRST_MONTH", "2018-01")
    monkeypatch.setattr(C, "CHICAGO_GAP_MONTHS", ("2018-12", "2019-01"))


def test_analyse_flags_the_thin_month_and_passes(small_calendar, capsys):
    raw = _fake_raw(np.random.default_rng(0))
    checks = m23.Checks()
    S, tab, stat, cells = m23.analyse(raw, {}, {n: dict(before=0, after=0) for n in raw}, checks)
    assert checks.problems == []
    assert S["switch_day"] == "2018-12-18"
    assert S["low_months"] == ["2019-01"]
    # stitched month counts: old non-duplicate rows to the 18th, then new non-duplicate, not canceled rows
    assert tab.loc["2018-06", "stitched_311"] == tab.loc["2018-06", "old_nondup"] == 40
    assert tab.loc["2019-02", "stitched_311"] == tab.loc["2019-02", "new_nondup_not_canceled"] == 40
    assert tab.loc["2018-12", "old_all"] == 60 and tab.loc["2018-12", "new_all"] == 60
    assert S["datasets"]["311_new"]["legacy_records"] == 0 and S["datasets"]["311_new"]["legacy_by_month"] == {}
    assert S["datasets"]["311_new"]["canceled"] == int((raw["311_new"]["status"] == "Canceled").sum())
    assert S["datasets"]["311_old"]["duplicates_flagged"] == int(raw["311_old"]["status"].str.endswith("Dup").sum())
    assert S["cells"]["universe_cells"] > 0 and 2018 in set(cells["year"]) and 2019 in set(cells["year"])
    assert S["cells"]["months_left_out"] == ["2018-12", "2019-01"]
    assert S["gap_months"]["2019-01"] == int(tab.loc["2019-01", "stitched_311"])
    assert 2018 in set(cells["year"]) and cells.set_index("year").loc[2018, "months"] == 11
    assert tab["patched_potholes_filled"].loc["2018-03"] == 20
    lines = m23.format_summary(S, tab, cells)
    assert lines[0].startswith("SUMMARY (23)") and any("LOW" in x for x in lines) and any("months flagged low" in x for x in lines)
    assert not stat.empty and set(stat.columns) == {"dataset", "status", "rows"}


def test_legacy_records_are_counted_by_month(small_calendar):
    raw = _fake_raw(np.random.default_rng(4))
    raw["311_new"].loc[[0, 1, 70], "legacy_record"] = "true"
    S, *_ = m23.analyse(raw, {}, {}, m23.Checks())
    d = S["datasets"]["311_new"]
    assert d["legacy_records"] == 3 and sum(d["legacy_by_month"].values()) == 3


def test_analyse_problem_lines(small_calendar):
    raw = _fake_raw(np.random.default_rng(1), missing_coord_share=0.5)
    checks = m23.Checks()
    S, *_ = m23.analyse(raw, {"patched": ["2018-05 missing"]}, {"311_old": dict(before=0, after=4)}, checks)
    text = " | ".join(checks.problems)
    assert "patched: all" in text and "rows without coordinates" in text and "311_old: 4 rows dated after" in text
    raw2 = _fake_raw(np.random.default_rng(2))
    raw2["311_new"].loc[0, "status"] = "Weird"
    c2 = m23.Checks()
    m23.analyse(raw2, {}, {}, c2)
    assert any("status values" in p and "Weird" in p for p in c2.problems)


def test_empty_months_before_the_panel_start_are_not_problems(small_calendar, monkeypatch):
    # data that really starts later than the first downloaded month (like the old 311 file in 2009 and 2010)
    monkeypatch.setattr(C, "CHICAGO_MONTHS", {"311_old": ("2017-10", "2018-12"), "311_new": ("2018-07", "2019-06"), "patched": ("2018-03", "2019-06")})
    raw = _fake_raw(np.random.default_rng(6))
    c = m23.Checks()
    m23.analyse(raw, {}, {}, c)
    assert not any("empty months" in p for p in c.problems)          # 2017-10 to 2017-12 are empty but before 2018-01
    monkeypatch.setattr(C, "CHICAGO_PANEL_FIRST_MONTH", "2017-10")
    c2 = m23.Checks()
    m23.analyse(raw, {}, {}, c2)
    assert any("empty months" in p and "2017-10" in p for p in c2.problems)


def test_analyse_empty_month_is_a_problem(small_calendar):
    raw = _fake_raw(np.random.default_rng(3))
    raw["311_old"] = raw["311_old"][~raw["311_old"]["creation_date"].str.startswith("2018-05")]
    c = m23.Checks()
    m23.analyse(raw, {}, {}, c)
    assert any("empty months" in p and "2018-05" in p for p in c.problems)


def test_config_values_for_phase5():
    assert C.CHICAGO_IDS == {"patched": "wqdh-9gek", "311_old": "7as2-ds3y", "311_new": "v6vf-nfxy"}
    for n, (a, b) in C.CHICAGO_MONTHS.items():
        assert pd.Period(a, "M") <= pd.Period(b, "M"), n
    assert C.CHICAGO_BOX[0] < C.CHICAGO_BOX[1] and C.CHICAGO_BOX[2] < C.CHICAGO_BOX[3]
    assert 0 < C.CHICAGO_LOW_MONTH_RATIO < 1 and C.H3_RESOLUTION == 9
    assert C.CHICAGO_PANEL_FIRST_MONTH >= C.CHICAGO_MONTHS["311_old"][0] and C.CHICAGO_GAP_MONTHS == ("2018-12", "2019-01")
    assert set(m23.DATASETS) == set(C.CHICAGO_IDS) == set(C.CHICAGO_MONTHS)


def test_saved_outputs_when_present():
    p = C.RESULTS / "phase5_23_chicago" / "monthly_counts_23.csv"
    if not p.exists():
        pytest.skip("run script 23 first")
    t = pd.read_csv(p, index_col="month")
    panel = t.loc[C.CHICAGO_PANEL_FIRST_MONTH:]          # 2009 and 2010 are almost empty in the old file, by design not tested
    assert len(panel) > 0 and panel["stitched_311"].min() > 0
    assert (t["low_month_flag"].isin([0, 1])).all()

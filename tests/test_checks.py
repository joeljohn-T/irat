import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from irat import checks as K
from irat import config as C
from irat import dash as D
from irat import schedule as S

HAVE = (C.CHK_RESULTS / K.SUMMARY).exists() and not D.missing_files()
need_run = pytest.mark.skipif(not HAVE, reason="run scripts/51_claim_checks.py first")


def rows():
    base = [("C0", 1, 10, 2, 4, 1), ("F0", 1, 10, 6, 4, 3), ("F3", 1, 10, 7, 4, 4), ("C0", 2, 10, 1, 2, 0), ("F0", 2, 10, 5, 2, 2), ("F3", 2, 10, 5, 2, 2)]
    return pd.DataFrame(base, columns=["mode", "ward_no", "potholes", "known", "potholes_on_route", "known_on_route"])


def test_seen_counts_by_hand():
    s = K.seen_counts(rows())
    assert s["potholes"] == 20 and s["on_route"] == 6 / 20 and s["area_flagged"] == 11 / 20
    assert s["bus_seen"] == 5 / 20 and s["complaints"] == 3 / 20 and s["both"] == (6 + 2) / 20


def test_seen_counts_refuse_different_potholes():
    r = rows()
    r.loc[0, "potholes"] = 11
    with pytest.raises(ValueError):
        K.seen_counts(r)


def test_shares_have_no_division_by_zero():
    assert np.isnan(K.share(1, 0))
    r = rows()
    r.loc[r["ward_no"] == 2, "potholes"] = 0
    assert K.ward_shares(r, "F0", "known").index.tolist() == [1]


def test_tie_order_changes_the_ranked_list_by_hand():
    score, cost, ids = np.array([5, 5, 5]), np.array([10, 4, 6]), np.array([1, 2, 3])
    assert S.ranked_list(score, cost, ids, 10, 3).tolist() == [True, False, False]
    assert K.ranked_cheapest_first(score, cost, ids, 10, 3).tolist() == [False, True, True]
    g = K.tie_gains(score, cost, ids, 10, 3, 10)
    assert g == dict(file_order=1.0, cheapest_first=0.0, different_scores=1)
    with pytest.raises(ValueError):
        K.tie_gains(score, cost, ids, 1, 3, 10)


def test_gap_change_finds_a_planted_gap():
    n = 60
    trait = pd.Series(np.linspace(0, 1, n), index=range(n))
    r = []
    for w in range(n):
        r += [("C0", w, 1000, 900 - 10 * w, 500, 100), ("F0", w, 1000, 500 + (w * 37) % 11, 500, 100 + 5 * w), ("F3", w, 1000, 500, 500, 100)]
    g = K.gap_change(pd.DataFrame(r, columns=["mode", "ward_no", "potholes", "known", "potholes_on_route", "known_on_route"]), trait, "known_on_route")
    assert g["complaints"] == pytest.approx(-1) and g["bus"] == pytest.approx(1) and g["change"] == pytest.approx(2) and g["lo"] > 0 and g["same_wards"] == pytest.approx(-1)


def test_block_interval_skips_blanks_and_finds_a_clear_link():
    x = np.arange(40.0)
    y = x.copy()
    y[3] = np.nan
    lo, hi, p = K.block_interval(x, y, np.repeat(np.arange(8), 5), 200, 1)
    assert lo == pytest.approx(1) and hi == pytest.approx(1) and p < 0.05


@need_run
def test_claims_on_the_pages_hold_in_the_saved_checks():
    s = D.read_json(K.SUMMARY, C.CHK_RESULTS)
    assert s["problems"] == []
    for f in s["fairness"].values():
        assert f["seen"]["bus_seen"] <= f["seen"]["on_route"] < f["seen"]["area_flagged"] and f["gap_seen"]["same_lo"] < 0 < f["gap_seen"]["same_hi"]
    late = str(C.CHK_CLOSE_DAYS[1])
    assert all(v["0"] < C.FAIR_FIX_FA_GUARD < v[late] for v in s["closing"].values())
    assert s["repair_plan"]["central"]["cheapest_first"] > 0.2 and s["repair_plan"]["certainty_left_out"]["cheapest_first"] < 0.2
    clear = {m: all(r["clear"] for r in v) for m, v in s["blocks"].items()}
    assert [m for m, ok in clear.items() if ok] == ["underreport_ratio"]
    one = D.read_json("summary_50.json", C.CMP_RESULTS)
    assert one["old_share"] < s["improved_old_map"]["share"] < one["new_share"]


@pytest.mark.skipif(bool(D.missing_files()), reason="the dashboard bundle is not built")
@pytest.mark.parametrize("ready", [True, False])
@pytest.mark.parametrize("page", ["overview", "compare", "decide", "fairness"])
def test_pages_open_with_and_without_the_checks(page, ready, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    if ready and not HAVE:
        pytest.skip("run scripts/51_claim_checks.py first")
    if not ready:
        monkeypatch.setattr(C, "CHK_RESULTS", tmp_path / "none")
    at = AppTest.from_file(str(ROOT / "app" / "views" / f"{page}.py"), default_timeout=90).run()
    assert not at.exception
    text = " ".join(re.sub("<[^>]+>", " ", m.value) for m in at.markdown if "<style>" not in m.value)
    assert not re.findall(r"\b(?:nan|None|C0|F[0-4]|B[0-3]|P[12]|T[12]|CP-SAT)\b", text)
    if page == "decide":
        assert ("51_claim_checks.py" in text) is (not ready)
    if page == "fairness":
        assert "51_claim_checks.py" not in text

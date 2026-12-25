import ast
import io
import json
import sys
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import fairness_run as FR
from irat import fairness_spots as A
from irat import sim_recheck as RC
from irat import spots as K
from irat import spots_fast as X

KNOWN38, CITY38 = C.FAIR_DIR / "known_38.csv.gz", C.RESULTS / "phase7_38_tune" / "city_38.csv"


def random_world(seed, days=80, n=300, ncell=40):
    rng = np.random.default_rng(seed)
    odds = np.clip(np.cumsum(rng.normal(0, 1, (days, n)), axis=0), -4, 4)
    return (np.round(odds * 2) / 2).astype(np.float32), rng.random((days, n)) < 0.3, rng.integers(0, ncell, n), ncell


@pytest.mark.parametrize("theta", [0.05, 0.5, 0.95])
@pytest.mark.parametrize("per_day,error", [(0, 0.0), (1, 0.0), (7, 0.1), (60, 0.1), (400, 0.3)])
def test_confirmed_spots_equal_the_slow_checks(theta, per_day, error):
    for seed in (1, 2):
        odds, hole, cell, ncell = random_world(seed)
        _, slow, log = K.run_checks(odds, theta, hole, per_day, error, seed, reopen=9, recheck=4)
        c = X.Candidates(odds, X.map_level(0.05), hole, cell, ncell)
        fast, asked = A.confirmed_spots(c, X.map_level(theta), per_day, error, seed, reopen=9, recheck=4)
        assert np.array_equal(fast, slow) and asked.sum() == log["checks_done"]


def test_a_spot_counts_only_while_the_pothole_stands():
    flags = np.zeros((10, 3), bool)
    flags[4, 0] = flags[9, 2] = True
    spot = [0, 0, 0, 0, 1, 2, -1]
    appear, repair = [4, 5, 0, 0, 0, 3, 0], [6, 9, 4, 5, 10, 400, 10]
    assert A.spot_known(flags, spot, appear, repair).tolist() == [True, False, False, True, False, True, False]


def test_a_ticket_closes_on_the_repair_day_or_later():
    day = lambda late: np.flatnonzero(A.tickets(np.array([2, -1]), np.array([5, 7]), np.array([0, 1]), 12, 2, late)[:, 0]).tolist()
    assert day(0) == [2, 3, 4] and day(3) == [2, 3, 4, 5, 6, 7] and day(100) == list(range(2, 12))
    assert not A.tickets(np.array([-1]), np.array([5]), np.array([0]), 12, 1, 14).any()
    with pytest.raises(ValueError):
        A.tickets(np.array([1]), np.array([2]), np.array([0]), 5, 1, -1)


def test_a_complaint_makes_its_own_pothole_known():
    appear, repair, cell, cday = np.array([1, 3]), np.array([6, 9]), np.array([0, 1]), np.array([4, -1])
    known, delay = RC.known_delay(A.tickets(cday, repair, cell, 12, 2, 0), appear, repair, cell)
    assert known.tolist() == [True, False] and delay.tolist() == [3, -1]


def test_ward_rows_add_up():
    rng = np.random.default_rng(1)
    n, order = 500, np.array([3, 5, 9, 11])
    ward, on = rng.integers(0, 3, n), rng.random(n) < 0.3
    known = rng.random(n) < 0.5
    head = dict(placement="P2", seed=1, share=0.5, method="M3", mode="F0")
    counts = dict(known=known, known_strict=known & on, known_spot=known & on)
    w, c = A.rows_of(head, order, ward, on, counts, np.where(known, 2, -1), np.zeros(4, int), dict(fa_cell_days=0))
    assert w["potholes"].sum() == n == c["potholes"] and w["known"].sum() == known.sum() == c["known"] and w["known_strict"].sum() == c["known_strict"]
    last = w.set_index("ward_no").loc[11]
    assert last["potholes"] == 0 and np.isnan(last["delay_median"])


@pytest.mark.skipif(not (KNOWN38.exists() and CITY38.exists()), reason="needs script 38's files")
@pytest.mark.parametrize("placement", C.FAIR_PLACEMENTS)
def test_the_analysis_equals_script_39(placement):
    wards, city = pd.read_csv(KNOWN38), pd.read_csv(CITY38)
    wards, city = wards[wards["placement"] == placement], city[city["placement"] == placement]
    tab = pd.read_csv(A.WARDS).sort_values("ward_no")
    trait = np.random.default_rng(3).permutation(tab[C.FAIR_PRIMARY_TRAIT].to_numpy())
    group = A.bottom_group(tab)
    old = FR.analyse_placement(wards, city, tab["ward_no"].to_numpy(), trait, group)
    new = A.analyse(wards, city, tab["ward_no"].to_numpy(), trait, group, fixes=("F3", "F1"))
    for part in ("c0", "f0", "diff"):
        assert new["t1"][part] == pytest.approx({k: v for k, v in old["t1"][part].items() if k != "label"})
    assert new["t1"]["verdict"] == old["t1"]["verdict"] and new["t1"]["holm_p"] == pytest.approx(old["t1"]["holm_p"])
    assert new["t2"] == old["t2"]
    for m in ("F3", "F1"):
        a, b = new["fixes"][m], old["fixes"][m]
        assert a["verdict"] == b["verdict"] and a["fa_change"] == pytest.approx(b["fa_change"]) and a["coverage"] == pytest.approx(b["coverage"])


def test_potholes_must_agree_between_modes():
    rows = pd.DataFrame([dict(mode=m, ward_no=1, potholes=p, known=0) for m, p in (("C0", 3), ("F0", 4))])
    with pytest.raises(ValueError):
        A.totals(rows, [1], "known")


def test_both_closings():
    assert A.both_closings(["HELPS", "HELPS"]) == "HELPS" and A.both_closings(["HELPS", "HARMS"]) == "HARMS"
    assert A.both_closings(["NO HELP", "HELPS"]) == "NO HELP" and A.both_closings([]) == "UNDEFINED" == A.both_closings(["HELPS", "UNDEFINED"])


def test_checks_link_skips_wards_without_roads():
    n = 40
    tab = pd.DataFrame(dict(ward_no=range(n), road_km=[0.0] + [2.0] * (n - 1), sc_st_share=np.linspace(0, 1, n)))
    rows = pd.DataFrame(dict(mode="F0", ward_no=range(n), checks=np.arange(n) * 10.0))
    r = A.checks_link(rows, tab, "road_km")
    assert r["wards"] == n - 1 and r["est"] == pytest.approx(1.0) and r["per_km_year"] == pytest.approx(rows["checks"][1:].sum() / (2.0 * (n - 1)))


def test_seeds_are_new_and_kept_apart():
    assert len(A.TEST_SEEDS) == 20 and not set(A.TEST_SEEDS) & (set(A.SPENT) | set(C.SIM_SEEDS_TUNE)) and set(K.TEST_SEEDS) <= set(A.SPENT)
    A.check_seeds(C.SIM_SEEDS_TUNE, "trial")
    A.check_seeds(A.TEST_SEEDS, "test")
    for seeds, stage in (([301], "trial"), ([1], "test"), ([261], "test"), ([101], "trial"), ([], "test"), ([1], "tune")):
        with pytest.raises(ValueError):
            A.check_seeds(seeds, stage)


def test_settings_come_from_the_lock_of_script_63():
    lock = json.loads(A.LOCK63.read_text(encoding="utf-8"))
    got = A.settings_from(lock)
    assert got == {m: lock["settings"]["fixed50"][f"{m}|200|0.1"]["param"] for m in ("M3", "S2")}
    lock["settings"]["fixed50"]["M3|200|0.1"]["param"] = None
    with pytest.raises(ValueError):
        A.settings_from(lock)


def test_no_comments_or_docstrings():
    for name in ("irat/fairness_spots.py", "scripts/64_fairness_rerun.py", "tests/test_fairness_spots.py"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert not [t for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type == tokenize.COMMENT]
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)):
                assert ast.get_docstring(node) is None

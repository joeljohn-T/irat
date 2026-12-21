import ast
import importlib.util
import io
import json
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from irat import config as C
from irat import fairness_run as FR

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "39_fairness_test.py"
spec = importlib.util.spec_from_file_location("test39", SCRIPT)
t39 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t39)
NEEDED = [C.PROCESSED / "osm" / "road_pieces.csv.gz", C.PROCESSED / "sim" / "jitter_res9_sd5.csv.gz", C.FAIR_DIR / "wards_35.csv",
          C.FAIR_DIR / "hazard_37.csv", Path(C.FIX_MY_STREET), C.RESULTS / "phase4_21_map" / "summary_21.json"]
HAVE_DATA = all(p.exists() for p in NEEDED)


def build(probs, fa, flagged=None, copy=None, n_seeds=3, per=300, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    n = len(probs["C0"])
    ids = np.arange(1, n + 1)
    copy = copy or {}
    wards, cities = [], []
    for seed in range(1, n_seeds + 1):
        drawn = {}
        for mode in C.FAIR_MODES:
            if mode in copy:
                drawn[mode] = drawn[copy[mode]]
            else:
                drawn[mode] = rng.binomial(per, np.clip(probs[mode], 0, 1))
            wards.append(pd.DataFrame(dict(placement="P2", seed=seed, mode=mode, ward_no=ids, potholes=per, known=drawn[mode],
                                           potholes_on_route=per, known_on_route=drawn[mode], delay_median=1.0)))
            cities.append(dict(placement="P2", seed=seed, mode=mode, potholes=per * n, known=int(drawn[mode].sum()), known_new=0, potholes_new=0,
                               fa_cell_days=0 if mode == "C0" else fa[mode], flagged_cell_days=0 if mode == "C0" else (flagged or {}).get(mode, 10000),
                               visits=0, delay_median=1.0))
    return pd.concat(wards, ignore_index=True), pd.DataFrame(cities), ids


def synthetic(gap_in_f0=False):
    rng = np.random.default_rng(5)
    n = 120
    x = rng.uniform(0.02, 0.5, n)
    e0 = rng.normal(0, 0.05, n)
    f0 = 0.5 + e0 - (0.3 * x if gap_in_f0 else 0.0)
    probs = {"C0": 0.30 - 0.4 * x, "F0": f0, "F1": f0 + 0.10 + (0.3 * x if gap_in_f0 else 0.0), "F2": f0, "F3": f0 + 0.10, "F4": f0 - 0.03}
    fa = {"F0": 1000, "F1": 3000, "F2": 1000, "F3": 1050, "F4": 1000}
    if gap_in_f0:
        fa["F1"] = 1050
    w, c, ids = build(probs, fa, copy={"F2": "F0"})
    return w, c, ids, x, list(range(1, 41))


def test_choose_seeds_trial_is_tuning_seed_one_and_test_run_is_test_seeds_only():
    assert FR.choose_seeds(True) == [1]
    assert FR.choose_seeds(False) == list(range(101, 121))
    assert set(C.SIM_SEEDS_TEST).isdisjoint(C.SIM_SEEDS_TUNE) and set(FR.choose_seeds(True)) <= set(C.SIM_SEEDS_TUNE)


def test_orientation_sign_negative_means_disadvantaged_worse():
    assert FR.orientation("sc_st_share") == 1.0 and FR.orientation("literate_share") == -1.0
    with pytest.raises(ValueError):
        FR.orientation("density_per_km2")


def test_bottom_wards_size_ties_and_errors():
    ids = np.arange(1, 199)
    vals = np.arange(198, 0, -1) / 198.0
    got = FR.bottom_wards(ids, vals, 5)
    assert len(got) == 40 and got == list(range(159, 199))
    tied = FR.bottom_wards(np.array([5, 3, 9, 1, 7]), np.array([0.5, 0.5, 0.5, 0.5, 0.9]), 5)
    assert tied == [1]
    assert FR.bottom_wards(np.array([5, 3, 9, 1, 7]), np.array([0.5, 0.5, 0.5, 0.5, 0.9]), 2) == [1, 3, 5]
    with pytest.raises(ValueError):
        FR.bottom_wards(ids[:5], np.array([1, 2, np.nan, 4, 5.0]), 5)
    with pytest.raises(ValueError):
        FR.bottom_wards(np.array([1, 1, 2]), np.array([1.0, 2, 3]), 5)


def test_known_share_is_blank_not_zero_for_a_ward_without_potholes():
    s = FR.known_share([10, 0, 4], [5, 0, 4])
    assert s[0] == 0.5 and np.isnan(s[1]) and s[2] == 1.0
    assert np.isnan(FR.pooled_share([0, 0], [0, 0])) and FR.pooled_share([10, 30], [5, 5]) == 0.25


def test_group_share_boots_pooled_and_blank_when_a_resample_has_no_potholes():
    pot = np.array([10.0, 0.0, 30.0])
    kn = np.array([5.0, 0.0, 5.0])
    idx = np.array([[0, 2, 2], [1, 1, 1], [0, 1, 0]])
    got = FR.group_share_boots(pot, kn, idx)
    assert got[0] == pytest.approx(15 / 70) and np.isnan(got[1]) and got[2] == 0.5


def test_paired_difference_is_elementwise_and_zero_for_equal_runs():
    a = np.array([0.1, 0.2, 0.3, 0.4])
    b = np.array([0.2, 0.3, 0.5, 0.4])
    d = FR.paired(0.25, a, 0.35, b, 0.95)
    assert d["est"] == pytest.approx(0.10) and d["lo"] >= 0.0 and d["hi"] <= 0.2 + 1e-12
    z = FR.paired(0.3, a, 0.3, a, 0.95)
    assert z["lo"] == 0.0 and z["hi"] == 0.0


def test_demographic_verdict_every_branch():
    gap, none, rev = (-0.4, -0.1), (-0.2, 0.2), (0.1, 0.4)
    toward, same, against = (0.1, 0.5), (-0.2, 0.3), (-0.5, -0.1)
    assert FR.demographic_verdict(gap, none, toward) == "FIXES"
    assert FR.demographic_verdict(gap, rev, toward) == "FIXES"
    assert FR.demographic_verdict(gap, gap, toward) == "REDUCES"
    assert FR.demographic_verdict(gap, gap, same) == "REPEATS"
    assert FR.demographic_verdict(gap, gap, against) == "WORSENS"
    assert FR.demographic_verdict(none, gap, same) == "NEW GAP"
    assert FR.demographic_verdict(none, gap, against) == "NEW GAP"
    assert FR.demographic_verdict(none, none, same) == "NO GAP FOUND"
    assert FR.demographic_verdict(rev, none, same) == "NO GAP FOUND"
    assert FR.demographic_verdict(gap, none, same) == "INCONCLUSIVE"
    assert FR.demographic_verdict(gap, none, against) == "INCONCLUSIVE"
    assert FR.demographic_verdict(gap, (np.nan, np.nan), toward) == "UNDEFINED"


def test_overlap_verdict_three_branches_and_undefined():
    assert FR.overlap_verdict(0.1, 0.5) == "SAME BLIND SPOTS" and FR.overlap_verdict(-0.5, -0.1) == "DIFFERENT BLIND SPOTS"
    assert FR.overlap_verdict(-0.1, 0.5) == "UNRELATED" and FR.overlap_verdict(0.0, 0.5) == "UNRELATED" and FR.overlap_verdict(np.nan, 0.5) == "UNDEFINED"


def test_fix_verdict_branches_and_exact_guard_boundaries():
    better, none, worse = (0.02, 0.1), (-0.02, 0.1), (-0.1, -0.02)
    assert FR.fix_verdict([better], 0.05, 0.02, 0.01, 0.10) == ("HELPS", [])
    assert FR.fix_verdict([none], 0.05, 0.02, 0.01, 0.10) == ("NO HELP", [])
    assert FR.fix_verdict([worse], 0.05, 0.02, 0.01, 0.10) == ("HARMS", ["target worse"])
    assert FR.fix_verdict([better], 0.05, 0.25, 0.01, 0.10) == ("HARMS", ["false alarm cell-days"])
    assert FR.fix_verdict([better], -0.02, 0.0, 0.01, 0.10) == ("HARMS", ["city known share"])
    assert FR.fix_verdict([none], 0.0, 0.5, 0.01, 0.10)[0] == "HARMS"
    assert FR.fix_verdict([better], -0.01, 0.10, 0.01, 0.10)[0] == "HELPS"
    assert FR.fix_verdict([better], -0.0101, 0.10, 0.01, 0.10)[0] == "HARMS"
    assert FR.fix_verdict([better], 0.0, 0.1001, 0.01, 0.10)[0] == "HARMS"
    assert FR.fix_verdict([better, none], 0.0, 0.0, 0.01, 0.10)[0] == "NO HELP"
    assert FR.fix_verdict([better, worse], 0.0, 0.0, 0.01, 0.10)[0] == "HARMS"
    assert FR.fix_verdict([better, better], 0.0, 0.0, 0.01, 0.10)[0] == "HELPS"
    assert FR.fix_verdict([(np.nan, 0.1)], 0.0, 0.0, 0.01, 0.10)[0] == "UNDEFINED"
    with pytest.raises(ValueError):
        FR.fix_verdict([], 0.0, 0.0, 0.01, 0.10)


def test_relative_change_guards_a_zero_base():
    assert FR.relative_change(110, 100) == pytest.approx(0.10) and FR.relative_change(0, 0) == 0.0 and np.isinf(FR.relative_change(5, 0))


def test_firm_needs_both_placements_to_agree():
    assert FR.firm({"P2": "HELPS", "P1": "HELPS"}) == "FIRM HELPS"
    assert FR.firm({"P2": "HELPS", "P1": "HARMS"}) == "PLACEMENT-DEPENDENT"
    assert FR.firm({"P2": "UNDEFINED", "P1": "UNDEFINED"}) == "UNDEFINED"


def test_precision_and_false_alarms_per_extra_known_pothole():
    assert FR.precision(25, 100) == 0.75 and np.isnan(FR.precision(0, 0))
    assert FR.fa_per_extra_known(300, 100, 1100, 1000) == 2.0
    assert np.isnan(FR.fa_per_extra_known(300, 100, 1000, 1000)) and np.isnan(FR.fa_per_extra_known(300, 100, 900, 1000))


def test_analyse_placement_complaint_gap_fixed_blind_spots_unrelated_and_fix_verdicts():
    w, c, ids, x, group = synthetic()
    r = FR.analyse_placement(w, c, ids, x, group)
    assert r["t1"]["c0"]["hi"] < 0 and r["t1"]["f0"]["lo"] < 0 < r["t1"]["f0"]["hi"] and r["t1"]["diff"]["lo"] > 0
    assert r["t1"]["verdict"] == "FIXES" and r["t2"]["verdict"] == "UNRELATED" and not r["f0_gap"]
    assert 0 < r["t1"]["holm_p"] <= 1 and r["t1"]["holm_p"] >= r["t1"]["diff"]["p"] and r["t2"]["holm_p"] >= r["t2"]["p"]
    v = {m: f["verdict"] for m, f in r["fixes"].items()}
    assert v == {"F1": "HARMS", "F2": "NO HELP", "F3": "HELPS", "F4": "HARMS"}
    assert r["fixes"]["F1"]["why"] == ["false alarm cell-days"] and "city known share" in r["fixes"]["F4"]["why"]
    assert r["fixes"]["F2"]["coverage"]["lo"] == 0.0 and r["fixes"]["F2"]["coverage"]["hi"] == 0.0
    assert all(f["rho"] is None for f in r["fixes"].values())
    assert r["fixes"]["F1"]["fa_change"] == pytest.approx(2.0) and r["fixes"]["F3"]["fa_change"] == pytest.approx(0.05)
    assert r["n_wards"] == 120 and r["n_no_potholes"] == 0 and r["n_group"] == 40


def test_analyse_placement_adds_the_rho_target_only_when_f0_has_a_gap():
    w, c, ids, x, group = synthetic(gap_in_f0=True)
    r = FR.analyse_placement(w, c, ids, x, group)
    assert r["f0_gap"] and r["t1"]["f0"]["hi"] < 0
    assert all(f["rho"] is not None for f in r["fixes"].values())
    assert r["fixes"]["F1"]["rho"]["lo"] > 0 and r["fixes"]["F1"]["verdict"] == "HELPS"
    assert r["fixes"]["F3"]["coverage"]["lo"] > 0 and r["fixes"]["F3"]["rho"]["lo"] <= 0 and r["fixes"]["F3"]["verdict"] == "NO HELP"
    assert r["t1"]["verdict"] in ("REDUCES", "REPEATS")


def test_analyse_placement_identical_modes_give_zero_differences_and_leaves_out_empty_wards():
    n = 60
    rng = np.random.default_rng(3)
    x = rng.uniform(0.0, 1.0, n)
    p = 0.3 + 0.1 * rng.uniform(size=n)
    probs = {m: p for m in C.FAIR_MODES}
    w, c, ids = build(probs, {m: 100 for m in C.FAIR_MODES if m != "C0"}, copy={m: "C0" for m in C.FAIR_MODES if m != "C0"})
    w.loc[w["ward_no"] == 7, ["potholes", "known"]] = 0
    c["potholes"] = c["potholes"] - 300
    r = FR.analyse_placement(w, c, ids, x, list(range(1, 13)))
    assert r["t1"]["diff"]["lo"] == 0.0 and r["t1"]["diff"]["hi"] == 0.0 and r["t2"]["est"] == pytest.approx(1.0)
    assert r["n_wards"] == 59 and r["n_no_potholes"] == 1 and r["n_group"] == 11
    assert all(f["verdict"] == "NO HELP" for f in r["fixes"].values())


def test_analyse_placement_rejects_potholes_that_differ_between_modes():
    w, c, ids, x, group = synthetic()
    w.loc[(w["mode"] == "F1") & (w["ward_no"] == 3), "potholes"] = 299
    with pytest.raises(ValueError):
        FR.analyse_placement(w, c, ids, x, group)


def test_seed_files_round_trip_and_a_half_written_seed_is_not_loaded(tmp_path):
    w = pd.DataFrame({k: [1] for k in FR.SEED_WARD_COLUMNS}).assign(placement="P2", seed=101, mode="C0")
    c = pd.DataFrame({k: [1] * len(C.FAIR_MODES) for k in FR.SEED_CITY_COLUMNS}).assign(placement="P2", seed=101, mode=list(C.FAIR_MODES))
    assert FR.load_seed(tmp_path, "P2", 101) is None
    FR.save_seed(tmp_path, "P2", 101, w, c)
    got = FR.load_seed(tmp_path, "P2", 101)
    assert got is not None and len(got[0]) == 1 and list(got[1]["mode"]) == list(C.FAIR_MODES)
    assert FR.load_seed(tmp_path, "P1", 101) is None and FR.load_seed(tmp_path, "P2", 102) is None
    wf, cf = FR.seed_files(tmp_path, "P2", 102)
    w.assign(seed=102).to_csv(wf, index=False, compression="gzip")
    assert FR.load_seed(tmp_path, "P2", 102) is None
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(ValueError):
        FR.save_seed(tmp_path, "P2", 103, w.assign(seed=999), c.assign(seed=999))
        FR.load_seed(tmp_path, "P2", 103)


def test_lock_diff_finds_changed_missing_and_added_keys():
    old = dict(a=1, b=dict(x=[1, 2]), c="k")
    assert FR.lock_diff(old, dict(old)) == []
    assert FR.lock_diff(old, dict(a=1, b=dict(x=[1, 3]), c="k")) == ["b"]
    assert FR.lock_diff(old, dict(a=1, b=dict(x=[1, 2]))) == ["c"]
    assert FR.lock_diff(old, dict(old, d=0.1)) == ["d"]
    assert FR.lock_diff(dict(t=(1, 2)), dict(t=[1, 2])) == []


def test_constants_the_fix_guards_and_rules_are_the_ones_fixed_before_testing():
    assert C.FAIR_FIX_KNOWN_GUARD == 0.01 and C.FAIR_FIX_FA_GUARD == 0.10 and C.FAIR_KNOWN_RULE == "before_repair"
    assert C.FAIR_COVERAGE_MEASURE == "bus_covered_share" and C.FAIR_PLACEMENTS == ("P2", "P1") and C.FAIR_QUANTILES == 5
    assert C.FAIR_PRIMARY_TRAIT == "sc_st_share" and C.FAIR_DISADVANTAGED_HIGH[C.FAIR_PRIMARY_TRAIT] is True


def test_script_locks_before_running_any_seed_and_uses_test_seeds_only_outside_the_trial():
    src = SCRIPT.read_text()
    assert src.index("lock_path.write_text") < src.index("FR.run_seed(") and src.index("sys.exit(\"REFUSED") < src.index("FR.run_seed(")
    assert "FR.choose_seeds(trial)" in src and "--trial" in src and "SIM_SEEDS_TEST" in src
    assert '"trial_39" if trial else "test_39"' in src and '"phase7_39_trial" if trial else "phase7_39_test"' in src
    assert "for seed in C.SIM_SEEDS_TUNE" not in src and "seeds = list(C.SIM_SEEDS_TUNE)" not in src


@pytest.mark.skipif(not HAVE_DATA, reason="simulation inputs missing")
def test_lock_holds_guards_hashes_and_the_bottom_fifth_and_changes_when_a_guard_changes(monkeypatch):
    s21 = json.loads((C.RESULTS / "phase4_21_map" / "summary_21.json").read_text())
    tab = pd.read_csv(C.FAIR_DIR / "wards_35.csv").sort_values("ward_no")
    group = FR.bottom_wards(tab["ward_no"], tab[C.FAIR_COVERAGE_MEASURE], C.FAIR_QUANTILES)
    lock = t39.build_lock(False, FR.choose_seeds(False), 0.5, s21, group)
    assert lock["seeds"] == list(range(101, 121)) and lock["bottom_fifth_wards"] == group and lock["n_bottom_fifth"] == 40
    assert lock["config"]["fix_known_guard"] == 0.01 and lock["config"]["fix_fa_guard"] == 0.10
    assert set(lock["sha256"]) == {"wards_35", "hazard_37", "summary_21"} and all(len(v) == 64 for v in lock["sha256"].values())
    assert FR.lock_diff(json.loads(json.dumps(lock)), lock) == []
    monkeypatch.setattr(C, "FAIR_FIX_FA_GUARD", 0.5)
    assert FR.lock_diff(lock, t39.build_lock(False, FR.choose_seeds(False), 0.5, s21, group)) == ["config"]
    assert FR.lock_diff(lock, t39.build_lock(False, FR.choose_seeds(False), 0.6, s21, group)) == ["config", "map_threshold"]


@pytest.mark.skipif(not HAVE_DATA, reason="simulation inputs missing")
def test_run_seed_on_a_tuning_seed_gives_every_mode_and_every_ward_with_equal_potholes():
    s21 = json.loads((C.RESULTS / "phase4_21_map" / "summary_21.json").read_text())
    ctx, cfg = FR.load_world(C.FAIR_DIR / "wards_35.csv", C.FAIR_DIR / "hazard_37.csv", float(s21["chosen"]["map"]))
    w, c = FR.run_seed("P2", 1, ctx)
    assert list(c["mode"]) == list(C.FAIR_MODES) and len(w) == 198 * len(C.FAIR_MODES) and list(w.columns) == list(FR.SEED_WARD_COLUMNS)
    assert w.groupby("ward_no")["potholes"].nunique().max() == 1 and c["potholes"].nunique() == 1
    assert (w["known"] <= w["potholes"]).all() and c.loc[c["mode"] == "C0", "fa_cell_days"].iloc[0] == 0 and c.loc[c["mode"] == "F0", "fa_cell_days"].iloc[0] > 0


def test_new_files_have_no_comments_or_docstrings():
    for p in (ROOT / "irat" / "fairness_run.py", SCRIPT, Path(__file__)):
        text = p.read_text()
        assert tokenize.COMMENT not in [t.type for t in tokenize.generate_tokens(io.StringIO(text).readline)]
        assert not [n for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(n)]

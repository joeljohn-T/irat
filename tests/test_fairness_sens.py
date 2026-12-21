import ast
import importlib.util
import io
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from irat import config as C
from irat import fairness_run as FR
from irat import fairness_sens as FS

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "40_fairness_sensitivity.py"
spec = importlib.util.spec_from_file_location("sens40", SCRIPT)
s40 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s40)
NEEDED = [C.PROCESSED / "osm" / "road_pieces.csv.gz", C.PROCESSED / "sim" / "jitter_res9_sd5.csv.gz", C.FAIR_DIR / "wards_35.csv",
          C.FAIR_DIR / "hazard_37.csv", Path(C.FIX_MY_STREET), C.RESULTS / "phase4_21_map" / "summary_21.json"]
HAVE_DATA = all(p.exists() for p in NEEDED)


def test_override_sets_restores_and_restores_after_an_error():
    before = C.SIM_EQUIPPED_SHARE
    with FS.override(SIM_EQUIPPED_SHARE=0.5, SIM_FA_PER_KM=2.0):
        assert C.SIM_EQUIPPED_SHARE == 0.5 and C.SIM_FA_PER_KM == 2.0
    assert C.SIM_EQUIPPED_SHARE == before and C.SIM_FA_PER_KM == 0.52
    with pytest.raises(RuntimeError):
        with FS.override(SIM_EQUIPPED_SHARE=0.9):
            raise RuntimeError("stop")
    assert C.SIM_EQUIPPED_SHARE == before
    with pytest.raises(AttributeError):
        with FS.override(NOT_A_SETTING=1):
            pass


def test_variant_list_covers_section_10_changes_one_thing_and_never_the_central_value():
    v = {x["id"]: x for x in FS.variant_list()}
    assert len(v) == 12
    assert v["equipped_1pct"]["const"] == {"SIM_EQUIPPED_SHARE": 0.01} and v["equipped_10pct"]["const"] == {"SIM_EQUIPPED_SHARE": 0.10}
    assert v["false_alarm_0p35"]["const"] == {"SIM_FA_PER_KM": 0.35} and v["false_alarm_1p0"]["const"] == {"SIM_FA_PER_KM": 1.0}
    assert v["van_10"]["k"] == 10 and v["van_40"]["k"] == 40 and v["odds_ratio_5"]["lr"] == 5.0 and v["odds_ratio_100"]["lr"] == 100.0
    assert v["complaints_2022"]["hazard"] == "years" and v["duplicates_50"]["hazard"] == "dup"
    assert v["prediction_mean12"]["pred"] == "pred_mean12_count" and v["detection_upper"]["const"] == {"SIM_DETECT_PER_PASS": 39 / 68}
    for x in v.values():
        changes = [bool(x["const"]), x["k"] is not None, x["lr"] is not None, x["hazard"] != "central", x["pred"] != C.FAIR_PRED_COLUMN]
        assert sum(changes) == 1
    assert C.SIM_EQUIPPED_SHARE not in [x["const"].get("SIM_EQUIPPED_SHARE") for x in v.values()]
    assert C.RECHECK_CELLS_PER_DAY not in C.FAIR_VAN_SWEEP and C.COMPLAINT_LR not in C.COMPLAINT_LR_SWEEP and C.SIM_FA_PER_KM not in C.FAIR_SENS_FA
    assert C.FAIR_SENS_COMPLAINT_YEARS == (2022,) and C.FAIR_SENS_PRED_COLUMN != C.FAIR_PRED_COLUMN


def test_verdict_changes_lists_only_differences_in_shared_tests():
    c = dict(T1="FIXES", T2="UNRELATED", F1="HARMS")
    assert FS.verdict_changes(c, dict(T1="FIXES", T2="UNRELATED", F1="HARMS")) == []
    assert FS.verdict_changes(c, dict(T1="INCONCLUSIVE", T2="UNRELATED")) == [("T1", "FIXES", "INCONCLUSIVE")]
    assert FS.verdict_changes(c, dict(F9="HELPS")) == []


def synthetic(n=120, seed=7, per=300, n_seeds=3, weights_uniform=True):
    rng = np.random.default_rng(seed)
    ids = np.arange(1, n + 1)
    z = rng.uniform(1000, 50000, n)
    x = rng.uniform(0.02, 0.5, n)
    pop = np.full(n, 40000.0) if weights_uniform else rng.uniform(20000, 90000, n)
    rows = []
    p_c0 = 0.30 - 0.4 * x
    p_f0 = 0.5 + rng.normal(0, 0.05, n)
    for s in range(1, n_seeds + 1):
        for mode in C.FAIR_MODES:
            p = p_c0 if mode == "C0" else p_f0
            rows.append(pd.DataFrame(dict(placement="P2", seed=s, mode=mode, ward_no=ids, potholes=per, known=rng.binomial(per, np.clip(p, 0, 1)))))
    return pd.concat(rows, ignore_index=True), ids, x, z, pop


def test_alt_analysis_uniform_weights_equal_the_plain_statistic_and_partial_is_close_for_an_unrelated_control():
    w, ids, x, z, pop = synthetic()
    city = pd.DataFrame(dict(mode=list(C.FAIR_MODES), potholes=36000, known=1, fa_cell_days=[0, 100, 100, 100, 100, 100], flagged_cell_days=[0] + [1000] * 5, visits=0))
    plain = FR.analyse_placement(w, city, ids, x, list(range(1, 41)))
    a = FS.alt_analysis(w, ids, x, z, pop)
    assert set(a) == set(FS.ALT_KINDS)
    assert a["weighted_population"]["t1"]["c0"]["est"] == pytest.approx(plain["t1"]["c0"]["est"], abs=1e-9)
    assert a["weighted_population"]["t1"]["diff"]["est"] == pytest.approx(plain["t1"]["diff"]["est"], abs=1e-9)
    assert a["weighted_population"]["t2"]["est"] == pytest.approx(plain["t2"]["est"], abs=1e-9)
    assert abs(a["partial_density"]["t1"]["c0"]["est"] - plain["t1"]["c0"]["est"]) < 0.1
    assert a["partial_density"]["t1"]["verdict"] == plain["t1"]["verdict"] == "FIXES"


def test_alt_analysis_partial_removes_a_link_that_density_drives_and_weights_change_the_estimate():
    rng = np.random.default_rng(2)
    n, per = 150, 400
    ids = np.arange(1, n + 1)
    z = rng.uniform(1000, 50000, n)
    x = z / z.max() * 0.4 + rng.normal(0, 0.005, n)
    p = 0.5 - 0.3 * z / z.max()
    rows = []
    for s in range(1, 3):
        for mode in C.FAIR_MODES:
            rows.append(pd.DataFrame(dict(placement="P2", seed=s, mode=mode, ward_no=ids, potholes=per, known=rng.binomial(per, np.clip(p, 0, 1)))))
    w = pd.concat(rows, ignore_index=True)
    pop = rng.uniform(20000, 90000, n)
    a = FS.alt_analysis(w, ids, x, z, pop)
    assert a["partial_density"]["t1"]["c0"]["est"] > -0.4
    plain_c0 = FR.rho_boots(x, FR.known_share(np.full(n, 800.0), FR.totals(w, ids)["C0"][1]), np.arange(n)[None, :])[0]
    assert plain_c0 < -0.8
    assert a["weighted_population"]["t1"]["c0"]["est"] != pytest.approx(plain_c0, abs=1e-6)


def test_alt_analysis_leaves_out_wards_without_potholes_or_density():
    w, ids, x, z, pop = synthetic(n=60)
    w.loc[w["ward_no"] == 5, ["potholes", "known"]] = 0
    z = z.copy()
    z[9] = np.nan
    a = FS.alt_analysis(w, ids, x, z, pop)
    assert a["partial_density"]["n_wards"] == 58


@pytest.mark.skipif(not HAVE_DATA, reason="simulation inputs missing")
def test_calibration_with_the_central_target_reproduces_the_hazards_of_script_37():
    import json
    s21 = json.loads((C.RESULTS / "phase4_21_map" / "summary_21.json").read_text())
    base = FS.load_base(C.FAIR_DIR / "wards_35.csv", C.FAIR_DIR / "hazard_37.csv", float(s21["chosen"]["map"]))
    hz = pd.read_csv(C.FAIR_DIR / "hazard_37.csv").set_index("ward_no").loc[base["order"].to_numpy()]
    got = FS.calibrate(base["inp"], base["idx"], base["tab"], base["order"], C.FAIR_COMPLAINT_YEARS, "P2", C.SIM_SEEDS_TUNE)
    assert np.abs(got["h"] - hz["h_P2"].to_numpy()).max() < 1e-9 and got["share_match"] >= C.COMPLAINT_CALIB_SHARE
    cal = FS.add_years_hazard(base, C.SIM_SEEDS_TUNE)
    assert set(base["hazard"]) == {"central", "dup", "years"} and np.abs(base["hazard"]["years"]["P2"] - base["hazard"]["central"]["P2"]).max() > 0
    assert (base["hazard"]["dup"]["P2"] <= base["hazard"]["central"]["P2"] + 1e-12).all()
    assert set(cal) == set(C.FAIR_PLACEMENTS)


@pytest.mark.skipif(not HAVE_DATA, reason="simulation inputs missing")
def known(c, m):
    return int(c.loc[c["mode"] == m, "known"].iloc[0])


def fa(c, m):
    return int(c.loc[c["mode"] == m, "fa_cell_days"].iloc[0])


def test_the_central_variant_equals_script_39_and_each_setting_moves_the_numbers_the_right_way():
    import json
    s21 = json.loads((C.RESULTS / "phase4_21_map" / "summary_21.json").read_text())
    base = FS.load_base(C.FAIR_DIR / "wards_35.csv", C.FAIR_DIR / "hazard_37.csv", float(s21["chosen"]["map"]))
    FS.add_years_hazard(base, C.SIM_SEEDS_TUNE)
    ctx_w, ctx_c = FS.run_variant_seed(FS.null_variant(), "P2", 1, base)
    ctx, cfg = FR.load_world(C.FAIR_DIR / "wards_35.csv", C.FAIR_DIR / "hazard_37.csv", float(s21["chosen"]["map"]))
    ref_w, ref_c = FR.run_seed("P2", 1, ctx)
    assert s40.same_frames(ctx_w, ref_w) and s40.same_frames(ctx_c, ref_c)
    v = {x["id"]: x for x in FS.variant_list()}
    low = FS.run_variant_seed(v["equipped_1pct"], "P2", 1, base)[1]
    assert known(low, "F0") < known(ref_c, "F0") and known(low, "C0") == known(ref_c, "C0")
    hi = FS.run_variant_seed(v["odds_ratio_100"], "P2", 1, base)[1]
    assert known(hi, "F3") >= known(ref_c, "F3") and known(hi, "F0") == known(ref_c, "F0") and known(hi, "F1") == known(ref_c, "F1")
    small = FS.run_variant_seed(v["van_10"], "P2", 1, base)[1]
    assert known(small, "F1") < known(ref_c, "F1") and known(small, "F0") == known(ref_c, "F0") and known(small, "F3") == known(ref_c, "F3")
    half = FS.run_variant_seed(v["duplicates_50"], "P2", 1, base)[1]
    assert known(half, "C0") < known(ref_c, "C0") and known(half, "F0") == known(ref_c, "F0")
    assert C.SIM_EQUIPPED_SHARE == 0.05 and C.SIM_FA_PER_KM == 0.52 and C.COMPLAINT_LR == 20.0 and fa(low, "C0") == 0


def test_script_locks_before_any_variant_runs_reads_the_central_files_and_uses_the_same_seeds_as_39():
    src = SCRIPT.read_text()
    assert src.index("lock_path.write_text") < src.index("FS.run_variant_jobs(") and src.index("sys.exit(\"REFUSED") < src.index("FS.run_variant_jobs(")
    assert "FR.choose_seeds(trial)" in src and "--trial" in src and '"trial_40" if trial else "test_40"' in src
    assert '"trial_39" if trial else "test_39"' in src and "for seed in C.SIM_SEEDS_TUNE" not in src
    assert "set(seeds) != set(C.SIM_SEEDS_TEST)" in src


def test_same_frames_detects_a_changed_number_and_blank_equals_blank():
    a = pd.DataFrame(dict(placement="P2", mode=["C0", "F0"], known=[1, 2], delay_median=[np.nan, 3.0]))
    assert s40.same_frames(a, a.copy())
    b = a.copy()
    b.loc[1, "known"] = 3
    assert not s40.same_frames(a, b)
    c = a.copy()
    c.loc[0, "delay_median"] = 0.0
    assert not s40.same_frames(a, c)
    assert not s40.same_frames(a, a.iloc[:1])


def test_new_files_have_no_comments_or_docstrings():
    for p in (ROOT / "irat" / "fairness_sens.py", SCRIPT, Path(__file__)):
        text = p.read_text()
        assert tokenize.COMMENT not in [t.type for t in tokenize.generate_tokens(io.StringIO(text).readline)]
        assert not [n for n in ast.walk(ast.parse(text)) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(n)]

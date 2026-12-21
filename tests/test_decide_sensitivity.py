import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sens34", ROOT / "scripts" / "34_decide_sensitivity.py")
s34 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s34)
from irat import config as C


def make_frame(n=80, seed=2):
    rng = np.random.default_rng(seed)
    p = pd.DataFrame({
        "fms_row": np.arange(n),
        "repair_mm": rng.choice([40, 75, 100, 150], n),
        "road_class": rng.choice(["arterial", "sub_arterial", "other"], n),
        "R": np.where(rng.random(n) < 0.15, np.nan, rng.random(n)),
        "R_killed": rng.random(n),
        "cost_rs": rng.uniform(100, 2000, n),
        "ward_no": rng.integers(1, 8, n),
        "zone": rng.choice(["A", "B", "C"], n),
    })
    p["S"] = p["repair_mm"].map(C.TIER4_SEVERITY_VALUE)
    p["T"] = p["road_class"].map(C.TIER4_ROAD_VALUE)
    for sd in C.CONF_SEEDS:
        p[f"conf_s{sd:02d}"] = rng.uniform(0.35, 0.85, n)
    return p


def test_variant_names_unique_and_central_first():
    names = [v["name"] for v in s34.VARIANTS]
    assert names[0] == "central" and len(set(names)) == len(names)


def test_central_inputs_equal_config_values():
    p = make_frame()
    s, t, c = s34.variant_inputs(p, s34.VARIANTS[0], 1, 0.57)
    assert np.allclose(s, p["S"]) and np.allclose(t, p["T"]) and np.allclose(c, p["conf_s01"])


def test_severity_variants():
    p = make_frame()
    v = [x for x in s34.VARIANTS if x["name"] == "severity by depth ratio"][0]
    s, _, _ = s34.variant_inputs(p, v, 1, 0.57)
    assert np.allclose(s[p["repair_mm"] == 40], 40 / 150) and np.allclose(s[p["repair_mm"] == 150], 1.0)
    v = [x for x in s34.VARIANTS if x["name"] == "severity three steps"][0]
    s, _, _ = s34.variant_inputs(p, v, 1, 0.57)
    assert np.allclose(s[p["repair_mm"] == 100], 1.0) and np.allclose(s[p["repair_mm"] == 150], 1.0) and np.allclose(s[p["repair_mm"] == 75], 0.67)


def test_road_variant():
    p = make_frame()
    v = [x for x in s34.VARIANTS if x["name"].startswith("road values")][0]
    _, t, _ = s34.variant_inputs(p, v, 1, 0.57)
    assert np.allclose(t[p["road_class"] == "sub_arterial"], 0.5) and np.allclose(t[p["road_class"] == "other"], 0.25)


def test_confidence_variants():
    p = make_frame()
    _, _, c = s34.variant_inputs(p, {"name": "x", "conf": "median"}, 1, 0.6)
    assert np.all(c == 0.6)
    _, _, c = s34.variant_inputs(p, {"name": "x", "drop_c": True}, 1, 0.6)
    assert np.all(c == 0)


def test_drop_third_weights():
    w = s34.drop_third([0.571, 0.286, 0.143])
    assert np.allclose(w, [0.571 / 0.857, 0.286 / 0.857, 0]) and w.sum() == pytest.approx(1)
    assert np.allclose(s34.drop_third([0, 0, 1]), [0, 0, 0])


def test_variant_weights_spread_and_drop():
    w = s34.variant_weights({"name": "x", "spread": 0.5})
    assert np.allclose(w["chang"], [1, 0, 0], atol=1e-6) and np.allclose(w["buckley"], [0.567, 0.288, 0.144], atol=0.0006)
    w = s34.variant_weights({"name": "x", "drop_c": True})
    assert all(x[2] == 0 and x.sum() == pytest.approx(1) for x in w.values())


def test_harm_variants():
    p = make_frame()
    base = s34.variant_scores(p, s34.VARIANTS[0], 1, 0.57)["harm"]
    no_r = s34.variant_scores(p, {"name": "x", "harm": "ST"}, 1, 0.57)["harm"]
    no_t = s34.variant_scores(p, {"name": "x", "harm": "SR"}, 1, 0.57)["harm"]
    dead = s34.variant_scores(p, {"name": "x", "harm": "SxTxRk"}, 1, 0.57)["harm"]
    has_r = p["R"].notna().to_numpy()
    assert np.allclose(no_r[has_r], (p["S"] * p["T"]).to_numpy()[has_r]) and np.isnan(no_r[~has_r]).all()
    assert np.allclose(no_t[has_r], (p["S"] * p["R"]).to_numpy()[has_r])
    assert np.allclose(dead, np.round((p["S"] * p["T"] * p["R_killed"]).to_numpy(), 12))
    assert np.isnan(base[~has_r]).all()


def test_ranking_rows_central_against_itself():
    p = make_frame()
    seeds = [1, 2]
    cache = {sd: s34.variant_scores(p, s34.VARIANTS[0], sd, 0.57) for sd in seeds}
    rows, extra = s34.ranking_rows(p, s34.VARIANTS[0], cache, 0.57, seeds)
    assert extra["crisp_overlap_with_central"] == pytest.approx(1.0) and extra["crisp_tau_with_central"] == pytest.approx(1.0)
    assert extra["harm_overlap_with_central_harm"] == pytest.approx(1.0)
    assert {r["method"] for r in rows} == set(s34.METHODS)
    assert all(0 <= r["overlap_with_crisp"] <= 1 for r in rows)


def test_ranking_rows_different_size_gives_nan_shift():
    p = make_frame()
    cache = {1: s34.variant_scores(p.iloc[:60].reset_index(drop=True), s34.VARIANTS[0], 1, 0.57)}
    rows, extra = s34.ranking_rows(p, s34.VARIANTS[0], cache, 0.57, [1])
    assert np.isnan(extra["crisp_overlap_with_central"])


def test_schedule_rows_small():
    p = make_frame(120)
    rows, summ = s34.schedule_rows(p, s34.VARIANTS[0], 0.57, solve_seconds=10)
    assert [r["scheduler"] for r in rows] == list(s34.SCHEDULERS)
    assert rows[2]["total_score"] >= max(rows[0]["total_score"], rows[1]["total_score"]) - 1e-9
    assert all(r["within_limits"] for r in rows)
    assert summ["verdict"] in ("OR-TOOLS WORTH IT", "TRADE-OFF", "RANKED LIST IS ENOUGH")


def test_lock_matches():
    lock = dict(severity=s34.as_json(C.TIER4_SEVERITY_VALUE), road=s34.as_json(C.TIER4_ROAD_VALUE), ahp_pairwise=s34.as_json(C.AHP_PAIRWISE),
                ahp_weights=s34.as_json(C.AHP_WEIGHTS), fuzzy_spread=C.FUZZY_SPREAD, top_k=C.TOP_K, seeds=list(C.CONF_SEEDS), potholes_31b_sha256="abc")
    assert s34.lock_matches(lock, "abc") == [] and s34.lock_matches(lock, "x") == ["potholes_31b_sha256"]


def test_sha256(tmp_path):
    f = tmp_path / "x"
    f.write_bytes(b"abc")
    assert s34.sha256(f).startswith("ba7816bf")

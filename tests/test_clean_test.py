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
from irat import claim_limits as K
from irat import clean_test as T

A, B = T.MAIN


def panel(first="2019-01", last="2026-11", cells=4, seed=0):
    months = [str(p) for p in pd.period_range(first, last, freq="M")]
    rng = np.random.default_rng(seed)
    d = pd.DataFrame([(f"c{i}", m) for m in months for i in range(cells)], columns=["cell", "target_month"])
    d["y_count"] = rng.poisson(2, len(d)).astype(float)
    return d.assign(y_any=(d["y_count"] > 0).astype(int))


@pytest.mark.parametrize("a, b, want", [((0.1, 0.3), (0.2, 0.4), "BEATS SIMPLE HISTORY"), ((0.1, 0.3), (-0.2, 0.4), f"PARTLY: {A}"), ((-0.1, 0.3), (0.2, 0.4), f"PARTLY: {B}"), ((-0.1, 0.3), (0.0, 0.4), "LEVEL"), ((0.1, 0.3), (-0.4, -0.1), "WORSE"), ((-0.3, -0.1), (-0.4, 0.1), "WORSE")])
def test_verdict(a, b, want):
    assert T.verdict({A: a, B: b}) == want


def test_verdict_refuses_missing_scores():
    for ends in ({A: (0, 1)}, {A: (0, 1), B: (float("nan"), 1)}, {A: (0, 1), "pooled_ap": (0, 1)}):
        with pytest.raises(ValueError):
            T.verdict(ends)


def test_rule_columns_use_only_earlier_months():
    d = panel()
    late = d["target_month"] >= "2025-06"
    changed = d.assign(y_count=d["y_count"].where(~late, 50.0))
    cols = [*T.EXTRA, "rule_12"]
    x, y = T.rule_columns(d), T.rule_columns(changed)
    same = d["target_month"] <= "2025-06"
    assert np.allclose(x.loc[same, cols], y.loc[same, cols], equal_nan=True)
    after = d["target_month"] > "2025-06"
    assert not np.allclose(x.loc[after, cols], y.loc[after, cols])


def test_rule_columns_equal_the_rule_of_script_65():
    d = panel().sample(frac=1, random_state=1).reset_index(drop=True)
    x = T.rule_columns(d)
    wide = K.month_matrix(d, "cell", "target_month", "y_count")
    t = d["target_month"] >= "2024-01"
    for h in (12, 18):
        assert np.allclose(x.loc[t, f"rule_{h}"], K.look_up(K.rule_scores(wide, h, True), d.loc[t, "cell"], d.loc[t, "target_month"]))


def test_split_stays_before_the_scored_months():
    d = panel()
    for plan in T.PLAN.values():
        rows = d[d["target_month"] <= f"{plan['stop_on']}-12"]
        train, stop = T.split(rows, plan)
        assert train["target_month"].max() == f"{plan['train_to']}-12" and set(stop["target_month"].str[:4]) == {str(plan["stop_on"])}
        assert stop["target_month"].max() < plan["first"]
    with pytest.raises(ValueError):
        T.split(d, dict(T.PLAN["test"], stop_on=2025))
    assert T.PLAN["test"]["months"] == len(pd.period_range("2025-01", "2026-11", freq="M"))


def test_read_panel_stops_at_the_last_month(tmp_path):
    f = tmp_path / "p.csv.gz"
    panel().to_csv(f, index=False)
    d = T.read_panel(["y_count"], "2024-12", path=f, chunk=7)
    assert d["target_month"].max() == "2024-12" and len(d) == 4 * 72 and list(d.columns) == ["cell", "target_month", "y_count"]


def test_lock_refuses_changes_and_absence(tmp_path):
    f = tmp_path / "lock.json"
    with pytest.raises(ValueError, match="no lock"):
        T.check_lock(f, {})
    f.write_text(json.dumps(dict(a=1, b=[2])))
    T.check_lock(f, dict(a=1, b=[2]))
    for now in (dict(a=2, b=[2]), dict(a=1), dict(a=1, b=[2], c=3)):
        with pytest.raises(ValueError, match="changed"):
            T.check_lock(f, now)


def test_code_hash_ignores_line_endings(tmp_path):
    (tmp_path / "a").write_bytes(b"x\r\ny\r\n")
    (tmp_path / "b").write_bytes(b"x\ny\n")
    assert T.code_sha256(tmp_path / "a") == T.code_sha256(tmp_path / "b") != T.sha256(tmp_path / "a")


def test_fit_learns_and_repeats():
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(2)
    d = pd.DataFrame(dict(x=rng.random(4000), z=rng.random(4000)))
    d["y_count"] = rng.poisson(3 * d["x"])
    d["y_any"] = (d["y_count"] > 0).astype(int)
    one, two = (T.predict(T.fit(d[:3000], d[3000:], ["x", "z"]), d[3000:], ["x", "z"]) for _ in range(2))
    assert all(np.array_equal(a, b) for a, b in zip(one, two))
    assert all(np.corrcoef(p, d["x"][3000:])[0, 1] > 0.8 for p in one) and one[0].max() <= 1


def test_no_comments():
    for f in ("irat/clean_test.py", "scripts/66_clean_test.py", "tests/test_clean_test.py"):
        text = (ROOT / f).read_text(encoding="utf-8")
        assert not [t for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type == tokenize.COMMENT]

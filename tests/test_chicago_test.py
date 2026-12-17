"""Phase 5: script 29 (test years, scored once). No downloads: small hand-made tables."""
import gzip
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("test29", ROOT / "scripts" / "29_chicago_test.py")
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)


def keys(n=4):
    return pd.DataFrame(dict(cell=[f"c{i}" for i in range(n)], target_month="2022-01"))


def test_predictions_join_one_to_one_in_row_order():
    p = keys().iloc[::-1].assign(G_score=[3.0, 2.0, 1.0, 0.0])
    assert list(s.join_predictions(keys(), p, ["G_score"])["G_score"]) == [0.0, 1.0, 2.0, 3.0]
    with pytest.raises(ValueError):
        s.join_predictions(keys(), p.iloc[:3], ["G_score"])                     # a row is missing
    with pytest.raises(ValueError):
        s.join_predictions(keys(), pd.concat([p, p.iloc[:1]]), ["G_score"])     # a row twice
    with pytest.raises(ValueError):
        s.join_predictions(keys(3), p, ["G_score"])                             # a row too many


def test_best_model_ignores_the_check_network():
    ap = {"B2": 0.51, "B3": 0.52, "G": 0.53, "MLP": 0.60}
    assert s.best_model(ap) == "G"
    assert s.best_model({**ap, "B3": 0.54}) == "B3"


def test_exit_rule_needs_both_scores_above_every_rival():
    d = pd.DataFrame([dict(model="G", versus=v, metric=k, low=0.01) for v in ("B0", "B3") for k in ("ap", "top_share")])
    assert s.beats(d, "G", ("B0", "B3"))
    d.loc[3, "low"] = -0.001
    assert s.beats(d, "G", ("B0",)) and not s.beats(d, "G", ("B3",)) and not s.beats(d, "G", ("B0", "B3"))
    with pytest.raises(ValueError):
        s.beats(d, "G", ("B2",))


def test_lock_refuses_changed_inputs(tmp_path):
    p = tmp_path / "r" / "lock.json"
    lock = dict(best_model="G", inputs=dict(a="1"))
    assert s.write_or_check_lock(p, lock) is True
    assert s.write_or_check_lock(p, lock) is False
    with pytest.raises(ValueError):
        s.write_or_check_lock(p, dict(best_model="G", inputs=dict(a="2")))
    with pytest.raises(ValueError):
        s.write_or_check_lock(p, dict(best_model="B3", inputs=dict(a="1")))


def test_f1_at_a_fixed_threshold():
    assert s.f1_at([1, 1, 0, 0], [0.9, 0.2, 0.8, 0.1], 0.5) == (0.5, 0.5, 0.5)
    assert s.f1_at([1, 0], [0.1, 0.1], 0.5) == (0.0, 0.0, 0.0)                  # nothing flagged: no division by zero
    assert s.f1_at([0, 0], [0.1, 0.1], 0.5) == (0.0, 0.0, 0.0)


def test_find_file_and_fingerprints(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "b" / "x.csv.gz").write_bytes(gzip.compress(b"a\n1\n"))
    p = s.find_file(tmp_path, "x.csv")
    assert p.name == "x.csv.gz"
    assert s.sha256_like(p, "x.csv") == hashlib.sha256(b"a\n1\n").hexdigest()
    assert s.sha256_like(p, "x.csv.gz") == hashlib.sha256(p.read_bytes()).hexdigest()
    (tmp_path / "a" / "x.csv.gz").write_bytes(gzip.compress(b"a\n2\n"))
    with pytest.raises(ValueError):
        s.find_file(tmp_path, "x.csv")
    with pytest.raises(FileNotFoundError):
        s.find_file(tmp_path, "y.csv")


def panel(split, month, n=3):
    d = pd.DataFrame({c: np.arange(n, dtype=float) for c in s.b.FEATURES})
    d["cell"], d["target_month"], d["split"] = [f"c{i}" for i in range(n)], month, split
    d["in_report_universe"], d["y_count"], d["y_any"] = 1, 1, 1
    return d


def test_one_split_is_read_and_keys_carry_no_target(tmp_path):
    p = tmp_path / "panel.csv.gz"
    pd.concat([panel("train", "2015-02"), panel("val", "2021-02"), panel("test", "2022-02")]).to_csv(p, index=False)
    k = s.load_split(p, "test", targets=False, chunk=4)
    assert len(k) == 3 and set(k["split"]) == {"test"} and not {"y_count", "y_any", "n_t"} & set(k.columns)
    assert set(s.load_split(p, "val", chunk=4)["target_month"]) == {"2021-02"}


def test_scores_and_differences():
    rng = np.random.default_rng(0)
    months = np.repeat([f"2022-{m:02d}" for m in range(1, 13)], 50)
    y = rng.poisson(rng.gamma(1.0, 1.0, 600)).astype(float)
    rows = pd.DataFrame(dict(target_month=months, y_count=y, y_any=(y > 0).astype(float), in_report_universe=1))
    good = y + rng.random(600)
    preds = {n: (rng.random(600),) * 2 for n in s.MODELS}
    preds["G"] = (good, good)
    metrics, monthly, by_year, diffs, base = s.score(rows, preds, {"G": 1.0})
    assert base == pytest.approx((y > 0).mean()) and len(monthly) == 12 * len(s.MODELS)
    assert s.beats(diffs, "G", s.BASELINES) and s.beats(diffs, "G", ("B3",))
    g = metrics.set_index("model").loc["G"]
    assert g["ap_low"] <= g["ap"] <= g["ap_high"] and g["f1"] > 0.9 and set(by_year["year"]) == {"2022"}

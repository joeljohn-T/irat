"""Phase 2: script 04 must use exactly the same split and labels as the baseline (script 03)."""
import importlib.util
import random
from pathlib import Path

import pytest

KAGGLE = Path(__file__).resolve().parents[1] / "scripts" / "kaggle"
spec = importlib.util.spec_from_file_location("train04", KAGGLE / "04_train_detectors.py")
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)

XML = ("<annotation><size><width>200</width><height>100</height></size>"
       "<object><name>D40</name><bndbox><xmin>20</xmin><ymin>10</ymin><xmax>60</xmax><ymax>30</ymax></bndbox></object>"
       "<object><name>D10</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>200</xmax><ymax>100</ymax></bndbox></object>"
       "<object><name>D44</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>9</xmax><ymax>9</ymax></bndbox></object>"
       "</annotation>")


def baseline_split(stems):
    """Runs the real split lines out of script 03, so a change in either script is caught."""
    src = (KAGGLE / "03_retest_baseline.py").read_text(encoding="utf-8")
    code = src[src.index("random.seed(SEED)"):src.index("rows, boxes = [], {}")]
    env = dict(random=random, stems=list(stems), SEED=42, TRAIN_RATIO=0.80, VAL_RATIO=0.10)
    exec(code, env)
    return env["split"]


def test_split_matches_baseline_script():
    stems = [f"India_{i:06d}" for i in range(7706)]
    s = t.make_split(stems)
    assert s == baseline_split(stems)
    assert {k: len(v) for k, v in s.items()} == t.EXPECTED_IMAGES
    assert len(set(s["train"]) | set(s["val"]) | set(s["test"])) == 7706     # nothing shared, nothing lost


def test_labels():
    assert t.to_yolo(XML) == ["2 0.200000 0.200000 0.200000 0.200000", "0 0.500000 0.500000 1.000000 1.000000"]
    with pytest.raises(ValueError):
        t.to_yolo(XML.replace("<width>200", "<width>0"))        # no division by zero


def test_time_estimate_ignores_first_epoch():
    assert t.seconds_per_epoch([300, 400, 520]) == 110
    with pytest.raises(ValueError):
        t.seconds_per_epoch([300])

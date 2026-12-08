"""Phase 2: script 05 must use the same split and labels as script 04, and choose thresholds correctly."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

KAGGLE = Path(__file__).resolve().parents[1] / "scripts" / "kaggle"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, KAGGLE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


t4, t5 = load("train04", "04_train_detectors.py"), load("compare05", "05_compare_detectors.py")

XML = ("<annotation><size><width>200</width><height>100</height></size>"
       "<object><name>D40</name><bndbox><xmin>20</xmin><ymin>10</ymin><xmax>60</xmax><ymax>30</ymax></bndbox></object>"
       "<object><name>D44</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>9</xmax><ymax>9</ymax></bndbox></object>"
       "</annotation>")


def test_split_and_labels_match_training_script():
    stems = [f"India_{i:06d}" for i in range(7706)]
    s = t5.make_split(stems)
    assert s == t4.make_split(stems) and t5.split_hash(s) == t4.split_hash(s)
    assert {k: len(v) for k, v in s.items()} == t5.EXPECTED_IMAGES
    assert not set(s["test"]) & set(s["train"] + s["val"])          # no test image was trained on
    assert t5.to_yolo(XML) == t4.to_yolo(XML) == ["2 0.200000 0.200000 0.200000 0.200000"]
    with pytest.raises(ValueError):
        t5.to_yolo(XML.replace("<width>200", "<width>0"))           # no division by zero


def test_report_threshold_is_the_one_in_config():
    import sys
    sys.path.insert(0, str(KAGGLE.parents[1]))
    from irat import config
    assert t5.REPORT_CONF == config.YOLO_CONF


def test_f1_has_no_division_by_zero():
    assert np.allclose(t5.f1([0.5, 0.0, 1.0], [0.5, 0.0, 0.0]), [0.5, 0.0, 0.0])


def test_best_threshold_and_tie():
    assert t5.best_threshold(np.array([0.1, 0.2, 0.3]), np.array([0.4, 0.6, 0.5])) == 0.2
    assert t5.best_threshold(np.array([0.1, 0.2, 0.3]), np.array([0.6, 0.6, 0.5])) == 0.1


def test_curves_are_read_at_the_threshold_and_need_every_class():
    x = np.linspace(0, 1, 1000)
    box = SimpleNamespace(px=x, p_curve=np.array([x, x, x]), r_curve=np.array([1 - x] * 3), ap_class_index=[0, 1, 2])
    p, r = t5.curves_at(box, np.array([0.30]))
    assert np.allclose(p, 0.30) and np.allclose(r, 0.70) and p.shape == (3, 1)
    box.ap_class_index = [0, 2]
    with pytest.raises(ValueError):
        t5.curves_at(box, np.array([0.30]))


def test_rtdetr_filter_keeps_the_confident_boxes():
    """ultralytics 8.4.26 would keep positions 1 and 3 here and lose the 0.9 box."""
    out = t5.keep_above([dict(conf=np.array([0.9, 0.2, 0.0005, 0.0001]), cls=np.array([2, 0, 1, 1]))], 0.001)
    assert out[0]["conf"].tolist() == [0.9, 0.2] and out[0]["cls"].tolist() == [2, 0]


@pytest.mark.parametrize("corrected,word,stop", [(53.12, "NONE", False), (53.60, "SMALL", False), (52.60, "SMALL", False),
                                                 (54.50, "LARGE", True), (51.00, "LARGE", True)])
def test_bug_effect_decides_whether_to_stop_before_the_test_images(corrected, word, stop):
    text, too_large = t5.bug_effect(53.12, corrected)
    assert word in text and too_large is stop


def test_weights_are_matched_by_content_not_by_folder(tmp_path):
    import hashlib
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    (tmp_path / "a" / "best.pt").write_bytes(b"one")
    (tmp_path / "b" / "best.pt").write_bytes(b"two")
    sha = hashlib.sha256(b"two").hexdigest()
    found = t5.match_weights(sorted(tmp_path.glob("*/best.pt")), {"m": sha, "missing": "0" * 64})
    assert found == {"m": tmp_path / "b" / "best.pt", "missing": None}

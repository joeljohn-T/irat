"""Phase 2: script 04b must use the same split and labels as scripts 03 and 04, keep India and
China_Drone out of pretraining, never use test folders, and resize without breaking the labels."""
import importlib.util
from pathlib import Path

import pytest

KAGGLE = Path(__file__).resolve().parents[1] / "scripts" / "kaggle"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, KAGGLE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


t4 = load("train04", "04_train_detectors.py")
b = load("pretrain04b", "04b_pretrain_finetune.py")

XML = ("<annotation><size><width>200</width><height>100</height></size>"
       "<object><name>D40</name><bndbox><xmin>20</xmin><ymin>10</ymin><xmax>60</xmax><ymax>30</ymax></bndbox></object>"
       "<object><name>D10</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>200</xmax><ymax>100</ymax></bndbox></object>"
       "<object><name>D44</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>9</xmax><ymax>9</ymax></bndbox></object>"
       "</annotation>")


def test_split_and_labels_same_as_script_04():
    stems = [f"India_{i:06d}" for i in range(7706)]
    assert b.make_split(stems) == t4.make_split(stems)
    assert b.split_hash(b.make_split(stems)) == t4.split_hash(t4.make_split(stems))
    assert b.to_yolo(XML) == t4.to_yolo(XML)
    assert b.CLASS_MAP == t4.CLASS_MAP and b.NAMES == t4.NAMES and b.SPLIT_ID == t4.SPLIT_ID
    assert b.EXPECTED_IMAGES == t4.EXPECTED_IMAGES and b.EXPECTED_BOXES == t4.EXPECTED_BOXES


def test_march_settings_unchanged_for_finetuning():
    march = {**t4.COMMON, **t4.MODELS["yolo11s"]}
    assert b.COMMON == march


def test_real_image_size_overrides_label_size():
    # label says 200 x 100, real image 400 x 200: same relative boxes
    assert b.to_yolo(XML, size=(400, 200)) == ["2 0.100000 0.100000 0.100000 0.100000",
                                               "0 0.250000 0.250000 0.500000 0.500000"]
    with pytest.raises(ValueError):
        b.to_yolo(XML, size=(0, 10))                     # no division by zero


def test_shrink_keeps_shape_and_never_enlarges():
    assert b.shrink_size(3650, 2044) == (640, 358)
    assert b.shrink_size(600, 600) == (600, 600)
    assert b.shrink_size(720, 720) == (640, 640)
    assert b.shrink_size(10000, 1) == (640, 1)           # never 0
    with pytest.raises(ValueError):
        b.shrink_size(0, 5)


def test_only_labelled_train_members_never_test():
    names = ["Japan/train/images/Japan_000001.jpg", "Japan/train/annotations/xmls/Japan_000001.xml",
             "Japan/train/images/Japan_000002.jpg",                     # no label: left out
             "Japan/train/annotations/xmls/Japan_000003.xml",           # no image: left out
             "Japan/test/images/Japan_009999.jpg", "Japan/test/train/images/x.jpg",
             "RDD2022/Norway/train/images/Norway_000001.JPG",
             "RDD2022/Norway/train/annotations/xmls/Norway_000001.xml"]
    p = b.pair_members(names)
    assert sorted(p) == ["Japan_000001", "Norway_000001"]
    assert not any("/test/" in m for pair in p.values() for m in pair)


def test_names_and_countries():
    assert b.out_stem("Czech", "Czech_000123") == "Czech_000123"
    assert b.out_stem("Czech", "000123") == "Czech_000123"
    assert not set(b.COUNTRIES) & {"India", "China_Drone"}
    assert len(b.COUNTRIES) == 5


def test_codes_and_time_estimate():
    assert b.all_codes(XML) == {"D40": 1, "D10": 1, "D44": 1}
    assert b.label_size(XML) == (200, 100)
    assert b.pretrain_hours(300, fraction=0.25, epochs=30) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        b.pretrain_hours(300, fraction=0)

import csv
import importlib.util
import io
import json
import random
import sys
import tokenize
import zipfile
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import label_check as L

KAGGLE = ROOT / "scripts" / "kaggle"
SCRIPT = KAGGLE / "73_label_check.py"
SCORER = ROOT / "scripts" / "73_label_score.py"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


d = load("lc73_t", SCRIPT)
g = load("ls73_t", SCORER)


def xml(boxes, w=720, h=720):
    body = "".join(f"<object><name>{c}</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>" for c, x1, y1, x2, y2 in boxes)
    return f"<annotation><size><width>{w}</width><height>{h}</height></size>{body}</annotation>"


def rows_in(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8"))))


@pytest.fixture
def small(tmp_path, monkeypatch):
    base = tmp_path / "input" / "x" / "India" / "train"
    img_dir, xml_dir = base / "images", base / "annotations" / "xmls"
    img_dir.mkdir(parents=True), xml_dir.mkdir(parents=True)
    names = [f"India_{i:06d}" for i in range(100)]
    split = d.make_split(names)
    codes = ["D00", "D20", "D40"]
    for s in split["train"] + split["test"]:
        (xml_dir / f"{s}.xml").write_text("not a label")
        (img_dir / f"{s}.jpg").write_bytes(b"not a photo")
    labels = 0
    for k, s in enumerate(split["val"]):
        boxes = [] if k == 0 else [(codes[k % 3], 100, 400, 200, 500), (codes[(k + 1) % 3], 400, 500, 520, 600)]
        labels += len(boxes)
        (xml_dir / f"{s}.xml").write_text(xml(boxes + [("D44", 1, 1, 50, 50)]))
        cv2.imwrite(str(img_dir / f"{s}.jpg"), np.full((720, 720, 3), 90 + 10 * k, np.uint8))

    def fake_detect(weights, paths, seen):
        assert set(paths) == set(split["val"])
        out = {}
        for s in paths:
            b = [(c, *xy, 0.8) for c, *xy in seen[s]["boxes"][:1]]
            out[s] = b + [(2, 600.0, 600.0, 700.0, 700.0, 0.5)]
        return out, d.VAL_MAP50

    monkeypatch.setattr(d, "detect", fake_detect)
    monkeypatch.setattr(d, "get_library", lambda: "test")
    monkeypatch.setattr(d, "find_inputs", lambda: (xml_dir, None))
    for name, value in dict(WORK=tmp_path / "work", EXPECTED_IMAGES={"train": 80, "val": 10, "test": 10}, SPLIT_ID=d.split_hash(split)[:16], EXPECTED_VAL_BOXES=labels, PHOTOS=6).items():
        monkeypatch.setattr(d, name, value)
    return dict(split=split, zip=tmp_path / "work" / "label_check_73.zip", labels=labels, tmp=tmp_path)


def test_split_and_labels_are_the_ones_used_in_training():
    path = KAGGLE / "72_road_effect.py"
    if not path.exists():
        pytest.skip("script 72 is not here")
    old = load("re72_lc", path)
    stems = [f"India_{i:06d}" for i in range(7706)]
    s = d.make_split(stems)
    assert s == old.make_split(stems) and d.split_hash(s) == old.split_hash(s)
    for name in ("SPLIT_ID", "EXPECTED_IMAGES", "CLASS_MAP", "NAMES", "ORIGINAL_SHA", "ULTRALYTICS", "IMG_SIZE", "SCORE_CONF"):
        assert getattr(d, name) == getattr(old, name), name
    assert d.EXPECTED_VAL_BOXES == old.EXPECTED_BOXES["val"] and d.VAL_MAP50 == old.ORIGINAL["val"][0]
    t = xml([("D10", -5, 10, 100, 90), ("D43", 1, 1, 5, 5), ("D40", 300, 300, 400, 380)])
    assert d.to_yolo(d.read_label(t)) == old.to_yolo(t)


def test_threshold_and_names_match_the_project():
    path = ROOT / "irat" / "config.py"
    if path.exists():
        assert d.CONF == load("cfg_lc", path).YOLO_CONF
    assert d.CONF == 0.30 and L.CLASSES == d.NAMES and L.SOURCES == list(d.BOXES_PER_CLASS) and L.VAL_IMAGES == d.EXPECTED_IMAGES["val"]


def test_notebook_holds_the_script_and_no_comments():
    text = SCRIPT.read_text(encoding="utf-8")
    nb = json.loads(SCRIPT.with_suffix(".ipynb").read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 1 and "".join(nb["cells"][0]["source"]) == text
    for path in (SCRIPT, SCORER, ROOT / "irat" / "label_check.py"):
        assert not [t for t in tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline) if t.type == tokenize.COMMENT]


def test_overlap():
    assert d.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert d.iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert d.iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0 and d.iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0


def test_matching_is_one_to_one_and_needs_the_same_class():
    a = (0, 0, 0, 10, 10)
    assert d.match([a], [(0, 0, 0, 10, 10, 0.9), (0, 0, 0, 10, 9, 0.8)]) == ({0: 0}, {0: 0})
    assert d.match([a], [(1, 0, 0, 10, 10, 0.9)]) == ({}, {})
    assert d.match([a], [(0, 0, 0, 10, 5, 0.9)]) == ({0: 0}, {0: 0})
    assert d.match([a], [(0, 0, 0, 10, 4.9, 0.9)]) == ({}, {})
    both = d.match([a, (0, 2, 0, 12, 10)], [(0, 2, 0, 12, 10, 0.4), (0, 0, 0, 10, 10, 0.9)])
    assert both == ({0: 1, 1: 0}, {1: 0, 0: 1})
    assert d.match([a, (0, 0, 0, 10, 9)], [(0, 0, 0, 10, 10, 0.9)]) == ({0: 0}, {0: 0})


@pytest.mark.parametrize("others, kind", [([], 4), ([(0, 0, 0, 10, 10)], 0), ([(1, 0, 0, 10, 10)], 1), ([(0, 0, 0, 10, 3)], 2), ([(1, 0, 0, 10, 3)], 3), ([(0, 0, 0, 10, 0.5)], 4), ([(0, 0, 0, 10, 3), (1, 0, 0, 10, 10)], 1)])
def test_kind_of_place(others, kind):
    assert d.kind_of((0, 0, 0, 10, 10), others) == d.KINDS[kind]


def test_faults_a_computer_can_see():
    def flags(boxes, k=0, real=(720, 720)):
        return d.label_flags(d.read_label(xml(boxes)), k, real)
    good = ("D00", 100, 100, 200, 200)
    assert flags([good]) == [] and flags([good], real=(600, 600)) == ["photo size wrong"]
    assert flags([("D00", 100, 100, 100, 200)]) == ["empty"] and flags([("D00", 100, 100, 105, 200)]) == ["tiny"]
    assert flags([("D00", -3, 100, 105, 200)]) == ["outside photo"] and flags([("D00", 600, 100, 722, 200)]) == ["outside photo"]
    assert flags([good, ("D10", 101, 100, 200, 200)]) == ["drawn twice"] and flags([good, ("D40", 101, 100, 200, 200)], 1) == ["two names"]
    assert flags([good, ("D40", 300, 300, 400, 400)]) == []


def test_labels_are_moved_to_the_real_photo_size():
    label = d.read_label(xml([("D40", 10, 20, 30, 40)], 100, 200))
    assert d.in_photo_pixels(label, (200, 200)) == [(2, 20, 20, 60, 40)]


@pytest.mark.parametrize("box", [(0, 0, 20, 20), (700, 700, 719, 719), (0, 300, 719, 500), (300, 300, 420, 400)])
def test_crop_stays_inside_and_holds_the_box(box):
    left, top, side = d.crop_window(box, 720, 720)
    assert left >= 0 and top >= 0 and left + side <= 720 and top + side <= 720 and side >= d.MIN_CROP
    assert left <= box[0] and top <= box[1] and left + side >= box[2] and top + side >= box[3]


def test_whole_run_opens_only_validation_photos(small, capsys):
    d.main()
    said = capsys.readouterr().out
    assert "ALL CHECKS PASSED" in said and "PROBLEM  " not in said
    with zipfile.ZipFile(small["zip"]) as z:
        photos, labels, boxes = (rows_in(z, f"key_{n}_73.csv") for n in ("photos", "photo_labels", "boxes"))
        every, model = rows_in(z, "labels_73.csv"), rows_in(z, "model_boxes_73.csv")
        blank = [rows_in(z, f"label_verdicts_{n}_73.csv") for n in ("photos", "labels", "boxes")]
        summary = json.loads(z.read("summary_73.json"))
        assert len([n for n in z.namelist() if n.startswith("sheets/photos")]) == 2
    val = set(small["split"]["val"])
    assert {r["image"] for r in photos + labels + boxes + every + model} <= val and len({r["image"] for r in photos}) == 6
    assert [r["photo"] for r in blank[0]] == [r["photo"] for r in photos] and [r["label"] for r in blank[1]] == [r["label"] for r in labels]
    assert all(v == "" for rows in blank for r in rows for k, v in r.items() if k not in ("photo", "label", "box"))
    assert len(every) == small["labels"] == 18 and sum(r["source"] == "both" for r in every) == 9 and sum(r["source"] == "model_only" for r in model) == 10
    assert {r["number"] for r in every if r["source"] == "both"} == {"1"} and {r["number"] for r in every if r["source"] == "label_only"} == {"2"}
    assert [r["image"] for r in photos] == random.Random(d.SAMPLE_SEED).sample(sorted(val), 6)
    assert summary["other_codes"] == {"D44": 10} and summary["photos_without_labels"] == 1
    assert {"source", "kind", "image"}.isdisjoint(blank[2][0])


def test_sample_does_not_depend_on_the_model(small, monkeypatch, capsys):
    d.main()
    with zipfile.ZipFile(small["zip"]) as z:
        first = z.read("key_photos_73.csv")
    monkeypatch.setattr(d, "detect", lambda w, paths, seen: ({s: [] for s in paths}, d.VAL_MAP50))
    d.main()
    with zipfile.ZipFile(small["zip"]) as z:
        assert z.read("key_photos_73.csv") == first


def test_wrong_split_stops_before_a_photo_is_opened(small, monkeypatch):
    monkeypatch.setattr(d, "SPLIT_ID", "0" * 16)
    monkeypatch.setattr(d.cv2, "imread", lambda *a: pytest.fail("a photo was opened"))
    with pytest.raises(SystemExit):
        d.main()


def photo(missing=(0, 0, 0), labels=(), unsure=0):
    return dict(missing=list(missing), unsure_missing=unsure, labels=list(labels))


def test_rates_by_hand():
    rows = [photo((1, 0, 2), [(0, "ok"), (2, "none")], 1), photo((0, 0, 0), [(0, "class"), (1, "loose"), (2, "unsure")])]
    r = L.rates(rows)
    assert (r["labels"], r["wrong"], r["nothing"], r["loose"], r["unsure"], r["missing"]) == (5, 2, 1, 1, 1, 3)
    assert r["wrong_share"] == 0.4 and r["wrong_share_high"] == pytest.approx(0.6) and r["missing_share"] == pytest.approx(3 / 7) and r["missing_share_high"] == pytest.approx(4 / 8) and r["missing_per_photo"] == 1.5
    p = L.rates(rows, 2)
    assert p["labels"] == 2 and p["wrong_share"] == 0.5 and p["missing_share"] == pytest.approx(2 / 3)
    empty = L.rates([photo()])
    assert empty["wrong_share"] != empty["wrong_share"] and empty["missing_share"] != empty["missing_share"]


@pytest.mark.parametrize("value, word", [(0, "FEW"), (0.0999, "FEW"), (0.10, "SOME"), (0.1999, "SOME"), (0.20, "MANY"), (1, "MANY"), (float("nan"), "UNKNOWN")])
def test_words(value, word):
    assert L.word(value) == word


def test_answer_takes_the_worse_of_the_two():
    assert L.answer(dict(wrong_share=0.05, missing_share=0.3)) == dict(wrong="FEW", missing="MANY", overall="MANY")
    assert L.answer(dict(wrong_share=0.15, missing_share=0.02))["overall"] == "SOME"
    assert L.answer(dict(wrong_share=float("nan"), missing_share=0.5))["overall"] == "UNKNOWN"


def test_interval_holds_the_value_and_is_repeatable():
    rows = [photo((k % 2, 0, 0), [(0, "none" if k % 4 == 0 else "ok")]) for k in range(80)]
    a = L.intervals(rows, ["wrong_share", "missing_share"])
    assert a == L.intervals(rows, ["wrong_share", "missing_share"]) and a["wrong_share"][0] < 0.25 < a["wrong_share"][1]


def test_verdict_files_must_be_complete():
    key = [dict(box="1"), dict(box="2")]
    assert L.join_verdicts(key, [dict(box="2", verdict=" ok "), dict(box="1", verdict="none")], "box") == [dict(box="1", verdict="none"), dict(box="2", verdict="ok")]
    for bad in ([dict(box="1", verdict="ok")], [dict(box="1", verdict="ok"), dict(box="3", verdict="ok")], [dict(box="1", verdict="ok")] * 2 + [dict(box="2", verdict="ok")]):
        with pytest.raises(ValueError):
            L.join_verdicts(key, bad, "box")
    with pytest.raises(ValueError):
        L.check_words([dict(verdict="")])


def test_weighting_and_corrected_scores_by_hand():
    a, b, c = L.CLASSES
    counts = {(s, k): 0 for s in L.SOURCES for k in L.CLASSES}
    counts.update({("both", a): 40, ("model_only", a): 30, ("model_only", c): 10, ("label_only", a): 60})
    boxes = [dict(source="both", **{"class": a}, verdict="ok"), dict(source="model_only", **{"class": a}, verdict="ok"), dict(source="model_only", **{"class": a}, verdict="none"),
             dict(source="model_only", **{"class": c}, verdict="none"), dict(source="label_only", **{"class": a}, verdict="ok")]
    assert L.weighted(boxes, counts, "model_only", ("ok",)) == pytest.approx(15 / 40)
    r = L.rough_scores(boxes, counts, dict(nothing=1, labels=10, missing_per_photo=0.1), 100)
    assert r["precision"] == 0.5 and r["recall"] == 0.4 and r["precision_fixed"] == pytest.approx([55 / 80] * 2) and r["real_damage"] == pytest.approx(90 + 77) and r["recall_fixed"] == pytest.approx([55 / 167] * 2)
    doubt = [dict(b, verdict="unsure") if b["source"] == "both" else b for b in boxes]
    assert L.rough_scores(doubt, counts, dict(nothing=1, labels=10, missing_per_photo=0.1), 100)["precision_fixed"] == pytest.approx([15 / 80, 55 / 80])
    with pytest.raises(ValueError):
        L.weighted(boxes[1:], counts, "both", ("ok",))
    with pytest.raises(ValueError):
        L.rough_scores(boxes, counts, dict(nothing=1, labels=10, missing_per_photo=0.1), 99)


def test_blind_share_of_wrong_labels_by_hand():
    a, b, c = L.CLASSES
    counts = {(s, k): 0 for s in L.SOURCES for k in L.CLASSES}
    counts.update({("both", a): 30, ("label_only", a): 50, ("label_only", c): 20, ("model_only", b): 900})
    boxes = [dict(source=s, **{"class": k}, verdict=v) for s, k, v in [("both", a, "ok"), ("both", a, "class"), ("label_only", a, "none"), ("label_only", a, "ok"), ("label_only", a, "unsure"), ("label_only", a, "loose"),
                                                                       ("label_only", c, "ok"), ("model_only", b, "none")]]
    assert L.blind_wrong(boxes, counts) == pytest.approx((15 + 12.5) / 100)
    low, high = L.blind_interval(boxes, counts)
    assert low < 0.275 < high and [low, high] == L.blind_interval(boxes, counts)


def test_saved_result_is_rebuilt_from_the_saved_files(tmp_path, capsys):
    old = g.OUT / "result_73.json"
    if not old.exists():
        pytest.skip("script 73 is not scored yet")
    g.run(g.KEYS, g.VERDICTS, tmp_path)
    assert json.loads((tmp_path / "result_73.json").read_text(encoding="utf-8")) == json.loads(old.read_text(encoding="utf-8"))


def test_scoring_reads_what_the_sheets_script_writes(small, capsys, monkeypatch):
    d.main()
    keys, verdicts, out = small["tmp"] / "keys", small["tmp"] / "verdicts", small["tmp"] / "out"
    with zipfile.ZipFile(small["zip"]) as z:
        z.extractall(keys)
    verdicts.mkdir()
    fill = dict(photos=dict(missing_linear=0, missing_alligator=0, missing_pothole=1, unsure_missing=0), labels=dict(verdict="ok"), boxes=dict(verdict="ok"))
    for name, values in fill.items():
        rows = [dict(r, **values) for r in L.read_rows(keys / f"label_verdicts_{name}_73.csv")]
        with open(verdicts / f"label_verdicts_{name}_73.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(), w.writerows(rows)
    monkeypatch.setattr(L, "VAL_IMAGES", 10)
    monkeypatch.setattr(L, "RESAMPLES", 50)
    reply, result, rough = g.run(keys, verdicts, out)
    assert reply == dict(wrong="FEW", missing="MANY", overall="MANY") and result["all"]["missing"] == 6
    assert rough["precision"] == pytest.approx(9 / 19) and rough["precision_fixed"] == [1, 1]
    assert json.loads((out / "result_73.json").read_text(encoding="utf-8"))["checks_passed"] and "ALL CHECKS PASSED" in capsys.readouterr().out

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
from irat import near_duplicates as N

KAGGLE = ROOT / "scripts" / "kaggle"
SCRIPT = KAGGLE / "71_india_near_duplicates.py"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, KAGGLE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


d = load("nd71_t", "71_india_near_duplicates.py")


def picture(seed, size=180):
    rng = np.random.default_rng(seed)
    big = cv2.resize(rng.integers(0, 256, (24, 24, 3), dtype=np.uint8), (size + 20, size + 20), interpolation=cv2.INTER_CUBIC)
    return cv2.add(big, rng.integers(0, 12, big.shape, dtype=np.uint8))


def crop(img, shift=0, size=180):
    return img[5:5 + size, 5 + shift:5 + shift + size]


def save(path, img, quality=95):
    assert cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, quality])


@pytest.fixture
def small(tmp_path, monkeypatch):
    base = tmp_path / "input" / "datasets" / "x" / "India" / "India" / "train"
    img_dir, xml_dir = base / "images", base / "annotations" / "xmls"
    img_dir.mkdir(parents=True), xml_dir.mkdir(parents=True)
    names = [f"India_{i:06d}" for i in range(100)]
    split = d.make_split(names)
    for k, s in enumerate(names):
        (xml_dir / f"{s}.xml").write_text("<annotation/>")
        save(img_dir / f"{s}.jpg", crop(picture(k)))
    save(img_dir / "India_999999.jpg", crop(picture(999)))
    monkeypatch.setattr(d, "INPUT", tmp_path / "input")
    monkeypatch.setattr(d, "WORK", tmp_path / "work")
    monkeypatch.setattr(d, "EXPECTED_IMAGES", {"train": 80, "val": 10, "test": 10})
    monkeypatch.setattr(d, "SPLIT_ID", d.split_hash(split)[:16])
    monkeypatch.setattr(d, "CUTOFF", None)
    monkeypatch.setattr(d, "LOOSE_CUTOFF", None)
    return dict(img=img_dir, split=split, seed={s: k for k, s in enumerate(names)}, work=tmp_path / "work")


def rows_in(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8"))))


def test_split_is_the_one_used_in_training():
    t5 = load("compare05_nd", "05_compare_detectors.py")
    stems = [f"India_{i:06d}" for i in range(7706)]
    s = d.make_split(stems)
    assert s == t5.make_split(stems) and d.split_hash(s) == t5.split_hash(s)
    assert {k: len(v) for k, v in s.items()} == d.EXPECTED_IMAGES == t5.EXPECTED_IMAGES
    assert d.SPLIT_ID == t5.SPLIT_ID == N.SPLIT_ID


def test_constants_match_the_module():
    for name in ("CUTOFF", "LOOSE_CUTOFF", "HASH_LIMIT", "SEED", "GREY_SIZE", "BLUR", "HASH_SIZE", "BIN_EDGES", "PAIRS_PER_BIN"):
        assert getattr(d, name) == getattr(N, name), name


def test_notebook_holds_the_script_and_no_comments():
    text = SCRIPT.read_text(encoding="utf-8")
    nb = json.loads((KAGGLE / "71_india_near_duplicates.ipynb").read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 1 and "".join(nb["cells"][0]["source"]) == text
    for path in (SCRIPT, ROOT / "irat" / "near_duplicates.py"):
        assert not [t for t in tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline) if t.type == tokenize.COMMENT]


def test_grey_vector_ignores_brightness_and_contrast_and_blank_is_zero():
    g = cv2.cvtColor(crop(picture(1)), cv2.COLOR_BGR2GRAY)
    v = d.grey_vector(g)
    assert np.isclose(np.linalg.norm(v), 1.0, atol=1e-5)
    assert float(v @ d.grey_vector((g * 0.6 + 40).astype(np.uint8))) > 0.98
    assert float(v @ d.grey_vector(cv2.cvtColor(crop(picture(2)), cv2.COLOR_BGR2GRAY))) < 0.4
    blank = d.grey_vector(np.full((50, 50), 90, np.uint8))
    assert not blank.any() and np.isfinite(blank).all()


def test_picture_hash_on_a_ramp():
    ramp = np.tile(np.arange(170, dtype=np.uint8), (160, 1))
    assert d.picture_hash(ramp).all() and d.picture_hash(ramp).size == d.HASH_SIZE ** 2
    assert not d.picture_hash(ramp[:, ::-1].copy()).any()


@pytest.mark.parametrize("block", [1, 3, 64])
@pytest.mark.parametrize("same", [True, False])
def test_close_pairs_equals_comparing_one_by_one(monkeypatch, block, same):
    monkeypatch.setattr(d, "BLOCK", block)
    rng = np.random.default_rng(0)
    make = lambda n: dict(grey=(lambda x: x / np.linalg.norm(x, axis=1, keepdims=True))(rng.normal(size=(n, 5))).astype(np.float32), hash=rng.random((n, 16)) > 0.5)
    a = make(11)
    b = a if same else make(7)
    i, j, score, bits = d.close_pairs(a, b, 0.3, same)
    want = {}
    for x in range(len(a["grey"])):
        for y in range(len(b["grey"])):
            s = float(np.dot(a["grey"][x], b["grey"][y]))
            if s >= 0.3 and (not same or y > x):
                want[(x, y)] = (s, int(sum(p != q for p, q in zip(a["hash"][x], b["hash"][y]))))
    got = {(int(x), int(y)): (float(s), int(h)) for x, y, s, h in zip(i, j, score, bits)}
    assert got.keys() == want.keys() and len(want) > 3
    assert all(abs(got[k][0] - want[k][0]) < 1e-5 and got[k][1] == want[k][1] for k in want)


def test_identical_pairs():
    a, b = dict(sha=["p", "q", "p"]), dict(sha=["q", "p", "z"])
    assert d.identical_pairs(a, b) == [(0, 1), (1, 0), (2, 1)]
    assert d.identical_pairs(a, a, same=True) == [(0, 2)]


def test_bins_start_at_their_edge():
    assert d.bin_of([0.40, 0.4499, 0.45, 0.9499, 0.95, 1.0]).tolist() == [0, 0, 1, 10, 11, 11]


def test_pick_pairs_uses_each_image_once():
    i, j = np.array([0, 0, 0, 1, 4]), np.array([1, 2, 3, 2, 5])
    for seed in range(20):
        k = d.pick_pairs(i, j, 12, random.Random(seed))
        used = [int(x) for q in k for x in (i[q], j[q])]
        assert len(used) == len(set(used)) and 4 in used
    assert len(d.pick_pairs(i, j, 1, random.Random(0))) == 1


def test_number_gap():
    assert d.number_gap("India_000120", "India_000123") == 3 and d.number_gap("abc", "India_1") == ""


def test_cutoff_rule():
    v = [(0.95, "same")] * 12 + [(0.85, "same")] * 11 + [(0.85, "different")] + [(0.80, "same")] * 7 + [(0.80, "different")] * 5
    v += [(0.75, "same")] * 5 + [(0.75, "different")] * 7 + [(0.70, "same")] * 12
    assert N.choose_cutoffs(v) == (0.85, 0.80)
    assert N.choose_cutoffs([(0.95, "different")]) == (None, None)
    assert N.choose_cutoffs([]) == (None, None)
    for wrong in ((0.95, "maybe"), (0.93, "same"), (0.95, "")):
        with pytest.raises(ValueError):
            N.choose_cutoffs([wrong])


def test_first_run_opens_only_train_images(small, capsys):
    s = small["split"]
    save(small["img"] / f"{s['train'][1]}.jpg", crop(picture(small["seed"][s["train"][0]]), shift=2))
    (small["img"] / f"{s['train'][3]}.jpg").write_bytes((small["img"] / f"{s['train'][2]}.jpg").read_bytes())
    for name in s["val"] + s["test"]:
        (small["img"] / f"{name}.jpg").write_bytes(b"not a picture")
    d.main()
    text = capsys.readouterr().out
    assert "ALL CHECKS PASSED" in text and "RUN 1 OF 2" in text
    with zipfile.ZipFile(small["work"] / "near_dup_71_look.zip") as z:
        key, info, verdicts = rows_in(z, "key_71.csv"), json.loads(z.read("summary_71.json")), rows_in(z, "verdicts_71.csv")
        assert len([n for n in z.namelist() if n.endswith(".jpg")]) == -(-len(key) // d.SHEET_PAIRS)
    assert info["byte_identical_train_pairs"] == 1 and info["pairs_compared"] == 80 * 79 // 2 and info["train_images"] == 80
    top = {frozenset((r["image_a"], r["image_b"])) for r in key if float(r["score"]) >= 0.8}
    assert top == {frozenset(s["train"][:2]), frozenset(s["train"][2:4])}
    assert {r["image_a"] for r in key} | {r["image_b"] for r in key} <= set(s["train"])
    assert [v["pair"] for v in verdicts] == [r["pair"] for r in key] and not any(v["verdict"] for v in verdicts)


def test_second_run_counts_planted_copies(small, monkeypatch, capsys):
    s, img, seed = small["split"], small["img"], small["seed"]
    path = lambda name: img / f"{name}.jpg"
    path(s["test"][0]).write_bytes(path(s["train"][0]).read_bytes())
    save(path(s["test"][1]), crop(picture(seed[s["train"][1]])), quality=60)
    save(path(s["test"][2]), crop(picture(seed[s["train"][2]]), shift=2))
    save(path(s["val"][0]), crop(picture(seed[s["train"][3]])), quality=60)
    save(path(s["train"][4]), crop(picture(seed[s["train"][3]])), quality=70)
    path(s["test"][3]).write_bytes(path(s["val"][1]).read_bytes())
    monkeypatch.setattr(d, "CUTOFF", 0.80)
    monkeypatch.setattr(d, "LOOSE_CUTOFF", 0.60)
    d.main()
    text = capsys.readouterr().out
    assert "ALL CHECKS PASSED" in text and "NUMBER TO LOOK FOR: 3 of the 10 test images" in text and "validation: 1 of 10" in text
    with zipfile.ZipFile(small["work"] / "near_dup_71_count.zip") as z:
        counts = {(r["part"], r["other_part"]): r for r in rows_in(z, "counts_71.csv")}
        near = [r for r in rows_in(z, "images_71.csv") if r["main"] == "1"]
        pairs = [r for r in rows_in(z, "pairs_71.csv") if r["main"] == "1"]
        assert any("test_train_main" in n for n in z.namelist())
    assert [(k, int(r["byte_identical"]), int(r["main"])) for k, r in counts.items()] == [(("test", "train"), 1, 3), (("val", "train"), 0, 1), (("test", "val"), 1, 1)]
    assert {(r["image"], r["other_image"]) for r in near if r["other_part"] == "train" and r["part"] == "test"} == {(s["test"][k], s["train"][k]) for k in range(3)}
    assert {(r["image"], r["other_image"]) for r in pairs if r["part"] == "val"} == {(s["val"][0], s["train"][3]), (s["val"][0], s["train"][4])}


def test_second_run_says_when_the_hash_misses_a_pair(small, monkeypatch, capsys):
    s = small["split"]
    save(small["img"] / f"{s['test'][2]}.jpg", crop(picture(small["seed"][s["train"][2]]), shift=2))
    monkeypatch.setattr(d, "CUTOFF", 0.80)
    monkeypatch.setattr(d, "LOOSE_CUTOFF", 0.60)
    monkeypatch.setattr(d, "HASH_LIMIT", 0)
    d.main()
    text = capsys.readouterr().out
    assert "PROBLEM  1 images have a pair above the cut-off that the picture hash missed" in text and "ALL CHECKS PASSED" not in text


def test_blank_copies_are_found_by_file_and_reported(small, monkeypatch, capsys):
    s = small["split"]
    for name in (s["test"][0], s["train"][0]):
        save(small["img"] / f"{name}.jpg", np.full((180, 180, 3), 128, np.uint8))
    monkeypatch.setattr(d, "CUTOFF", 0.80)
    monkeypatch.setattr(d, "LOOSE_CUTOFF", 0.60)
    d.main()
    text = capsys.readouterr().out
    assert "PROBLEM  2 blank images" in text and "NUMBER TO LOOK FOR: 1 of the 10 test images" in text


def test_wrong_split_stops_before_any_image_is_opened(small, monkeypatch):
    monkeypatch.setattr(d, "SPLIT_ID", "ce7bd7818deff77b")
    monkeypatch.setattr(d, "read_one", lambda p: pytest.fail("an image was opened"))
    with pytest.raises(SystemExit, match="not the one used in training"):
        d.main()


def test_stops_on_missing_input_broken_image_and_half_set_cutoffs(small, monkeypatch, tmp_path):
    (small["img"] / f"{small['split']['train'][5]}.jpg").write_bytes(b"")
    with pytest.raises(SystemExit, match="cannot be opened"):
        d.main()
    monkeypatch.setattr(d, "CUTOFF", 0.8)
    with pytest.raises(SystemExit, match="both cut-offs"):
        d.main()
    monkeypatch.setattr(d, "LOOSE_CUTOFF", 0.9)
    with pytest.raises(SystemExit, match="must satisfy"):
        d.main()
    (tmp_path / "empty").mkdir()
    monkeypatch.setattr(d, "INPUT", tmp_path / "empty")
    with pytest.raises(SystemExit, match="Add the input"):
        d.main()

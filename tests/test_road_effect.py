import csv
import gzip
import hashlib
import importlib.util
import io
import json
import os
import random
import sys
import tokenize
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import road_effect as E
from irat import road_matches as R

KAGGLE = ROOT / "scripts" / "kaggle"
SCRIPT = KAGGLE / "72_road_effect.py"
RUN71 = ROOT / "results" / "phase9_71b_same_road"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, KAGGLE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


d = load("re72_t", "72_road_effect.py")
XML = ("<annotation><size><width>200</width><height>100</height></size>"
       "<object><name>D40</name><bndbox><xmin>20</xmin><ymin>10</ymin><xmax>60</xmax><ymax>30</ymax></bndbox></object>"
       "<object><name>D44</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>9</xmax><ymax>9</ymax></bndbox></object></annotation>")


@pytest.fixture(scope="module")
def pairs():
    return list(csv.DictReader(io.StringIO(gzip.decompress((RUN71 / "run2_pairs_71b.csv.gz").read_bytes()).decode("utf-8"))))


def fake_kept(seed, images=40, skill=0.6):
    rng = np.random.default_rng(seed)
    kept = {}
    for k in range(images):
        truth = np.random.default_rng(1000 + k).integers(0, 3, np.random.default_rng(k).integers(0, 4))
        n = int(rng.integers(0, 9))
        cls = rng.integers(0, 3, n)
        kept[f"India_{k:06d}"] = dict(hit=(rng.random(n) < skill) & np.isin(cls, truth), conf=rng.random(n).astype(np.float32), cls=cls.astype(np.int8), truth=truth.astype(np.int8))
    return kept


def test_removal_limit_comes_from_the_judged_train_pairs():
    verdicts = {r["pair"]: r["verdict"] for r in csv.DictReader(open(ROOT / "data" / "reference" / "same_road_verdicts_71b.csv", encoding="utf-8"))}
    key = [r for r in csv.DictReader(open(RUN71 / "key_71b.csv", encoding="utf-8")) if r["kind"] == "matches"]
    assert E.removal_limit([(int(r["matches"]), verdicts[r["pair"]]) for r in key], R.MATCH_EDGES) == E.REMOVE_FROM == 20
    assert E.removal_limit([(9, "same"), (25, "different"), (60, "same")], [8, 20, 50]) == 50
    assert E.removal_limit([(60, "different")], [8, 20, 50]) is None


def test_lists_in_the_script_equal_the_saved_result(pairs):
    linked, t50, t20 = d.names_in(d.LINKED_TRAIN), d.names_in(d.TEST_50), d.names_in(d.TEST_20)
    assert linked == E.linked_train_images(pairs) and t50 == E.test_images_with_a_match(pairs, 50) and t20 == E.test_images_with_a_match(pairs, 20)
    assert [len(linked), len(t50), len(t20)] == list(d.EXPECTED_LISTS.values())
    left = [r for r in pairs if r["part"] == "test" and r["other_part"] == "train" and r["other_image"] not in linked]
    assert left and max(int(r["matches"]) for r in left) < 20
    assert d.names_in(E.as_bits(["India_000003", "India_000010"])) == {"India_000003", "India_000010"}


def test_same_split_labels_and_settings_as_the_first_training():
    t4 = load("train04_re", "04_train_detectors.py")
    stems = [f"India_{i:06d}" for i in range(7706)]
    s = d.make_split(stems)
    assert s == t4.make_split(stems) and d.split_hash(s) == t4.split_hash(s) and {k: len(v) for k, v in s.items()} == d.EXPECTED_IMAGES
    assert d.to_yolo(XML) == t4.to_yolo(XML) == ["2 0.200000 0.200000 0.200000 0.200000"]
    with pytest.raises(ValueError):
        d.to_yolo(XML.replace("<width>200", "<width>0"))
    first = {**t4.COMMON, **t4.MODELS["yolo11s"]}
    assert first.pop("seed") == d.SEEDS[0] == 0
    assert first == d.SETTINGS and (t4.FULL_EPOCHS, t4.ULTRALYTICS, t4.SPLIT_ID) == (d.EPOCHS, d.ULTRALYTICS, d.SPLIT_ID == E.SPLIT_ID and d.SPLIT_ID)
    assert (d.REMOVE_FROM, d.SHARED_FROM, d.SEEDS, d.RESAMPLES) == (E.REMOVE_FROM, E.SHARED_FROM, E.SEEDS, E.RESAMPLES)


def test_notebook_holds_the_script_and_no_comments():
    text = SCRIPT.read_text(encoding="utf-8")
    nb = json.loads((KAGGLE / "72_road_effect.ipynb").read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 1 and "".join(nb["cells"][0]["source"]) == text
    for path in (SCRIPT, ROOT / "irat" / "road_effect.py"):
        assert not [t for t in tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline) if t.type == tokenize.COMMENT]


def test_random_set_has_the_same_size_and_the_same_boxes():
    rng = random.Random(3)
    train = [f"India_{k:06d}" for k in range(600)]
    classes = {s: [rng.randrange(3) for _ in range(rng.randrange(4))] for s in train}
    linked = set(train[:90]) | {s for s in train if 2 in classes[s]}
    kind = lambda s: tuple(classes[s].count(c) for c in range(3))
    draws = []
    for seed in range(5):
        arms = d.arm_images({"train": train}, linked, classes, seed)
        gone = set(train) - set(arms["random"])
        assert set(arms["separated"]) == set(train) - linked and len(arms["random"]) == len(arms["separated"])
        assert d.boxes_by_type(arms["random"], classes) == d.boxes_by_type(arms["separated"], classes)
        assert Counter(map(kind, gone)) == Counter(map(kind, linked)) and arms == d.arm_images({"train": train}, linked, classes, seed)
        draws.append(frozenset(gone))
    assert len(set(draws)) == 5


def test_arm_check_stops_on_a_leak(monkeypatch):
    monkeypatch.setattr(d, "problems", [])
    split = {"train": ["a", "b", "c", "e"], "val": ["v"], "test": ["t"]}
    classes = {"a": [2], "b": [], "c": [2], "e": [0], "t": [2], "v": []}
    d.check_arms({"separated": ["b", "c"], "random": ["a", "b"]}, split, {"a", "e"}, classes, 0)
    with pytest.raises(SystemExit, match="train set is wrong"):
        d.check_arms({"separated": ["b", "c"], "random": ["b", "e"]}, split, {"a", "e"}, classes, 0)
    for arms in ({"separated": ["a", "c"], "random": ["a", "b"]}, {"separated": ["b", "t"], "random": ["a", "b"]}, {"separated": ["b", "c"], "random": ["a", "v"]}, {"separated": ["b", "c"], "random": ["a"]}, {"separated": ["b", "b"], "random": ["a", "c"]}):
        with pytest.raises(SystemExit, match="train set is wrong"):
            d.check_arms(arms, split, {"a", "e"}, classes, 0)


def test_training_folder_is_checked_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "problems", [])
    folder = tmp_path / "images" / "train"
    folder.mkdir(parents=True)
    for s in ("a", "b"):
        (folder / f"{s}.jpg").write_bytes(b"")
    d.check_folder(tmp_path / "dataset.yaml", ["a", "b"], {"c"}, "x")
    for stems, forbidden in ((["a"], set()), (["a", "b", "c"], set()), (["a", "b"], {"b"})):
        with pytest.raises(RuntimeError, match="wrong training folder"):
            d.check_folder(tmp_path / "dataset.yaml", stems, forbidden, "x")


class TwoGpus:
    def __init__(self):
        self.started, self.count = False, None

    def device_count(self):
        if self.count is None:
            seen = os.environ.get("CUDA_VISIBLE_DEVICES")
            now = 2 if seen is None else len([x for x in seen.split(",") if x])
            if not self.started:
                return now
            self.count = now
        return self.count

    def init(self):
        self.started = True
        self.device_count()

    def is_available(self):
        return self.device_count() > 0

    def get_device_properties(self, index):
        self.init()
        return type("P", (), dict(name="Tesla T4", total_memory=16 * 2 ** 30))()


@pytest.fixture
def two_gpus(monkeypatch):
    torch = pytest.importorskip("torch")
    tools = pytest.importorskip("ultralytics.utils.torch_utils")
    fake = TwoGpus()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "x")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    for name in ("device_count", "init", "is_available", "get_device_properties"):
        monkeypatch.setattr(torch.cuda, name, getattr(fake, name))
    if hasattr(tools.get_gpu_info, "cache_clear"):
        tools.get_gpu_info.cache_clear()
    return lambda device: tools.select_device(device, verbose=False)


def test_scoring_first_hides_the_second_gpu_as_on_28_december(two_gpus):
    two_gpus(0)
    with pytest.raises(ValueError, match="Invalid CUDA 'device=0,1' requested"):
        two_gpus([0, 1])


def test_claimed_gpus_stay_visible_between_scoring_and_training(two_gpus):
    d.claim_gpus()
    for device in (0, [0, 1], 0, [0, 1], 0):
        two_gpus(device)
        if device != 0:
            assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_stops_when_only_one_gpu_is_there(two_gpus, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(SystemExit, match="GPU T4 x2"):
        d.claim_gpus()


def test_gpus_are_claimed_before_anything_else(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    here, order = Path.cwd(), []
    monkeypatch.setattr(d, "WORK", tmp_path / "work")
    monkeypatch.setattr(d, "TMP", tmp_path / "tmp")
    monkeypatch.setattr(d, "get_library", lambda: "x")
    monkeypatch.setattr(d, "claim_gpus", lambda: order.append("claim"))
    monkeypatch.setattr(d, "find_inputs", lambda: order.append("inputs") or sys.exit("enough"))
    try:
        with pytest.raises(SystemExit, match="enough"):
            d.main()
    finally:
        os.chdir(here)
    assert order == ["claim", "inputs"]


def test_a_failed_rehearsal_stops_before_the_real_training(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "problems", [])
    monkeypatch.setattr(d, "TMP", tmp_path)
    monkeypatch.setattr(d, "RESAMPLES", 5)
    kept, calls = fake_kept(1), []
    monkeypatch.setattr(d, "score", lambda w, pool, part, name: (dict(map50=d.ORIGINAL["val"][0], map50_95=d.ORIGINAL["val"][1]), kept))
    monkeypatch.setattr(d, "make_dataset", lambda pool, files, stems, name: tmp_path / name / "dataset.yaml")
    monkeypatch.setattr(d, "check_folder", lambda *a: None)
    monkeypatch.setattr(d, "train", lambda yaml, name, seed, out, epochs: calls.append((name, epochs)))
    split = {"train": ["a"], "val": ["v"], "test": ["t"]}
    d.rehearse("w", tmp_path, {}, split)
    assert calls == [("rehearsal_1", 1), ("rehearsal_2", 1)]

    def second_fails(yaml, name, seed, out, epochs):
        if name == "rehearsal_2":
            raise ValueError("Invalid CUDA")
    monkeypatch.setattr(d, "train", second_fails)
    with pytest.raises(SystemExit, match="before the real training"):
        d.rehearse("w", tmp_path, {}, split)


def test_average_precision_by_hand():
    assert d.average_precision(np.array([1.0]), np.array([1.0])) == pytest.approx(0.995, abs=0.006)
    one = dict(hit=np.array([True, False]), conf=np.array([0.9, 0.8]), cls=np.array([2, 2]), truth=np.array([2]))
    nothing = dict(hit=np.zeros(0, bool), conf=np.zeros(0), cls=np.zeros(0), truth=np.array([2]))
    assert d.map50(d.gather({"a": one}, ["a"])) == pytest.approx(99.5, abs=0.6)
    assert d.map50(d.gather({"a": one, "b": nothing}, ["a", "b"])) == pytest.approx(100 * (0.5 + 0.5 * 0.5 / 2), abs=0.6)
    assert d.map50(d.gather({"b": nothing}, ["b"])) == 0
    assert np.isnan(d.map50(d.gather({"a": one}, ["a"]), [0]))


@pytest.mark.parametrize("seed", range(4))
def test_map50_equals_the_library_on_all_images_and_on_a_part(seed):
    metrics = pytest.importorskip("ultralytics.utils.metrics")
    kept = fake_kept(seed)
    stems = sorted(kept)
    keep = np.random.default_rng(seed).random(len(stems)) < 0.5

    def library(names):
        rows = [kept[s] for s in names]
        out = metrics.ap_per_class(np.concatenate([r["hit"] for r in rows])[:, None].astype(float), np.concatenate([r["conf"] for r in rows]), np.concatenate([r["cls"] for r in rows]), np.concatenate([r["truth"] for r in rows]))
        return 100 * out[5][:, 0].mean()

    assert d.map50(d.gather(kept, stems)) == pytest.approx(library(stems), abs=1e-6)
    part = [s for s, k in zip(stems, keep) if k]
    assert d.map50(d.gather(kept, part)) == pytest.approx(library(part), abs=1e-6)
    assert d.map50(d.gather(kept, stems), keep.astype(int)) == pytest.approx(library(part), abs=1e-6)


def test_compare_finds_a_real_gap_and_pairs_the_images(monkeypatch):
    monkeypatch.setattr(d, "RESAMPLES", 300)
    good, bad = {s: fake_kept(s, 150, 0.95) for s in (0, 1)}, {s: fake_kept(s, 150, 0.35) for s in (0, 1)}
    stems = sorted(good[0])
    kept = {**{("random", s): good[s] for s in good}, **{("separated", s): bad[s] for s in bad}}
    row = d.compare(kept, stems, (0, 1))
    assert row["low"] > 0 and row["low"] < row["gap"] < row["high"] and row["gap"] == pytest.approx(np.mean(row["gaps"])) == pytest.approx(row["random"] - row["separated"])
    assert row["images"] == 150 and row["boxes"] == sum(len(v["truth"]) for v in good[0].values()) and d.verdict(row) == "SEEN ROADS RAISE THE SCORE"
    swapped = {(d.ARMS[1 - d.ARMS.index(a)], s): v for (a, s), v in kept.items()}
    assert d.compare(swapped, stems, (0, 1))["gap"] == pytest.approx(-row["gap"]) and d.verdict(d.compare(swapped, stems, (0, 1))).startswith("UNEXPECTED")
    same = d.compare({(a, 0): good[0] for a in d.ARMS}, stems, (0,))
    assert same["gap"] == same["low"] == same["high"] == 0 and d.verdict(same) == "NO CLEAR EFFECT FOUND"


def test_verdict_needs_the_interval_and_every_seed():
    row = lambda low, high, *gaps: dict(low=low, high=high, gaps=list(gaps))
    assert d.verdict(row(0.1, 4, 3, 1)) == "SEEN ROADS RAISE THE SCORE"
    assert d.verdict(row(0.1, 4, 5, -0.2)) == d.verdict(row(-0.1, 4, 3, 1)) == d.verdict(row(-4, -0.1, -5, 0.2)) == "NO CLEAR EFFECT FOUND"
    assert d.verdict(row(-4, -0.1, -3, -1)).startswith("UNEXPECTED")


def test_saved_boxes_can_be_read_back(tmp_path):
    kept = fake_kept(7)
    d.save_images(tmp_path / "x.npz", kept)
    z = np.load(tmp_path / "x.npz")
    ends, truths = np.cumsum(z["boxes"]), np.cumsum(z["truths"])
    for k, s in enumerate(z["stems"]):
        a, b = ends[k] - z["boxes"][k], truths[k] - z["truths"][k]
        for name in ("hit", "conf", "cls"):
            assert np.array_equal(z[name][a:ends[k]], kept[str(s)][name])
        assert np.array_equal(z["truth"][b:truths[k]], kept[str(s)]["truth"])


def test_missing_inputs_stop_with_the_name_to_add(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "INPUT", tmp_path)
    with pytest.raises(SystemExit, match="intelligent-road-quality-assessment-dataset"):
        d.find_inputs()
    (tmp_path / "India" / "train" / "annotations" / "xmls").mkdir(parents=True)
    (tmp_path / "best.pt").write_bytes(b"another model")
    with pytest.raises(SystemExit, match="irat-04-train-yolo11s"):
        d.find_inputs()
    monkeypatch.setattr(d, "ORIGINAL_SHA", hashlib.sha256(b"another model").hexdigest()[:16])
    assert d.find_inputs()[1] == tmp_path / "best.pt"


@pytest.mark.skipif(not os.environ.get("IRAT_SLOW"), reason="trains five tiny models: set IRAT_SLOW=1")
def test_the_whole_run_on_a_tiny_dataset(tmp_path, monkeypatch, capsys):
    cv2 = pytest.importorskip("cv2")
    ultralytics = pytest.importorskip("ultralytics")
    here = Path.cwd()
    base = tmp_path / "input" / "ds" / "India" / "train"
    img, xml = base / "images", base / "annotations" / "xmls"
    img.mkdir(parents=True), xml.mkdir(parents=True)
    names, rng = [f"India_{k:06d}" for k in range(80)], np.random.default_rng(0)
    boxes = {}
    for s in names:
        picture, text, boxes[s] = np.full((96, 96, 3), 120, np.uint8), "", 0
        for _ in range(int(rng.integers(0, 3))):
            c, x, y = int(rng.integers(0, 3)), int(rng.integers(0, 60)), int(rng.integers(0, 60))
            cv2.rectangle(picture, (x, y), (x + 30, y + 30), [(255, 0, 0), (0, 255, 0), (0, 0, 255)][c], -1)
            text += f"<object><name>{['D00', 'D20', 'D40'][c]}</name><bndbox><xmin>{x}</xmin><ymin>{y}</ymin><xmax>{x + 30}</xmax><ymax>{y + 30}</ymax></bndbox></object>"
            boxes[s] += 1
        cv2.imwrite(str(img / f"{s}.jpg"), picture)
        (xml / f"{s}.xml").write_text(f"<annotation><size><width>96</width><height>96</height></size>{text}</annotation>")
    split = d.make_split(names)
    model = tmp_path / "yolo11n.yaml"
    model.write_text(next(Path(ultralytics.__file__).parent.rglob("yolo11.yaml")).read_text())
    small = dict(imgsz=64, batch=8, workers=0, optimizer="auto", plots=False)
    for name, value in dict(INPUT=tmp_path / "input", WORK=tmp_path / "work", TMP=tmp_path / "tmp", START_WEIGHTS=str(model), DEVICE="cpu", EPOCHS=2, IMG_SIZE=64, SETTINGS=small, TOLERANCE=100, RESAMPLES=20,
                            EXPECTED_IMAGES={k: len(v) for k, v in split.items()}, EXPECTED_BOXES={k: sum(boxes[s] for s in v) for k, v in split.items()}, SPLIT_ID=d.split_hash(split)[:16],
                            REHEARSAL_IMAGES=8, LINKED_TRAIN=E.as_bits(split["train"][:20]), TEST_50=E.as_bits(split["test"][:4]), TEST_20=E.as_bits(split["test"][:6]),
                            EXPECTED_LISTS=dict(zip(d.EXPECTED_LISTS, (20, 4, 6)))).items():
        monkeypatch.setattr(d, name, value)
    try:
        (tmp_path / "work").mkdir(), (tmp_path / "tmp").mkdir()
        os.chdir(tmp_path / "tmp")
        yaml = tmp_path / "first" / "dataset.yaml"
        pool, files, _, _, _ = d.prepare_pool(xml)
        d.train(d.make_dataset(pool, files, split["train"], "first"), "first", 0, tmp_path / "first")
        weights = (tmp_path / "first" / "first" / "weights" / "best.pt").read_bytes()
        (tmp_path / "input" / "notebook").mkdir()
        (tmp_path / "input" / "notebook" / "best.pt").write_bytes(weights)
        monkeypatch.setattr(d, "ORIGINAL_SHA", hashlib.sha256(weights).hexdigest()[:16])
        d.main()
    finally:
        os.chdir(here)
    text = capsys.readouterr().out
    print(text[text.index("SUMMARY (72)"):])
    assert text.count("holds exactly the planned 44 images") == 4 and text.count("same boxes per damage type") == 2
    assert text.index("rehearsal_2: 1 of 1 epochs finished") < text.index("REHEARSAL PASSED") < text.index("separated_seed0: the training folder")
    assert all(f"{arm}_seed{seed}: 2 of 2 epochs finished" in text for arm in d.ARMS for seed in d.SEEDS)
    assert "ALL CHECKS PASSED" in text and "VERDICT: " in text and "NUMBER TO LOOK FOR: gap" in text
    with zipfile.ZipFile(tmp_path / "work" / "road_effect_72.zip") as z:
        info = json.loads(z.read("summary_72.json"))
        assert len([n for n in z.namelist() if n.startswith("test_boxes_")]) == 5 and not [n for n in z.namelist() if n.endswith(".pt")]
    assert info["seeds_done"] == [0, 1] and len(info["scores"]) == 9 and [r["images"] for r in info["gaps"]] == [8, 4, 2, 2]
    assert {(r["images"], r["linked_images"] == 0) for r in info["train_sets"] if r["train_set"] == "separated"} == {(44, True)}

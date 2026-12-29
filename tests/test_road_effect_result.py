import csv
import gzip
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import road_effect as E

SAVED = ROOT / "results" / "phase9_72_road_effect"
PAIRS = ROOT / "results" / "phase9_71b_same_road" / "run2_pairs_71b.csv.gz"
RUNS = [f"{arm}_seed{seed}" for arm in ("separated", "random") for seed in E.SEEDS]

spec = importlib.util.spec_from_file_location("road_effect_72", ROOT / "scripts" / "kaggle" / "72_road_effect.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def boxes(name):
    with np.load(SAVED / f"test_boxes_{name}.npz") as saved:
        z = {k: saved[k] for k in saved.files}
    box_end, truth_end = np.cumsum(z["boxes"]), np.cumsum(z["truths"])
    kept = {}
    for k, stem in enumerate(z["stems"]):
        a, b = box_end[k] - z["boxes"][k], box_end[k]
        c, d = truth_end[k] - z["truths"][k], truth_end[k]
        kept[str(stem)] = dict(hit=z["hit"][a:b], conf=z["conf"][a:b], cls=z["cls"][a:b], truth=z["truth"][c:d])
    return kept


@pytest.fixture(scope="module")
def kept():
    return {(name.split("_seed")[0], int(name[-1])): boxes(name) for name in RUNS}


@pytest.fixture(scope="module")
def summary():
    return json.loads((SAVED / "summary_72.json").read_text())


@pytest.fixture(scope="module")
def pairs():
    with gzip.open(PAIRS, "rt", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["part"] == "test" and r["other_part"] == "train"]


@pytest.mark.parametrize("name", RUNS)
def test_only_the_validation_loss_became_nan_and_only_in_the_first_two_epochs(name):
    log = S.read_log(SAVED / f"history_{name}.csv")
    assert [int(r["epoch"]) for r in log] == list(range(1, 101))
    for r in log:
        assert all(math.isfinite(v) for k, v in r.items() if not k.startswith("val/"))
        if r["epoch"] > 2:
            assert all(math.isfinite(v) for v in r.values())


@pytest.mark.parametrize("name", RUNS)
def test_no_epoch_was_repeated(name):
    times = np.array([r["time"] for r in S.read_log(SAVED / f"history_{name}.csv")])
    steps = np.diff(times)
    assert steps.min() > 0 and steps.max() < 1.5 * np.median(steps)


def test_scores_follow_from_the_saved_boxes(kept, summary):
    saved = {(r["train_set"], r["seed"]): r["map50"] for r in summary["scores"] if r["weights"] == "best"}
    for key, images in kept.items():
        assert len(images) == 772
        assert S.map50(S.gather(images, sorted(images))) == pytest.approx(saved[key], abs=1e-6)
    images = boxes("original")
    assert S.map50(S.gather(images, sorted(images))) == pytest.approx(45.76, abs=0.01)


def test_gap_interval_and_verdict_follow_from_the_saved_boxes(kept, summary):
    row = S.compare(kept, list(kept[("random", 0)]), list(E.SEEDS))
    saved = summary["gaps"][0]
    for key in ("images", "boxes", "separated", "random", "gap", "low", "high"):
        assert row[key] == pytest.approx(saved[key], abs=1e-6)
    assert round(row["gap"], 2) == 2.49
    assert S.verdict(row) == summary["verdict"] == "SEEN ROADS RAISE THE SCORE"


def test_no_test_image_and_no_linked_image_was_trained_on(kept, pairs):
    lists = json.loads((SAVED / "train_lists_72.json").read_text())
    test = set(kept[("random", 0)])
    linked = {Path(n).stem for n in E.linked_train_images(pairs)}
    assert len(linked) == 2642
    expected = {"separated_seed0": 0, "separated_seed1": 0, "random_seed0": 1506, "random_seed1": 1516}
    for name in RUNS:
        used = {Path(n).stem for n in lists[name]}
        assert len(used) == 3522 and not used & test
        assert len(used & linked) == expected[name]

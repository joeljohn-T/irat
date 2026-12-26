import io
import sys
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import post_checks as K

card = K.load("test68_07", "kaggle", "07_card_check.py")
grades = K.load("test68_09", "09_severity_grades.py")
SAVED = C.RESULTS / "phase9_68_severity_fusion" / "results_68.csv"


def test_focal_length_of_the_cut_out_and_its_height_of_view():
    assert K.focal_px(90, 200, 1) == pytest.approx(100)
    assert K.focal_px(90, 200, 0.5) == pytest.approx(50)
    assert K.focal_px(K.FOV_WIDE_DEG, K.SENSOR_W, 480 / K.SENSOR_H) == pytest.approx(K.FX_NEW, abs=0.5)
    assert K.view_deg(200, 100) == pytest.approx(90)
    assert (round(K.view_deg(480, 462), 1), round(K.view_deg(480, 616), 1)) == (54.9, 42.6)
    for wrong in ((0, 200, 1), (180, 200, 1), (90, 0, 1), (90, 200, 0)):
        with pytest.raises(ValueError):
            K.focal_px(*wrong)
    with pytest.raises(ValueError):
        K.view_deg(200, 0)


def test_flat_road_reads_this_much_by_the_depth_method_itself():
    rng = np.random.default_rng(0)
    points = np.column_stack([rng.uniform(-1, 1, 40000), 1.5 + rng.normal(0, 0.006, 40000), rng.uniform(6, 9, 40000)])
    normal, d, noise = card.fit_road_plane(points)
    read = np.percentile(card.depth_below(points, normal, d), card.DEPTH_PCTL)
    assert read == pytest.approx(float(K.flat_level(noise)), rel=0.03)
    assert K.flat_level([0.0, 10.0]) == pytest.approx([0.0, 16.449], abs=0.001)


def test_interval_skips_empty_values():
    assert K.interval([*range(101), np.nan]) == pytest.approx((2.5, 97.5))
    assert all(np.isnan(x) for x in K.interval([np.nan]))


def test_group_interval_keeps_whole_groups_together():
    groups = np.repeat(np.arange(30), 20)
    values = np.repeat(np.random.default_rng(1).normal(0, 1, 30), 20)
    seen = []
    low, high = K.group_interval(groups, lambda i: (seen.append(i), values[i].mean())[1], runs=1000)
    assert all((np.bincount(groups[i], minlength=30) % 20 == 0).all() and len(i) == 600 for i in seen)
    error = values[::20].std() / np.sqrt(30)
    assert (high - low) / error == pytest.approx(3.92, rel=0.1)
    assert all(np.isnan(x) for x in K.group_interval(np.zeros(5), lambda i: 1.0))


def test_shuffling_keeps_or_breaks_the_noise_link():
    rng = np.random.default_rng(2)
    noise = rng.uniform(1, 10, 400)
    width, depth = noise * 50, noise * rng.uniform(1, 6, 400)
    kept = K.shuffled_interval(depth, noise, width, 0, grades.spearman, True, runs=200)
    broken = K.shuffled_interval(depth, noise, width, 0, grades.spearman, False, runs=200)
    assert kept[0] > 0.5 and broken[0] < 0 < broken[1] < 0.2
    with pytest.raises(ValueError):
        K.shuffled_interval([1.0], [0.0], [1.0], 2, grades.spearman, True)


def test_shuffling_applies_the_noise_cut():
    sizes = []
    K.shuffled_interval([1.0, 3.0, 5.0], [1.0, 1.0, 1.0], [1, 2, 3], 2, lambda a, b: sizes.append((sorted(a), len(b))) or 0.0, True, runs=5)
    assert sizes == [([3.0, 5.0], 2)] * 5


def test_spots_are_grouped_inside_one_drive_only():
    boxes = pd.DataFrame(dict(sequence=["a", "b", "a", "a", "b"], world_x=[0.0, 0.1, 0.2, 9.0, np.nan], world_y=[0.0] * 5, usable=[True] * 5), index=[3, 5, 7, 9, 11])
    boxes["spot"] = card.assign_spots(boxes[["world_x", "world_y"]].fillna(50).to_numpy(), 1.0)
    assert K.mixed_spots(boxes) == 1
    new = K.spots_per_drive(boxes, card.assign_spots, 1.0)
    assert new[3] == new[7] and len({new[3], new[5], new[9]}) == 3 and new[11] == -1
    assert K.mixed_spots(boxes.assign(spot=new)) == 0
    assert K.mixed_spots(boxes.assign(usable=[True, False, True, True, True])) == 0


def test_f1_and_the_gap_to_calling_everything_a_pothole():
    call, label = [1, 1, 0, 0], [1, 0, 1, 0]
    assert K.f1(call, label) == pytest.approx(0.5)
    assert K.f1([1] * 4, label) == pytest.approx(2 / 3)
    assert K.f1_gap(call, label) == pytest.approx(0.5 - 2 / 3)
    assert np.isnan(K.f1([0, 0], [0, 0]))


def test_auroc_compares_windows_of_the_same_session_only():
    score, label, group = [1, 2, 11, 12], [False, True, False, True], ["a", "a", "b", "b"]
    assert K.auroc_inside(score, label, group) == 1.0
    assert K.auroc_inside(score, [True, False, True, False], group) == 0.0
    assert K.auroc_inside([5, 5, 5, 5], label, group) == 0.5
    assert np.isnan(K.auroc_inside(score, [True] * 4, group))


def test_clear_boxes_stay_in_the_picture_and_off_the_potholes():
    taken = [(200.0, 150.0, 400.0, 300.0)]
    boxes = K.clear_boxes(np.random.default_rng(0), np.array([[50.0, 40.0], [120.0, 90.0]]), taken, 300, 640, 480)
    assert 100 < len(boxes) < 300
    assert all(x1 >= 0 and y1 >= 0 and x2 <= 640 and y2 <= 480 for x1, y1, x2, y2 in boxes)
    assert not any(x1 < 400 and x2 > 200 and y1 < 300 and y2 > 150 for x1, y1, x2, y2 in boxes)
    assert K.clear_boxes(np.random.default_rng(0), np.array([[640.0, 480.0]]), taken, 20, 640, 480) == []


@pytest.mark.parametrize("box,wanted", [((3, 3, 5, 5), True), ((0, 0, 9, 9), True), ((6, 2, 8, 4), False), ((0, 2, 1, 4), False), ((2, 6, 4, 8), False), ((2, 0, 4, 1), False)])
def test_boxes_beside_above_or_below_do_not_overlap(box, wanted):
    assert K.overlaps(box, (2, 2, 4, 4)) == wanted == K.overlaps((2, 2, 4, 4), box)


def test_clear_road_depth_is_read_at_the_same_width():
    width = np.linspace(100, 900, 801)
    assert K.flat_by_width(width, width / 50, [200, 500, 800]) == pytest.approx([4, 10, 16], abs=0.05)
    assert K.flat_by_width(width, width / 50, [1, 5000]) == pytest.approx([3.0, 17.0], abs=0.05)


def test_a_burst_ends_after_a_gap_of_more_than_ten_seconds():
    names = ["20250305_102900_a.jpg", "20250305_102840_a.jpg", "20250305_102850_a.jpg", "20250305_102911_a.jpg", "20250306_102911_a.jpg", "20250305_102840_a.jpg"]
    assert K.bursts(names).tolist() == [0, 0, 0, 1, 2, 0]


@pytest.mark.skipif(not SAVED.exists(), reason="run scripts/68_severity_fusion_checks.py first")
def test_saved_results_support_what_is_written():
    t = pd.read_csv(SAVED).set_index(["part", "what"])
    assert t["label"].str.contains("post-hoc").all() and t.index.is_unique
    old, new, off = (t.loc[(p, "kappa, size against depth"), "value"] for p in ("PothRGBD, 462 px, bursts resampled", "PothRGBD, 616 px, bursts resampled", "PothRGBD, clear road taken off, bursts resampled"))
    assert (round(old, 2), round(new, 2)) == (0.31, 0.42) and off < new
    assert t.loc[("PothRGBD, clear road taken off, bursts resampled", "Spearman, size against depth"), "low"] > 0.5
    for scope in ("all sessions", "without session 101"):
        gap = t.loc[(f"Fusion, {scope}, sessions resampled", "camera minus everything")]
        assert gap["low"] < 0 < gap["high"]
    for part in ("CARD, whole drives resampled", "CARD, spots per drive"):
        link = t.loc[(part, "Spearman, size against depth")]
        assert link["low"] < 0 < link["high"]
    deep, chance = t.loc[("CARD, deep spots only", "Spearman, over 2 x noise"), "value"], t.loc[("CARD, deep spots only", "shuffled data, over 2 x noise, noise link kept"), "high"]
    assert deep < chance


@pytest.mark.parametrize("path", ["tests/test_post_checks.py", "irat/post_checks.py", "scripts/68_severity_fusion_checks.py"])
def test_no_comments_or_docstrings(path):
    text = (ROOT / path).read_text(encoding="utf-8")
    assert '"' * 3 not in text and not [t for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type == tokenize.COMMENT]

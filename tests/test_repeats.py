import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from irat import repeats as R


def rows(*lines):
    return [dict(zip(R.LABEL_FIELDS, x), line=i) for i, x in enumerate(lines, 2)]


def test_slots_cover_the_stretch():
    assert R.slot_starts(7.0, 8.0, 0.25) == [7.0, 7.25, 7.5, 7.75]
    assert len(R.slot_starts(7.0, 8.1, 0.25)) == 5
    with pytest.raises(ValueError):
        R.slot_starts(8.0, 8.0, 0.25)
    with pytest.raises(ValueError):
        R.slot_starts(7.0, 8.0, 0)


def test_tile_is_the_first_frame_of_its_slot():
    frames = [(i, i * 0.1) for i in range(100, 111)]
    assert R.tile_frames(frames, 10.0, 11.0, 0.25) == [(0, 100, 10.0), (1, 103, pytest.approx(10.3)), (2, 105, 10.5), (3, 108, pytest.approx(10.8))]


def test_missing_frames_stop_the_run():
    with pytest.raises(ValueError):
        R.tile_frames([(1, 10.0), (2, 10.8)], 10.0, 11.0, 0.25)


def test_frame_differences_tell_edge_from_inside():
    sheet = [(2, 0.2), (3, 0.3), (5, 0.5)]
    assert R.frame_differences(sheet, [(1, 0.1), (2, 0.2), (3, 0.3), (5, 0.5)], 0.002) == dict(times=0, inside=0, edge=1)
    assert R.frame_differences(sheet, [(2, 0.2), (3, 0.31), (4, 0.4), (5, 0.5)], 0.002) == dict(times=1, inside=1, edge=0)
    with pytest.raises(ValueError):
        R.frame_differences(sheet, [], 0.002)


def test_tile_place_on_the_sheet():
    shape = dict(columns=2, rows=3, tile_w=640, tile_h=512, head=40, gap=4)
    assert R.tile_place(0, **shape) == (1, 0, 40)
    assert R.tile_place(3, **shape) == (1, 640, 556)
    assert R.tile_place(6, **shape) == (2, 0, 40)
    with pytest.raises(ValueError):
        R.tile_place(-1, **shape)


def test_exact_picture_wins_and_the_largest_box_is_taken():
    tiles = [(0, 10, 1.0), (1, 18, 1.25), (2, 25, 1.5)]
    boxed = [(18, 1.25, (0, 0, 10, 10)), (25, 1.5, (0, 0, 20, 20)), (26, 1.53, (0, 0, 90, 90))]
    assert R.best_tile(tiles, boxed) == (2, (0, 0, 20, 20), 0.0)


def test_nearest_picture_with_the_sign_of_the_gap():
    tiles = [(0, 10, 1.0), (1, 18, 1.25)]
    assert R.best_tile(tiles, [(12, 1.05, (0, 0, 1, 1)), (13, 1.1, (0, 0, 2, 2))]) == (0, (0, 0, 1, 1), 0.05)
    assert R.best_tile(tiles, [(16, 1.2, (0, 0, 1, 1))]) == (1, (0, 0, 1, 1), -0.05)
    with pytest.raises(ValueError):
        R.best_tile(tiles, [])


def test_names_are_shuffled_the_same_way_every_time():
    keys = [("R01", i) for i in range(20)]
    one = R.shuffled_names(keys, 62)
    assert one == R.shuffled_names(list(reversed(keys)), 62)
    assert [n for n, _ in one][:2] == ["A01", "A02"] and sorted(k for _, k in one) == keys and [k for _, k in one] != keys
    with pytest.raises(ValueError):
        R.shuffled_names(keys + keys[:1], 62)


def test_enlarged_square_stays_inside_the_picture():
    for box in ((0, 0, 20, 10), (620, 460, 640, 479), (300, 200, 340, 220), (0, 100, 640, 400)):
        x, y, side = R.square_round(box, 640, 479, 1.8, 130)
        assert 0 <= x and 0 <= y and x + side <= 640 and y + side <= 479 and side >= 130


def test_labels_are_read_and_sorted_by_the_rule():
    got, bad = R.read_labels(rows(("A01", "Manhole", "", ""), ("a02", "vehicle  shadow", "", ""), ("A03", "puddle", "a01", "wet")), ["A01", "A02", "A03"])
    assert not bad
    assert [got[i]["kind"] for i in ("A01", "A02", "A03")] == ["fixed", "passing", "cannot tell"] and got["A03"]["same_as"] == "A01"


def test_a_pothole_is_not_counted_as_fixed():
    assert R.OBJECTS["pothole"] == R.OBJECTS["unclear"] == "cannot tell"


def test_bad_labels_are_named():
    _, bad = R.read_labels(rows(("A01", "", "", ""), ("A01", "patch", "", ""), ("A09", "patch", "", ""), ("A02", "patch", "A02", "")), ["A01", "A02", "A03"])
    assert len(bad) == 5


def test_limits_against_known_values():
    assert R.upper_limit(0, 12) == pytest.approx(1 - 0.05 ** (1 / 12)) and R.lower_limit(0, 12) == 0.0
    assert R.lower_limit(12, 12) == pytest.approx(0.05 ** (1 / 12)) and R.upper_limit(12, 12) == 1.0
    assert R.lower_limit(3, 15) == pytest.approx(0.0568, abs=1e-4)
    for bad in ((0, 0), (3, 2), (-1, 5)):
        with pytest.raises(ValueError):
            R.upper_limit(*bad)
        with pytest.raises(ValueError):
            R.lower_limit(*bad)


def test_zero_returns_needed_is_the_smallest_number():
    n = R.zero_returns_needed(0.05)
    assert n == 59 and R.upper_limit(0, n) < 0.05 <= R.upper_limit(0, n - 1)
    with pytest.raises(ValueError):
        R.zero_returns_needed(0)


def test_kappa_by_hand():
    pairs = [("a", "a")] * 4 + [("b", "b")] * 4 + [("a", "b")] * 2
    assert R.kappa(pairs) == pytest.approx((0.8 - 0.48) / 0.52)
    assert R.kappa([("a", "a")] * 3) is None
    with pytest.raises(ValueError):
        R.kappa([])


def test_a_disagreement_becomes_cannot_tell():
    one, two = {"A01": dict(kind="fixed"), "A02": dict(kind="fixed")}, {"A01": dict(kind="fixed"), "A02": dict(kind="passing")}
    assert R.join_labels(one, two) == {"A01": "fixed", "A02": "cannot tell"}
    with pytest.raises(ValueError):
        R.join_labels(one, {"A01": dict(kind="fixed")})


def test_share_never_passes_one():
    assert R.share_of(0.31, 0.62) == pytest.approx(0.5) and R.share_of(0.9, 0.62) == 1.0
    with pytest.raises(ValueError):
        R.share_of(0.1, 0)


def test_metres_and_distance_along_a_bent_line():
    xy = R.to_metres([0.0, 0.001], [0.0, 0.0], 0.0, 0.0)
    assert xy[1].tolist() == pytest.approx([0.0, 110.574])
    s, length = R.along([[50, 3], [100, 40]], [[0, 0], [100, 0], [100, 0], [100, 100]])
    assert s.tolist() == pytest.approx([50, 140]) and length == pytest.approx(200)


def test_matches_and_luck():
    a, b = [100.0, 500.0], [110.0, 900.0]
    assert R.matches(a, b, 20) == 1 and R.matches(a, b, 5) == 0 and R.matches(a, [], 20) == 0
    assert R.matches([10.0], [990.0], 25, move=30, length=1000) == 1
    assert R.by_luck([500.0], [500.0], 20, 1000) == 0.0

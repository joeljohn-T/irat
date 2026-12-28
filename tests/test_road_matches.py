import csv
import gzip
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
from irat import road_matches as R

KAGGLE = ROOT / "scripts" / "kaggle"
SCRIPT = KAGGLE / "71b_india_same_road.py"


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, KAGGLE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


d = load("sr71b_t", "71b_india_same_road.py")
SIDE = 720


def texture(seed, w=SIDE + 200, h=SIDE):
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 128, np.float32)
    for cell in (12, 24, 48):
        img += (cv2.resize(rng.random((h // cell + 1, w // cell + 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) - 0.5) * 90
    return np.clip(img, 0, 255).astype(np.uint8)


def photo(sky, road, shift=0):
    img = texture(road)[:, 100 + shift:100 + shift + SIDE].copy()
    img[:SIDE // 2] = texture(10000 + sky)[:SIDE // 2, 100:100 + SIDE]
    return img


def save(path, img, quality=92):
    assert cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, quality])


@pytest.fixture
def small(tmp_path, monkeypatch):
    base = tmp_path / "input" / "x" / "India" / "train"
    img_dir, xml_dir = base / "images", base / "annotations" / "xmls"
    img_dir.mkdir(parents=True), xml_dir.mkdir(parents=True)
    names = [f"India_{i:06d}" for i in range(40)]
    for k, s in enumerate(names):
        (xml_dir / f"{s}.xml").write_text("<annotation/>")
        save(img_dir / f"{s}.jpg", photo(0, k + 1))
    split = d.make_split(names)
    for name, value in dict(INPUT=tmp_path / "input", WORK=tmp_path / "work", EXPECTED_IMAGES={"train": 32, "val": 4, "test": 4}, SPLIT_ID=d.split_hash(split)[:16],
                            SHORTLIST=5, CHECK_QUERIES=32, MIN_MATCHES=None, MAX_MOVE=None).items():
        monkeypatch.setattr(d, name, value)
    return dict(img=img_dir, split=split, seed={s: k + 1 for k, s in enumerate(names)}, work=tmp_path / "work")


def rows_in(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8"))))


def test_split_is_the_one_used_in_training():
    t5 = load("compare05_sr", "05_compare_detectors.py")
    stems = [f"India_{i:06d}" for i in range(7706)]
    s = d.make_split(stems)
    assert s == t5.make_split(stems) and d.split_hash(s) == t5.split_hash(s)
    assert {k: len(v) for k, v in s.items()} == d.EXPECTED_IMAGES == t5.EXPECTED_IMAGES and d.SPLIT_ID == t5.SPLIT_ID


def test_constants_match_the_module():
    names = [n for n in dir(R) if n.isupper() and n not in ("PASS_SHARE", "VERDICTS")]
    assert len(names) == 19
    for name in names:
        assert getattr(d, name) == getattr(R, name), name


def test_notebook_holds_the_script_and_no_comments():
    text = SCRIPT.read_text(encoding="utf-8")
    nb = json.loads((KAGGLE / "71b_india_same_road.ipynb").read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 1 and "".join(nb["cells"][0]["source"]) == text
    for path in (SCRIPT, ROOT / "irat" / "road_matches.py"):
        assert not [t for t in tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline) if t.type == tokenize.COMMENT]


def test_road_points_ignore_the_sky_and_the_bonnet():
    pts, desc = d.road_points(photo(1, 2))
    assert 100 < len(pts) <= d.MAX_POINTS and len(desc) == len(pts)
    assert pts[:, 1].min() >= SIDE * d.ROAD_TOP - 1 and pts[:, 1].max() <= SIDE * d.ROAD_BOTTOM + 1
    assert np.allclose(np.linalg.norm(desc.astype(np.float32), axis=1), 1, atol=0.01)
    none = d.road_points(np.full((90, 90), 7, np.uint8))
    assert none[0].shape == (0, 2) and none[1].shape == (0, 128)


@pytest.mark.parametrize("shift", [0, 9, 36, 90])
def test_movement_is_the_true_shift_in_percent_of_the_width(shift):
    a, b = d.road_points(photo(1, 2)), d.road_points(photo(5, 2, shift))
    n, move = d.road_match(*a, *b)
    assert n >= 50 and move == pytest.approx(100 * shift / SIDE, abs=0.25)


def test_driving_forward_is_measured_on_the_points_that_move_most():
    pts, desc = d.road_points(photo(1, 2))
    centre = np.array([360, 330], np.float32)
    ahead = centre + (pts - centre) * 1.2
    n, move = d.road_match(pts, desc, ahead, desc)
    way = np.linalg.norm(ahead - pts, axis=1) * 100 / SIDE
    assert n > 0.9 * len(pts) and move == pytest.approx(np.percentile(way, 90), abs=0.3) and move > np.median(way) + 1


def test_same_sky_on_another_road_is_not_a_match():
    a, b = d.road_points(photo(1, 2)), d.road_points(photo(1, 3))
    assert d.road_match(*a, *b)[0] < 12


def test_too_few_points_gives_no_match():
    a = d.road_points(photo(1, 2))
    empty = np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float16)
    assert d.road_match(*a, *empty) == d.road_match(*empty, *a) == (0, None)
    assert d.road_match(a[0][:7], a[1][:7], *a) == (0, None)


def test_failed_geometry_check_gives_no_match(monkeypatch):
    a = d.road_points(photo(1, 2))
    monkeypatch.setattr(d.cv2, "findFundamentalMat", lambda *k: (_ for _ in ()).throw(cv2.error("x")))
    assert d.road_match(*a, *a) == (0, None)
    monkeypatch.setattr(d.cv2, "findFundamentalMat", lambda *k: (None, None))
    assert d.road_match(*a, *a) == (0, None)


@pytest.mark.parametrize("chunk", [2, 5, 512])
def test_shortlist_puts_the_same_road_first_and_skips_itself(monkeypatch, chunk):
    monkeypatch.setattr(d, "CHUNK", chunk)
    monkeypatch.setattr(d, "SHORTLIST", 3)
    desc = [d.road_points(photo(0, k + 1))[1] for k in range(9)]
    basis = d.vote_basis(desc)
    table = d.vote_table(desc, basis)
    query = d.vote_table([d.road_points(photo(3, 5, 30))[1]], basis)[0]
    assert d.shortlist(query, table)[0] == 4
    own = d.shortlist(table[4], table)
    assert own[0] == 4 and len(own) == 3 and 4 not in d.shortlist(table[4], table, 4)
    assert d.shortlist(np.zeros_like(query), table) == []


def test_bands_and_rules():
    assert [R.band_of(v, R.MATCH_EDGES) for v in (8, 9, 10, 99, 100, 900)] == [8, 8, 10, 50, 100, 100]
    assert [d.band_of(v, d.MOVE_EDGES) for v in (0, 0.99, 1.0, 55)] == [0.0, 0.0, 1.0, 10.0]
    with pytest.raises(ValueError):
        R.band_of(7, R.MATCH_EDGES)
    m = [(120, 5.0, "same")] * 12 + [(60, 9.0, "nearby")] * 12 + [(35, 9.0, "nearby")] * 11 + [(35, 9.0, "different")]
    m += [(25, 9.0, "nearby")] * 10 + [(25, 9.0, "different")] * 2 + [(16, 9.0, "same")] * 12
    v = [(50, 0.5, "same")] * 12 + [(50, 1.5, "same")] * 11 + [(50, 1.5, "nearby")] + [(9, 1.5, "different")] * 12 + [(50, 3.5, "same")] * 12 + [(50, 4.5, "nearby")] * 12
    assert R.choose_limits(m, v) == (30, 4.0)
    assert R.choose_limits([(200, 1.0, "different")], v) == (None, None)
    assert R.choose_limits(m, [(50, 0.5, "nearby")]) == (30, None)
    with pytest.raises(ValueError):
        R.choose_limits(m, [(50, 0.5, "")])


def test_limits_come_from_the_judged_pairs():
    verdicts = {r["pair"]: r["verdict"] for r in csv.DictReader(open(ROOT / "data" / "reference" / "same_road_verdicts_71b.csv", encoding="utf-8"))}
    key = list(csv.DictReader(open(ROOT / "results" / "phase9_71b_same_road" / "key_71b.csv", encoding="utf-8")))
    rows = {k: [(int(r["matches"]), float(r["move_pct"]), verdicts[r["pair"]]) for r in key if r["kind"] == k] for k in ("matches", "move")}
    assert len(verdicts) == len(key) == 167
    assert R.choose_limits(rows["matches"], rows["move"]) == (R.MIN_MATCHES, R.MAX_MOVE) == (50, None)


def test_near_identical_images_need_a_same_verdict_or_the_same_file():
    key = [dict(pair=1, part="test", image="a", byte_identical="0"), dict(pair=2, part="test", image="a", byte_identical="0"), dict(pair=3, part="test", image="b", byte_identical="1"),
           dict(pair=4, part="val", image="c", byte_identical="0"), dict(pair=5, part="val", image="d", byte_identical="0")]
    marks = [dict(pair=str(k), verdict=v) for k, v in enumerate(["nearby", "same", "nearby", "different", "same"], 1)]
    assert R.near_identical_images(key, marks) == {"test": {"a", "b"}, "val": {"d"}}
    for bad in (marks[:-1], marks[:-1] + [dict(pair="5", verdict="")], marks + [dict(pair="6", verdict="same")]):
        with pytest.raises(ValueError):
            R.near_identical_images(key, bad)


def test_saved_result_of_the_second_run():
    folder = ROOT / "results" / "phase9_71b_same_road"
    rows = lambda p: list(csv.DictReader(io.StringIO(p.read_text(encoding="utf-8"))))
    verdicts = rows(ROOT / "data" / "reference" / "near_identical_verdicts_71b.csv")
    found = R.near_identical_images(rows(folder / "run2_key_candidates_71b.csv"), verdicts)
    assert {k: len(v) for k, v in found.items()} == {"test": 2, "val": 3} and len(verdicts) == 295
    pairs = list(csv.DictReader(io.StringIO(gzip.decompress((folder / "run2_pairs_71b.csv.gz").read_bytes()).decode("utf-8"))))
    linked = {(p, o): len({r["image"] for r in pairs if (r["part"], r["other_part"]) == (p, o) and int(r["matches"]) >= R.MIN_MATCHES}) for p, o in d.LINKS}
    assert linked == {("test", "train"): 487, ("val", "train"): 470, ("test", "val"): 138}
    assert linked == {(r["part"], r["other_part"]): int(r["same_road"]) for r in rows(folder / "run2_counts_71b.csv")}
    summary = json.loads((folder / "run2_summary_71b.json").read_text(encoding="utf-8"))
    assert summary["split_sha256"].startswith(R.SPLIT_ID) and summary["min_matches"] == R.MIN_MATCHES and not summary["problems"]


def test_pick_pairs_uses_each_image_once():
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (4, 5)]
    for seed in range(20):
        used = [x for k in d.pick_pairs(pairs, 12, random.Random(seed)) for x in pairs[k]]
        assert len(used) == len(set(used)) and 4 in used
    assert d.pick_pairs(pairs, 0, random.Random(0)) == []


def test_first_run_opens_only_train_images(small, capsys):
    s, seed = small["split"], small["seed"]
    save(small["img"] / f"{s['train'][1]}.jpg", photo(7, seed[s["train"][0]], 10))
    save(small["img"] / f"{s['train'][3]}.jpg", photo(8, seed[s["train"][2]], 80))
    for name in s["val"] + s["test"]:
        (small["img"] / f"{name}.jpg").write_bytes(b"not a picture")
    d.main()
    text = capsys.readouterr().out
    assert "ALL CHECKS PASSED" in text and "RUN 1 OF 2" in text and "Shortlist check: 0 of 4 lost." in text
    with zipfile.ZipFile(small["work"] / "same_road_71b_look.zip") as z:
        key, verdicts, info = rows_in(z, "key_71b.csv"), rows_in(z, "verdicts_71b.csv"), json.loads(z.read("summary_71b.json"))
        assert len([n for n in z.namelist() if n.endswith(".jpg")]) == -(-len(key) // d.SHEET_PAIRS)
    strong = {frozenset((r["image_a"], r["image_b"])): float(r["move_pct"]) for r in key if int(r["matches"]) >= 30}
    assert strong == {frozenset(s["train"][:2]): pytest.approx(100 * 10 / SIDE, abs=0.3), frozenset(s["train"][2:4]): pytest.approx(100 * 80 / SIDE, abs=0.4)}
    assert info["searched"] == 32 and info["images_with_a_match"]["30"] == 4 and info["few_points"] == 0
    assert {x for r in key for x in (r["image_a"], r["image_b"])} <= set(s["train"])
    assert not [r for r in key if r["kind"] == "move" and float(r["move_pct"]) >= d.MOVE_EDGES[-1]]
    assert [v["pair"] for v in verdicts] == [r["pair"] for r in key] and not any(v["verdict"] for v in verdicts)


def test_first_run_reports_a_shortlist_that_loses_matches(small, monkeypatch, capsys):
    s, seed = small["split"], small["seed"]
    for k in (0, 2, 4):
        save(small["img"] / f"{s['train'][k + 1]}.jpg", photo(7, seed[s["train"][k]], 10))
    monkeypatch.setattr(d, "shortlist", lambda q, table, skip=None: [j for j in range(6, 9) if j != skip])
    monkeypatch.setattr(d, "PAIRS_PER_BIN", 1)
    d.main()
    text = capsys.readouterr().out
    assert "PROBLEM  the shortlist loses" in text and "Shortlist check: 6 of 6 lost." in text


def test_second_run_counts_planted_copies(small, monkeypatch, capsys):
    s, img, seed = small["split"], small["img"], small["seed"]
    path = lambda name: img / f"{name}.jpg"
    path(s["test"][0]).write_bytes(path(s["train"][0]).read_bytes())
    save(path(s["test"][1]), photo(7, seed[s["train"][1]], 14))
    half = photo(6, seed[s["train"][1]])
    half[:, SIDE // 2:] = photo(6, 500)[:, SIDE // 2:]
    save(path(s["train"][9]), half)
    save(path(s["test"][2]), photo(8, seed[s["train"][2]], 80))
    save(path(s["val"][0]), photo(9, seed[s["train"][3]], 14))
    save(path(s["val"][1]), photo(9, seed[s["test"][3]], 0))
    monkeypatch.setattr(d, "MIN_MATCHES", 30)
    d.main()
    text = capsys.readouterr().out
    assert "ALL CHECKS PASSED" in text and "RUN 2 OF 2" in text
    assert "NUMBER TO LOOK FOR: at least 3 of the 4 test images show a stretch of road that is also in train. 2 of them may have" in text
    with zipfile.ZipFile(small["work"] / "same_road_71b_count.zip") as z:
        counts = [tuple(r[k] for k in ("part", "other_part", "byte_identical", "candidate_images", "candidate_pairs", "same_road")) for r in rows_in(z, "counts_71b.csv")]
        best = {(r["part"], r["image"], r["other_part"]): (r["other_image"], int(r["candidate"])) for r in rows_in(z, "images_71b.csv")}
        key, verdicts = rows_in(z, "key_candidates_71b.csv"), rows_in(z, "verdicts_candidates_71b.csv")
        sheets = [n for n in z.namelist() if n.endswith(".jpg")]
    assert counts == [("test", "train", "1", "2", "3", "3"), ("val", "train", "0", "1", "1", "1"), ("test", "val", "0", "1", "1", "1")]
    assert best == {("test", s["test"][0], "train"): (s["train"][0], 1), ("test", s["test"][1], "train"): (s["train"][1], 1), ("test", s["test"][2], "train"): (s["train"][2], 0),
                    ("val", s["val"][0], "train"): (s["train"][3], 1), ("test", s["test"][3], "val"): (s["val"][1], 1)}
    assert {(r["image"], r["other_image"]) for r in key} == {(s["test"][0], s["train"][0]), (s["test"][1], s["train"][1]), (s["test"][1], s["train"][9]), (s["val"][0], s["train"][3])}
    assert [r["pair"] for r in key] == [r["pair"] for r in verdicts] == ["1", "2", "3", "4"] and not any(r["verdict"] for r in verdicts)
    assert sum("candidates" in n for n in sheets) == 1 and sum("road_test_train" in n for n in sheets) == 1


def test_second_run_with_nothing_to_find(small, monkeypatch, capsys):
    monkeypatch.setattr(d, "MIN_MATCHES", 50)
    d.main()
    text = capsys.readouterr().out
    assert "ALL CHECKS PASSED" in text and "at least 0 of the 4 test images" in text


def test_blank_copies_count_by_file_and_as_too_few_points(small, monkeypatch, capsys):
    s = small["split"]
    for name in (s["test"][0], s["train"][0]):
        save(small["img"] / f"{name}.jpg", np.full((SIDE, SIDE), 128, np.uint8))
    monkeypatch.setattr(d, "MIN_MATCHES", 30)
    d.main()
    capsys.readouterr()
    with zipfile.ZipFile(small["work"] / "same_road_71b_count.zip") as z:
        r = rows_in(z, "counts_71b.csv")[0]
    assert (r["too_few_points"], r["byte_identical"], r["candidate_images"], r["same_road"]) == ("1", "1", "1", "1")


def test_wrong_split_stops_before_any_image_is_opened(small, monkeypatch):
    monkeypatch.setattr(d, "SPLIT_ID", "ce7bd7818deff77b")
    monkeypatch.setattr(d, "read_one", lambda p: pytest.fail("an image was opened"))
    with pytest.raises(SystemExit, match="not the one used in training"):
        d.main()


def test_stops_on_a_bad_limit_and_a_broken_image(small, monkeypatch):
    (small["img"] / f"{small['split']['train'][5]}.jpg").write_bytes(b"")
    with pytest.raises(SystemExit, match="cannot be opened"):
        d.main()
    monkeypatch.setattr(d, "MIN_MATCHES", 5)
    with pytest.raises(SystemExit, match="at least 8"):
        d.main()

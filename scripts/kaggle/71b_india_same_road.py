import csv
import hashlib
import json
import os
import random
import shutil
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

MIN_MATCHES = 50
MAX_MOVE = None
CANDIDATE_MOVE = 6.0

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
SEED, TRAIN_RATIO, VAL_RATIO = 42, 0.80, 0.10
SPLIT_ID = "ce7bd7818deff77b"
EXPECTED_IMAGES = {"train": 6164, "val": 770, "test": 772}
WIDTH = 720
ROAD_TOP, ROAD_BOTTOM = 0.50, 0.85
MAX_POINTS = 800
RATIO = 0.80
EPIPOLAR_PX = 3.0
FLOOR = 8
VOTE_POINTS = 200
VOTE_SIZE = 32
SHORTLIST = 40
QUERIES = 800
CHECK_QUERIES = 40
CHECK_LIMIT = 0.05
MATCH_EDGES = [8, 10, 12, 15, 20, 30, 50, 100]
MOVE_EDGES = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
PAIRS_PER_BIN = 12
READERS = 32
WORKERS = os.cpu_count() or 2
CHUNK = 512
THUMB, STRIP, COLUMNS, ROWS = 320, 26, 3, 4
SHEET_PAIRS = COLUMNS * ROWS
LINKS = [("test", "train"), ("val", "train"), ("test", "val")]
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def make_split(stems_sorted_by_file_name):
    stems = list(stems_sorted_by_file_name)
    random.seed(SEED)
    random.shuffle(stems)
    n_train, n_val = int(len(stems) * TRAIN_RATIO), int(len(stems) * VAL_RATIO)
    return {"train": stems[:n_train], "val": stems[n_train:n_train + n_val], "test": stems[n_train + n_val:]}


def split_hash(split):
    return hashlib.sha256("\n".join(f"{s},{part}" for part in split for s in split[part]).encode()).hexdigest()


def find_labels(root):
    hits = []
    for folder, dirs, _ in os.walk(root, followlinks=True):
        if Path(folder).as_posix().endswith("India/train/annotations/xmls"):
            hits.append(Path(folder))
        dirs[:] = sorted(d for d in dirs if d != "images")
    if not hits:
        sys.exit(f"Could not find the RDD2022 India labels under {root}. Add the input joeljohn77/intelligent-road-quality-assessment-dataset.")
    return sorted(hits)


def load_split(xml_dir):
    images = {}
    for name in os.listdir(xml_dir.parents[1] / "images"):
        p = xml_dir.parents[1] / "images" / name
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            images[p.stem] = p
    labelled = {Path(n).stem for n in os.listdir(xml_dir) if n.endswith(".xml")}
    split = make_split(p.stem for p in sorted(images.values(), key=lambda p: p.name) if p.stem in labelled)
    sid = split_hash(split)
    good = [check(len(split[k]) == n, f"{k}: {len(split[k])} images (expected {n})") for k, n in EXPECTED_IMAGES.items()]
    good.append(check(len(set().union(*split.values())) == sum(map(len, split.values())), "no image name is in two parts"))
    good.append(check(sid.startswith(SPLIT_ID), f"split ID {sid[:16]} (expected {SPLIT_ID})"))
    if not all(good):
        sys.exit("The split is not the one used in training. Stopped before any image was opened. Paste the lines above.")
    return images, split, sid


def road_points(grey):
    h, w = grey.shape
    if w != WIDTH:
        grey = cv2.resize(grey, (WIDTH, max(1, round(h * WIDTH / w))), interpolation=cv2.INTER_AREA if w > WIDTH else cv2.INTER_CUBIC)
    h = grey.shape[0]
    mask = np.zeros(grey.shape, np.uint8)
    mask[int(h * ROAD_TOP):int(h * ROAD_BOTTOM)] = 255
    points, desc = cv2.SIFT_create(contrastThreshold=0.01).detectAndCompute(grey, mask)
    if desc is None or not len(points):
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float16)
    order = np.argsort([-p.response for p in points], kind="stable")[:MAX_POINTS]
    desc = np.sqrt(desc[order] / np.maximum(desc[order].sum(axis=1, keepdims=True), 1e-6))
    return np.array([points[k].pt for k in order], np.float32), desc.astype(np.float16)


def read_one(path):
    data = Path(path).read_bytes()
    grey = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) if data else None
    if grey is None:
        return None
    return (hashlib.sha256(data).hexdigest(), *road_points(grey))


def read_images(names, images, label):
    t, out = time.time(), []
    with ThreadPoolExecutor(READERS) as pool:
        for i, row in enumerate(pool.map(lambda s: read_one(images[s]), names), 1):
            out.append(row)
            if i % 1000 == 0 or i == len(names):
                print(f"  {label}: {i} of {len(names)} images read, {time.time() - t:.0f} s", flush=True)
    broken = [s for s, row in zip(names, out) if row is None]
    if broken:
        sys.exit(f"{len(broken)} {label} images cannot be opened, for example {broken[:3]}. Paste this line.")
    return dict(names=list(names), sha=[r[0] for r in out], points=[r[1] for r in out], desc=[r[2] for r in out], few=sum(len(r[1]) < FLOOR for r in out))


def vote_basis(desc, count=200000):
    rng = np.random.default_rng(SEED)
    x = np.concatenate([d[rng.permutation(len(d))[:max(1, count // max(1, len(desc)))]] for d in desc]).astype(np.float32)
    if not len(x):
        sys.exit("No road points were found in any train image.")
    mean = x.mean(axis=0)
    x -= mean
    return mean, np.linalg.eigh(x.T @ x)[1][:, ::-1][:, :VOTE_SIZE].astype(np.float32)


def vote_table(desc, basis):
    mean, axes = basis
    table = np.zeros((len(desc), VOTE_POINTS, VOTE_SIZE), np.float32)
    for k, d in enumerate(desc):
        v = (d[:VOTE_POINTS].astype(np.float32) - mean) @ axes
        table[k, :len(v)] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
    return table


def shortlist(query, table, skip=None):
    query = query[np.abs(query).sum(axis=1) > 0]
    if not len(query):
        return []
    best = np.concatenate([(query @ table[s:s + CHUNK].reshape(-1, VOTE_SIZE).T).reshape(len(query), -1, VOTE_POINTS).max(axis=2) for s in range(0, len(table), CHUNK)], axis=1)
    if skip is not None:
        best[:, skip] = -1
    keep = min(10, best.shape[1])
    top = np.argpartition(-best, keep - 1, axis=1)[:, :keep]
    value = np.take_along_axis(best, top, axis=1)
    votes = np.bincount(top.ravel(), weights=(value - value.min(axis=1, keepdims=True)).ravel(), minlength=len(table))
    return [int(k) for k in np.argsort(-votes, kind="stable")[:SHORTLIST] if votes[k] > 0]


def road_match(pa, da, pb, db):
    if len(pa) < FLOOR or len(pb) < FLOOR:
        return 0, None
    near = da.astype(np.float32) @ db.astype(np.float32).T
    rows = np.arange(len(near))
    first = near.argmax(axis=1)
    top = near[rows, first]
    back = near.argmax(axis=0)
    near[rows, first] = -1
    second = near.max(axis=1)
    good = (1 - np.minimum(top, 1) < RATIO ** 2 * (1 - np.minimum(second, 1))) & (back[first] == rows)
    x, y = pa[good], pb[first[good]]
    if len(x) < FLOOR:
        return 0, None
    try:
        mask = cv2.findFundamentalMat(x, y, cv2.USAC_DEFAULT, EPIPOLAR_PX, 0.999, 2000)[1]
    except cv2.error:
        mask = None
    if mask is None:
        return 0, None
    inside = mask.ravel().astype(bool)
    if inside.sum() < FLOOR:
        return 0, None
    return int(inside.sum()), float(np.percentile(np.linalg.norm(x[inside] - y[inside], axis=1), 90) * 100 / WIDTH)


def match_many(a, b, pairs, pool):
    return list(pool.map(lambda p: road_match(a["points"][p[0]], a["desc"][p[0]], b["points"][p[1]], b["desc"][p[1]]), pairs))


def search(a, b, queries, table, basis, label, same=False):
    t, found = time.time(), []
    asked = vote_table([a["desc"][q] for q in queries], basis)
    with ThreadPoolExecutor(WORKERS) as pool:
        for n, q in enumerate(queries, 1):
            pairs = [(q, j) for j in shortlist(asked[n - 1], table, q if same else None)]
            found += [(i, j, m, move) for (i, j), (m, move) in zip(pairs, match_many(a, b, pairs, pool)) if m]
            if n % 100 == 0 or n == len(queries):
                print(f"  {label}: {n} of {len(queries)} images searched, {time.time() - t:.0f} s", flush=True)
    return found


def identical_pairs(a, b, same=False):
    where = {}
    for j, h in enumerate(b["sha"]):
        where.setdefault(h, []).append(j)
    return [(i, j) for i, h in enumerate(a["sha"]) for j in where.get(h, []) if not same or j > i]


def band_of(value, edges):
    return max(e for e in edges if e <= value)


def pick_pairs(pairs, count, rng):
    order, used, picked = list(range(len(pairs))), set(), []
    rng.shuffle(order)
    for k in order:
        i, j = pairs[k][:2]
        if len(picked) == count:
            break
        if i in used or j in used:
            continue
        used.update((i, j))
        picked.append(k)
    return picked


def pair_tile(path_a, path_b, text):
    both = [cv2.resize(cv2.imread(str(p)), (THUMB, THUMB), interpolation=cv2.INTER_AREA) for p in (path_a, path_b)]
    strip = np.full((STRIP, 2 * THUMB, 3), 255, np.uint8)
    cv2.putText(strip, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return cv2.copyMakeBorder(np.vstack([strip, np.hstack(both)]), 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(120, 120, 120))


def save_sheets(items, folder, stem):
    folder.mkdir(parents=True, exist_ok=True)
    made = 0
    for start in range(0, len(items), SHEET_PAIRS):
        tiles = [pair_tile(*item) for item in items[start:start + SHEET_PAIRS]]
        tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % COLUMNS)
        made += 1
        rows = [np.hstack(tiles[k:k + COLUMNS]) for k in range(0, len(tiles), COLUMNS)]
        if not cv2.imwrite(str(folder / f"{stem}_{made:02d}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]):
            sys.exit(f"Could not write sheet {stem}_{made:02d}.jpg")
    return made


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def pack(out, name):
    target = WORK / name
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as z:
        for folder, _, files in os.walk(out):
            for f in sorted(files):
                z.write(Path(folder) / f, (Path(folder) / f).relative_to(out).as_posix())
    shutil.rmtree(out)
    return target


def look(images, split, out):
    train = read_images(split["train"], images, "train")
    n = len(train["names"])
    basis = vote_basis(train["desc"])
    table = vote_table(train["desc"], basis)
    rng = random.Random(SEED)
    queries = sorted(rng.sample(range(n), min(QUERIES, n)))
    found = search(train, train, queries, table, basis, "train", same=True)
    unique = {}
    for i, j, m, move in found:
        unique.setdefault((min(i, j), max(i, j)), (min(i, j), max(i, j), m, move))
    pairs = [unique[k] for k in sorted(unique)]

    t, checked = time.time(), sorted(rng.sample(queries, min(CHECK_QUERIES, len(queries))))
    best = {i: max(m for a, _, m, _ in found if a == i) for i in {f[0] for f in found}}
    slow_best = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        for q in checked:
            slow_best[q] = max((m for m, _ in match_many(train, train, [(q, j) for j in range(n) if j != q], pool)), default=0)
    lost = {level: (sum(slow_best[q] >= level for q in checked), sum(slow_best[q] >= level > best.get(q, 0) for q in checked)) for level in (12, 20, 30)}
    print(f"  shortlist checked against every image for {len(checked)} images, {time.time() - t:.0f} s", flush=True)

    chosen, tables = [], {}
    for kind, edges, column in (("matches", MATCH_EDGES, 2), ("move", MOVE_EDGES, 3)):
        tables[kind] = []
        for edge in edges:
            group = [p for p in pairs if band_of(p[column], edges) == edge]
            picked = [group[k] for k in pick_pairs(group, 0 if (kind, edge) == ("move", MOVE_EDGES[-1]) else PAIRS_PER_BIN, rng)]
            chosen += [(kind, edge, p) for p in picked]
            tables[kind].append(dict(kind=kind, band_from=edge, pairs=len(group), images=len({q for p in group for q in p[:2]}), shown=len(picked)))
    rng.shuffle(chosen)
    key, items = [], []
    for number, (kind, edge, (i, j, m, move)) in enumerate(chosen, 1):
        a, b = train["names"][i], train["names"][j]
        key.append(dict(pair=number, kind=kind, band_from=edge, matches=m, move_pct=round(move, 3), image_a=a, image_b=b))
        items.append((images[a], images[b], f"pair {number}"))
    sheets = save_sheets(items, out / "sheets", "look")
    write_csv(out / "key_71b.csv", key, ["pair", "kind", "band_from", "matches", "move_pct", "image_a", "image_b"])
    write_csv(out / "verdicts_71b.csv", [dict(pair=r["pair"], verdict="") for r in key], ["pair", "verdict"])
    write_csv(out / "bands_71b.csv", tables["matches"] + tables["move"], ["kind", "band_from", "pairs", "images", "shown"])
    write_csv(out / "pairs_71b.csv", [dict(image_a=train["names"][i], image_b=train["names"][j], matches=m, move_pct=round(move, 3)) for i, j, m, move in pairs], ["image_a", "image_b", "matches", "move_pct"])
    asked_with = {level: len({f[0] for f in found if f[2] >= level}) for level in (12, 20, 30)}
    check(sheets == -(-len(chosen) // SHEET_PAIRS) and len(chosen) > 0, f"{len(chosen)} pairs on {sheets} sheets")
    check(all(miss <= max(1, CHECK_LIMIT * have) for have, miss in lost.values()), "the shortlist loses at most 1 checked image (or 5%) at each level")
    result = dict(run="look", train_images=n, searched=len(queries), few_points=train["few"], bands=tables, shortlist_check={str(k): v for k, v in lost.items()}, images_with_a_match={str(k): v for k, v in asked_with.items()})

    def report():
        print("\n\nSUMMARY (71b)  RUN 1 OF 2: ROAD MATCHES, PAIRS FOR CHOOSING THE LIMITS  [Measured]")
        print(f"Only the {n} train images were opened. No validation or test image was opened.")
        print(f"{len(queries)} random train images searched against all the others. {train['few']} of {n} have too few road points to compare.")
        print(f"\n{'matched points':<18}{'pairs':>8}{'images':>8}{'shown':>7}")
        for r in tables["matches"]:
            print(f"{r['band_from']:<3} and up{'':<8}{r['pairs']:>8}{r['images']:>8}{r['shown']:>7}")
        print(f"\n{'movement, % width':<18}{'pairs':>8}{'images':>8}{'shown':>7}")
        for r in tables["move"]:
            print(f"{r['band_from']:<4} and up{'':<7}{r['pairs']:>8}{r['images']:>8}{r['shown']:>7}")
        print("Each row stops where the next one starts.")
        for level in (12, 20, 30):
            print(f"{asked_with[level]} of {len(queries)} searched images have another train image with {level} or more matched points. Shortlist check: {lost[level][1]} of {lost[level][0]} lost.")
    return result, report


def count(images, split, out):
    if MIN_MATCHES < FLOOR or CANDIDATE_MOVE <= 0:
        sys.exit(f"MIN_MATCHES must be at least {FLOOR} and CANDIDATE_MOVE above 0.")
    data = {part: read_images(split[part], images, part) for part in split}
    basis = vote_basis(data["train"]["desc"])
    tables = {part: vote_table(data[part]["desc"], basis) for part in ("train", "val")}
    table, pair_rows, image_rows, to_judge = [], [], [], []
    rng = random.Random(SEED)
    fields = ["part", "image", "other_part", "other_image", "matches", "move_pct", "byte_identical", "candidate", "same_road"]
    for part, other in LINKS:
        a, b = data[part], data[other]
        size = len(a["names"])
        exact = set(identical_pairs(a, b))
        pairs = {(i, j): (m, move) for i, j, m, move in search(a, b, range(size), tables[other], basis, f"{part} against {other}")}
        for p in exact:
            pairs[p] = (max(pairs.get(p, (0, 0))[0], MIN_MATCHES), 0.0)
        rows = []
        for (i, j), (m, move) in sorted(pairs.items()):
            road = (i, j) in exact or m >= MIN_MATCHES
            rows.append(dict(part=part, image=a["names"][i], other_part=other, other_image=b["names"][j], matches=m, move_pct=round(move, 3), byte_identical=int((i, j) in exact),
                             candidate=int((i, j) in exact or road and move < CANDIDATE_MOVE), same_road=int(road)))
        pair_rows += rows
        best = {}
        for r in rows:
            rank = (r["byte_identical"], r["same_road"], r["matches"])
            if r["same_road"] and (r["image"] not in best or rank > best[r["image"]][0]):
                best[r["image"]] = (rank, r)
        best = [best[s][1] for s in sorted(best)]
        image_rows += best
        near = [r for r in rows if r["candidate"]]
        if other == "train":
            to_judge += near
        table.append(dict(part=part, other_part=other, images=size, too_few_points=a["few"], byte_identical=len({i for i, _ in exact}), candidate_images=len({r["image"] for r in near}), candidate_pairs=len(near),
                          same_road=len(best), same_road_pct=round(100 * len(best) / size, 1)))
        shown = rng.sample(best, min(len(best), 2 * SHEET_PAIRS))
        save_sheets([(images[r["image"]], images[r["other_image"]], f"{r['matches']} pts {r['move_pct']:.1f}%  {part} {r['image']} | {other} {r['other_image']}") for r in shown], out / "sheets", f"road_{part}_{other}")
    rng.shuffle(to_judge)
    save_sheets([(images[r["image"]], images[r["other_image"]], f"pair {k}") for k, r in enumerate(to_judge, 1)], out / "sheets", "candidates")
    write_csv(out / "key_candidates_71b.csv", [dict(pair=k, **r) for k, r in enumerate(to_judge, 1)], ["pair"] + fields)
    write_csv(out / "verdicts_candidates_71b.csv", [dict(pair=k, verdict="") for k in range(1, len(to_judge) + 1)], ["pair", "verdict"])
    write_csv(out / "pairs_71b.csv", pair_rows, fields)
    write_csv(out / "images_71b.csv", image_rows, fields)
    write_csv(out / "counts_71b.csv", table, list(table[0]))
    check(all(r["byte_identical"] <= r["candidate_images"] <= r["same_road"] <= r["images"] for r in table), "same file <= candidates <= same road <= images")
    result = dict(run="count", counts=table)

    def report():
        print("\n\nSUMMARY (71b)  RUN 2 OF 2: THE SAME ROAD IN TWO PARTS OF THE SPLIT  [Measured]")
        print(f"{MIN_MATCHES} matched points or more = same road, chosen on train pairs only. Near-identical is judged by eye among the pairs that also moved less than {CANDIDATE_MOVE}% of the width.")
        print(f"\n{'images in':<10}{'compared with':<15}{'images':>7}{'few points':>12}{'same file':>11}{'same road':>11}{'%':>7}{'images to judge':>17}{'pairs to judge':>16}")
        for r in table:
            print(f"{r['part']:<10}{r['other_part']:<15}{r['images']:>7}{r['too_few_points']:>12}{r['byte_identical']:>11}{r['same_road']:>11}{r['same_road_pct']:>7}{r['candidate_images']:>17}{r['candidate_pairs']:>16}")
        for r, word in zip(table, ("NUMBER TO LOOK FOR:", "The same for validation:")):
            print(f"\n{word} at least {r['same_road']} of the {r['images']} {r['part']} images show a stretch of road that is also in train. {r['candidate_images']} of them may have a near-identical train image: that is judged on the sheets.")
    return result, report


def main():
    start = time.time()
    problems.clear()
    run = "look" if MIN_MATCHES is None else "count"
    out = WORK / "same_road_71b"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    cv2.setNumThreads(1)
    print("CHECKS")
    folders = find_labels(INPUT)
    print(f"labels: {folders[0]}" + (f" (first of {len(folders)} copies)" if len(folders) > 1 else ""))
    images, split, sid = load_split(folders[0])
    result, report = (look if run == "look" else count)(images, split, out)
    result.update(script="71b", split_sha256=sid, min_matches=MIN_MATCHES, max_move=MAX_MOVE, candidate_move=CANDIDATE_MOVE, road_band=[ROAD_TOP, ROAD_BOTTOM], max_points=MAX_POINTS, ratio=RATIO, epipolar_px=EPIPOLAR_PX, floor=FLOOR,
                  shortlist=SHORTLIST, vote_points=VOTE_POINTS, vote_size=VOTE_SIZE, seed=SEED, opencv=cv2.__version__, numpy=np.__version__, minutes=round((time.time() - start) / 60, 1), problems=problems, label="Measured")
    (out / "summary_71b.json").write_text(json.dumps(result, indent=2))
    target = pack(out, f"same_road_71b_{run}.zip")
    report()
    print(f"\nTime {result['minutes']} min. File to download: {target.name} ({target.stat().st_size / 1e6:.1f} MB)")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

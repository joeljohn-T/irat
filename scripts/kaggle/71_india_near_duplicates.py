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

CUTOFF = None
LOOSE_CUTOFF = None
HASH_LIMIT = 80

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
SEED, TRAIN_RATIO, VAL_RATIO = 42, 0.80, 0.10
SPLIT_ID = "ce7bd7818deff77b"
EXPECTED_IMAGES = {"train": 6164, "val": 770, "test": 772}
GREY_SIZE = 64
BLUR = 9
HASH_SIZE = 16
BIN_EDGES = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
PAIRS_PER_BIN = 12
BLOCK = 1024
READERS = 32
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


def grey_vector(grey):
    small = cv2.resize(grey, (GREY_SIZE, GREY_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)
    v = (small - cv2.blur(small, (BLUR, BLUR))).ravel()
    v -= v.mean()
    size = float(np.linalg.norm(v))
    return v / size if size > 1e-3 else np.zeros_like(v)


def picture_hash(grey):
    small = cv2.resize(grey, (HASH_SIZE + 1, HASH_SIZE), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (small[:, 1:] > small[:, :-1]).ravel()


def read_one(path):
    data = Path(path).read_bytes()
    grey = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) if data else None
    if grey is None:
        return None
    return hashlib.sha256(data).hexdigest(), grey_vector(grey), picture_hash(grey), grey.shape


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
    grey = np.stack([row[1] for row in out])
    return dict(names=list(names), sha=[row[0] for row in out], grey=grey, hash=np.stack([row[2] for row in out]),
                blank=int((~grey.any(axis=1)).sum()), shapes=sorted({row[3] for row in out}))


def close_pairs(a, b, lowest, same=False):
    left, right, scores = [], [], []
    for start in range(0, len(a["grey"]), BLOCK):
        s = a["grey"][start:start + BLOCK] @ b["grey"].T
        keep = s >= lowest
        if same:
            keep &= np.arange(s.shape[1])[None, :] > np.arange(start, start + s.shape[0])[:, None]
        i, j = np.nonzero(keep)
        left.append(i + start)
        right.append(j)
        scores.append(s[i, j])
    i, j, score = np.concatenate(left), np.concatenate(right), np.minimum(np.concatenate(scores), 1.0)
    bits = np.zeros(len(i), dtype=np.int32)
    for k in range(0, len(i), 100000):
        bits[k:k + 100000] = (a["hash"][i[k:k + 100000]] != b["hash"][j[k:k + 100000]]).sum(axis=1)
    return i, j, score, bits


def identical_pairs(a, b, same=False):
    where = {}
    for j, h in enumerate(b["sha"]):
        where.setdefault(h, []).append(j)
    return [(i, j) for i, h in enumerate(a["sha"]) for j in where.get(h, []) if not same or j > i]


def bin_of(score, edges=BIN_EDGES):
    return np.searchsorted(np.asarray(edges, dtype=np.float32), np.asarray(score, dtype=np.float32), side="right") - 1


def pick_pairs(i, j, count, rng):
    order, used, picked = list(range(len(i))), set(), []
    rng.shuffle(order)
    for k in order:
        if len(picked) == count:
            break
        if int(i[k]) in used or int(j[k]) in used:
            continue
        used.update((int(i[k]), int(j[k])))
        picked.append(k)
    return picked


def number_gap(a, b):
    x, y = ("".join(c for c in s if c.isdigit()) for s in (a, b))
    return abs(int(x) - int(y)) if x and y else ""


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
    i, j, score, bits = close_pairs(train, train, BIN_EDGES[0], same=True)
    bins = bin_of(score)
    rng = random.Random(SEED)
    table, chosen = [], []
    for b, edge in reversed(list(enumerate(BIN_EDGES))):
        at = np.nonzero(bins == b)[0]
        picked = at[pick_pairs(i[at], j[at], PAIRS_PER_BIN, rng)] if len(at) else at
        chosen += [(edge, int(k)) for k in picked]
        table.append(dict(bin_from=edge, pairs=len(at), images=len(set(i[at]) | set(j[at])), within_hash_limit=int((bits[at] <= HASH_LIMIT).sum()),
                          largest_hash_distance=int(bits[at].max()) if len(at) else "", shown=len(picked)))
    rng.shuffle(chosen)
    key, items = [], []
    for number, (edge, k) in enumerate(chosen, 1):
        a, b = train["names"][i[k]], train["names"][j[k]]
        key.append(dict(pair=number, bin_from=edge, score=round(float(score[k]), 4), hash_distance=int(bits[k]), image_a=a, image_b=b, number_gap=number_gap(a, b)))
        items.append((images[a], images[b], f"pair {number}"))
    sheets = save_sheets(items, out / "sheets", "look")
    write_csv(out / "key_71.csv", key, ["pair", "bin_from", "score", "hash_distance", "image_a", "image_b", "number_gap"])
    write_csv(out / "verdicts_71.csv", [dict(pair=r["pair"], verdict="") for r in key], ["pair", "verdict"])
    write_csv(out / "bins_71.csv", table, list(table[0]))
    same_file = len(identical_pairs(train, train, same=True))
    check(train["blank"] == 0, f"{train['blank']} blank train images")
    check(len(chosen) == sum(r["shown"] for r in table) and sheets == -(-len(chosen) // SHEET_PAIRS), f"{len(chosen)} pairs on {sheets} sheets")
    result = dict(run="look", train_images=n, pairs_compared=n * (n - 1) // 2, byte_identical_train_pairs=same_file, image_sizes=train["shapes"], bins=table)

    def report():
        print("\n\nSUMMARY (71)  RUN 1 OF 2: PAIRS FOR CHOOSING THE CUT-OFF  [Measured]")
        print(f"Only the {n} train images were opened. No validation or test image was opened.")
        print(f"{result['pairs_compared']} train pairs compared, {same_file} byte-identical pairs, image sizes {train['shapes'][:4]}")
        print(f"\n{'score':<12}{'pairs':>10}{'images':>8}{'hash<=' + str(HASH_LIMIT):>10}{'max hash':>10}{'shown':>7}")
        for r in table:
            print(f"{r['bin_from']:.2f} and up {r['pairs']:>10}{r['images']:>8}{r['within_hash_limit']:>10}{r['largest_hash_distance']:>10}{r['shown']:>7}")
        print("Each row stops where the row above it starts.")
    return result, report


def count(images, split, out):
    if not (BIN_EDGES[0] <= LOOSE_CUTOFF <= CUTOFF <= 1):
        sys.exit("The cut-offs must satisfy lowest bin <= LOOSE_CUTOFF <= CUTOFF <= 1.")
    data = {part: read_images(split[part], images, part) for part in split}
    table, pair_rows, image_rows, hash_missed = [], [], [], 0
    rng = random.Random(SEED)
    for part, other in LINKS:
        a, b = data[part], data[other]
        i, j, score, bits = close_pairs(a, b, LOOSE_CUTOFF)
        same_file = set(identical_pairs(a, b))
        pairs = {(int(x), int(y)): (float(s), int(h)) for x, y, s, h in zip(i, j, score, bits)}
        for x, y in same_file:
            pairs.setdefault((x, y), (1.0, 0))
        best, missed = {}, set()
        for (x, y), (s, h) in sorted(pairs.items()):
            exact = (x, y) in same_file
            listed = exact or h <= HASH_LIMIT
            main = exact or (listed and s >= CUTOFF)
            row = dict(part=part, image=a["names"][x], other_part=other, other_image=b["names"][y], score=round(s, 4), hash_distance=h, byte_identical=int(exact),
                       main=int(main), loose=int(listed), number_gap=number_gap(a["names"][x], b["names"][y]))
            pair_rows.append(row)
            if s >= CUTOFF and not listed:
                missed.add(x)
            rank = (exact, main, listed, s)
            if listed and (x not in best or rank > best[x][0]):
                best[x] = (rank, row)
        rows = [best[x][1] for x in sorted(best)]
        found = {x for x in best if best[x][1]["main"]}
        hash_missed += len(missed - found)
        image_rows += rows
        size = len(a["names"])
        table.append(dict(part=part, other_part=other, images=size, byte_identical=len({x for x, _ in same_file}), main=len(found), main_pct=round(100 * len(found) / size, 1),
                          loose=len(best), loose_pct=round(100 * len(best) / size, 1), pairs_main=sum(r["main"] for r in pair_rows if (r["part"], r["other_part"]) == (part, other))))
        for word, group in (("main", [r for r in rows if r["main"]]), ("loose_only", [r for r in rows if not r["main"]])):
            shown = rng.sample(group, min(len(group), 2 * SHEET_PAIRS if word == "main" else SHEET_PAIRS))
            save_sheets([(images[r["image"]], images[r["other_image"]], f"{r['score']:.2f}  {part} {r['image']} | {other} {r['other_image']}") for r in shown], out / "sheets", f"{part}_{other}_{word}")
    fields = ["part", "image", "other_part", "other_image", "score", "hash_distance", "byte_identical", "main", "loose", "number_gap"]
    write_csv(out / "pairs_71.csv", pair_rows, fields)
    write_csv(out / "images_71.csv", image_rows, fields)
    write_csv(out / "counts_71.csv", table, list(table[0]))
    blank = sum(d["blank"] for d in data.values())
    check(blank == 0, f"{blank} blank images")
    check(hash_missed == 0, f"{hash_missed} images have a pair above the cut-off that the picture hash missed")
    result = dict(run="count", counts=table, hash_missed=hash_missed)

    def report():
        print("\n\nSUMMARY (71)  RUN 2 OF 2: NEAR-IDENTICAL IMAGES BETWEEN THE PARTS  [Measured]")
        print(f"Cut-off {CUTOFF} (main) and {LOOSE_CUTOFF} (loose), hash limit {HASH_LIMIT}, all chosen on train pairs only.")
        print(f"\n{'images in':<10}{'compared with':<15}{'images':>7}{'same file':>11}{'near-identical':>16}{'%':>7}{'loose':>7}{'%':>7}")
        for r in table:
            print(f"{r['part']:<10}{r['other_part']:<15}{r['images']:>7}{r['byte_identical']:>11}{r['main']:>16}{r['main_pct']:>7}{r['loose']:>7}{r['loose_pct']:>7}")
        print(f"\nNUMBER TO LOOK FOR: {table[0]['main']} of the {table[0]['images']} test images have a near-identical train image.")
        print(f"The same for validation: {table[1]['main']} of {table[1]['images']}.")
    return result, report


def main():
    start = time.time()
    problems.clear()
    if (CUTOFF is None) != (LOOSE_CUTOFF is None):
        sys.exit("Set both cut-offs or neither.")
    run = "look" if CUTOFF is None else "count"
    out = WORK / "near_dup_71"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    print("CHECKS")
    folders = find_labels(INPUT)
    print(f"labels: {folders[0]}" + (f" (first of {len(folders)} copies)" if len(folders) > 1 else ""))
    images, split, sid = load_split(folders[0])
    result, report = (look if run == "look" else count)(images, split, out)
    result.update(script="71", split_sha256=sid, cutoff=CUTOFF, loose_cutoff=LOOSE_CUTOFF, hash_limit=HASH_LIMIT, grey_size=GREY_SIZE, blur=BLUR, hash_size=HASH_SIZE, seed=SEED,
                  opencv=cv2.__version__, numpy=np.__version__, minutes=round((time.time() - start) / 60, 1), problems=problems, label="Measured")
    (out / "summary_71.json").write_text(json.dumps(result, indent=2))
    target = pack(out, f"near_dup_71_{run}.zip")
    report()
    print(f"\nTime {result['minutes']} min. File to download: {target.name} ({target.stat().st_size / 1e6:.1f} MB)")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

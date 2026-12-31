import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

PHOTOS = 120
BOXES_PER_CLASS = {"both": 9, "model_only": 18, "label_only": 18}
SAMPLE_SEED = 73
CONF = 0.30
MATCH_IOU = 0.50
TOUCH_IOU = 0.10
TWICE_IOU = 0.90
TWO_NAMES_IOU = 0.70
TINY_PX = 10

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/tmp/irat73")
ULTRALYTICS = "8.4.26"
IMG_SIZE = 640
SCORE_BATCH = 16
SCORE_CONF = 0.001
ORIGINAL_SHA = "1a7dff2e2b086ad0"
VAL_MAP50 = 47.53
TOLERANCE = 0.30
SEED, TRAIN_RATIO, VAL_RATIO = 42, 0.80, 0.10
SPLIT_ID = "ce7bd7818deff77b"
EXPECTED_IMAGES = {"train": 6164, "val": 770, "test": 772}
EXPECTED_VAL_BOXES = 725
CLASS_MAP = {"D00": 0, "D10": 0, "D20": 1, "D40": 2}
NAMES = ["linear_crack", "alligator_crack", "pothole"]
SHORT = ["linear crack", "alligator crack", "pothole"]
COLOURS = [(255, 160, 0), (0, 200, 255), (60, 60, 255)]
PHOTO_SIDE, TILE_SIDE, STRIP = 720, 480, 30
MIN_CROP = 260
KINDS = ["same place, same class", "same place, other class", "overlaps, same class", "overlaps, other class", "nothing there"]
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


def find_inputs():
    labels, weights = [], []
    for folder, dirs, files in os.walk(INPUT, followlinks=True):
        here = Path(folder)
        if here.as_posix().endswith("India/train/annotations/xmls"):
            labels.append(here)
        dirs[:] = sorted(d for d in dirs if d != "images")
        weights += [here / f for f in files if f == "best.pt"]
    if not labels:
        sys.exit(f"Could not find the RDD2022 India labels under {INPUT}. Add the input joeljohn77/intelligent-road-quality-assessment-dataset.")
    original = [w for w in sorted(weights) if hashlib.sha256(w.read_bytes()).hexdigest().startswith(ORIGINAL_SHA)]
    if not original:
        sys.exit(f"Could not find the YOLO11s best.pt ({len(weights)} other best.pt files seen). Add Input > Notebook Output Files > irat-04-train-yolo11s.")
    return sorted(labels)[0], original[0]


def load_split(xml_dir):
    folder = xml_dir.parents[1] / "images"
    images = {Path(n).stem: folder / n for n in os.listdir(folder) if Path(n).suffix.lower() in (".jpg", ".jpeg", ".png")}
    labelled = {Path(n).stem for n in os.listdir(xml_dir) if n.endswith(".xml")}
    split = make_split(p.stem for p in sorted(images.values(), key=lambda p: p.name) if p.stem in labelled)
    sid = split_hash(split)
    good = [check(len(split[k]) == n, f"{k}: {len(split[k])} images (expected {n})") for k, n in EXPECTED_IMAGES.items()]
    good.append(check(len(set().union(*split.values())) == sum(map(len, split.values())), "no image name is in two parts"))
    good.append(check(sid.startswith(SPLIT_ID), f"split ID {sid[:16]} (expected {SPLIT_ID})"))
    if not all(good):
        sys.exit("The split is not the one used in training. Stopped before any image was opened. Paste the lines above.")
    return {s: images[s] for s in split["val"]}, sid


def read_label(xml_text, name="label"):
    root = ET.fromstring(xml_text)
    w, h = (int(root.find("size").find(k).text) for k in ("width", "height"))
    if w <= 0 or h <= 0:
        raise ValueError(f"{name} has image size {w} x {h}")
    boxes, ignored = [], []
    for obj in root.findall("object"):
        code = obj.find("name").text.strip()
        if code not in CLASS_MAP:
            ignored.append(code)
            continue
        boxes.append((CLASS_MAP[code], *(float(obj.find("bndbox").find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))))
    return dict(width=w, height=h, boxes=boxes, ignored=ignored)


def to_yolo(label):
    w, h, lines = label["width"], label["height"], []
    for c, x1, y1, x2, y2 in label["boxes"]:
        v = [max(0.0, min(1.0, a)) for a in ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)]
        lines.append(f"{c} " + " ".join(f"{a:.6f}" for a in v))
    return lines


def iou(a, b):
    wide, high = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if wide <= 0 or high <= 0:
        return 0.0
    inside = wide * high
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inside
    return inside / total if total > 0 else 0.0


def match(labels, found):
    pairs = sorted(((iou(a[1:5], b[1:5]), i, j) for i, a in enumerate(labels) for j, b in enumerate(found) if a[0] == b[0]), key=lambda p: (-p[0], p[1], p[2]))
    taken_i, taken_j = {}, {}
    for v, i, j in pairs:
        if v < MATCH_IOU:
            break
        if i not in taken_i and j not in taken_j:
            taken_i[i], taken_j[j] = j, i
    return taken_i, taken_j


def kind_of(box, others):
    same = max((iou(box[1:5], o[1:5]) for o in others if o[0] == box[0]), default=0.0)
    other = max((iou(box[1:5], o[1:5]) for o in others if o[0] != box[0]), default=0.0)
    if same >= MATCH_IOU:
        return KINDS[0]
    if other >= MATCH_IOU:
        return KINDS[1]
    if same >= TOUCH_IOU:
        return KINDS[2]
    return KINDS[3] if other >= TOUCH_IOU else KINDS[4]


def label_flags(label, k, real_size):
    c, x1, y1, x2, y2 = label["boxes"][k]
    rest = [b for i, b in enumerate(label["boxes"]) if i != k]
    flags = []
    if (label["width"], label["height"]) != real_size:
        flags.append("photo size wrong")
    if x2 <= x1 or y2 <= y1:
        flags.append("empty")
    elif min(x2 - x1, y2 - y1) < TINY_PX:
        flags.append("tiny")
    if x1 < -1 or y1 < -1 or x2 > label["width"] + 1 or y2 > label["height"] + 1:
        flags.append("outside photo")
    if any(b[0] == c and iou(b[1:], (x1, y1, x2, y2)) >= TWICE_IOU for b in rest):
        flags.append("drawn twice")
    if any(b[0] != c and iou(b[1:], (x1, y1, x2, y2)) >= TWO_NAMES_IOU for b in rest):
        flags.append("two names")
    return flags


def get_library():
    os.environ["WANDB_MODE"] = "disabled"
    try:
        import ultralytics
        assert ultralytics.__version__ == ULTRALYTICS
    except (ImportError, AssertionError):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"ultralytics=={ULTRALYTICS}"], check=True)
        for m in [m for m in sys.modules if m.split(".")[0] == "ultralytics"]:
            del sys.modules[m]
        import ultralytics
    ultralytics.settings.update({"wandb": False})
    import torch
    if torch.cuda.is_available():
        sys.exit("A GPU is attached and this script does not need one. Set the accelerator to None and run it again.")
    return ultralytics.__version__


def detect(weights, paths, labels):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    check(list(model.names.values()) == NAMES, f"classes {list(model.names.values())}")
    pool = TMP / "val"
    shutil.rmtree(pool, ignore_errors=True)
    for kind in ("images", "labels"):
        (pool / kind / "val").mkdir(parents=True)
    for s, p in paths.items():
        shutil.copyfile(p, pool / "images" / "val" / p.name)
        (pool / "labels" / "val" / f"{s}.txt").write_text("\n".join(to_yolo(labels[s])))
    yaml = pool / "val.yaml"
    yaml.write_text(f"path: {pool}\ntrain: images/val\nval: images/val\nnc: {len(NAMES)}\nnames: {NAMES}\n")
    t = time.time()
    score = model.val(data=str(yaml), split="val", imgsz=IMG_SIZE, batch=SCORE_BATCH, conf=SCORE_CONF, device="cpu", verbose=False, plots=False, project=str(TMP / "runs"), name="val", exist_ok=True)
    print(f"  validation photos scored, {time.time() - t:.0f} s", flush=True)
    found = {}
    for n, (s, p) in enumerate(paths.items(), 1):
        b = model.predict(str(p), imgsz=IMG_SIZE, conf=CONF, device="cpu", verbose=False)[0].boxes
        found[s] = [(int(c), *map(float, xy), float(v)) for c, xy, v in zip(b.cls.tolist(), b.xyxy.tolist(), b.conf.tolist())]
        if n % 200 == 0 or n == len(paths):
            print(f"  boxes at {CONF:.2f}: {n} of {len(paths)} photos, {time.time() - t:.0f} s", flush=True)
    return found, float(score.box.map50 * 100)


def in_photo_pixels(label, real_size):
    fx, fy = real_size[0] / label["width"], real_size[1] / label["height"]
    return [(c, x1 * fx, y1 * fy, x2 * fx, y2 * fy) for c, x1, y1, x2, y2 in label["boxes"]]


def compare(labels, found, sizes):
    label_rows, model_rows = [], []
    for s in sorted(labels):
        mine, theirs = in_photo_pixels(labels[s], sizes[s]), found[s]
        hit_label, hit_model = match(mine, theirs)
        for k, b in enumerate(mine):
            label_rows.append(dict(image=s, number=k + 1, **{"class": NAMES[b[0]]}, x1=b[1], y1=b[2], x2=b[3], y2=b[4], source="both" if k in hit_label else "label_only",
                                   kind="matched" if k in hit_label else kind_of(b, theirs), flags="; ".join(label_flags(labels[s], k, sizes[s]))))
        for k, b in enumerate(theirs):
            model_rows.append(dict(image=s, number=k + 1, **{"class": NAMES[b[0]]}, x1=round(b[1], 1), y1=round(b[2], 1), x2=round(b[3], 1), y2=round(b[4], 1), conf=round(b[5], 4),
                                   source="both" if k in hit_model else "model_only", kind="matched" if k in hit_model else kind_of(b, mine)))
    return label_rows, model_rows


def pick_boxes(label_rows, model_rows, rng):
    picked = []
    for source, n in BOXES_PER_CLASS.items():
        rows = model_rows if source == "model_only" else label_rows
        for c in NAMES:
            group = [r for r in rows if r["source"] == source and r["class"] == c]
            picked += rng.sample(group, min(n, len(group)))
    rng.shuffle(picked)
    return picked


def tag(img, words, x, y):
    (wide, high), _ = cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (int(x), int(y) - high - 3), (int(x) + wide + 4, int(y) + 4), (255, 255, 255), -1)
    cv2.putText(img, words, (int(x) + 2, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def framed(img, words):
    strip = np.full((STRIP, img.shape[1], 3), 255, np.uint8)
    cv2.putText(strip, words, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return cv2.copyMakeBorder(np.vstack([strip, img]), 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(120, 120, 120))


def photo_tile(img, rows, number):
    h, w = img.shape[:2]
    scale = PHOTO_SIDE / max(h, w)
    out = np.full((PHOTO_SIDE, PHOTO_SIDE, 3), 200, np.uint8)
    small = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    for r in rows:
        c = COLOURS[NAMES.index(r["class"])]
        x1, y1, x2, y2 = (round(r[k] * scale) for k in ("x1", "y1", "x2", "y2"))
        cv2.rectangle(small, (x1, y1), (x2, y2), c, 2)
        tag(small, f"{r['number']} {SHORT[NAMES.index(r['class'])]}", max(2, min(x1, small.shape[1] - 170)), y1 - 6 if y1 > 24 else min(y2 + 20, small.shape[0] - 6))
    out[:small.shape[0], :small.shape[1]] = small
    return framed(out, f"photo {number}   {len(rows)} label{'' if len(rows) == 1 else 's'}")


def crop_window(box, w, h):
    x1, y1, x2, y2 = box
    side = min(max(2 * max(x2 - x1, y2 - y1), MIN_CROP), w, h)
    left = min(max((x1 + x2) / 2 - side / 2, 0), w - side)
    top = min(max((y1 + y2) / 2 - side / 2, 0), h - side)
    return int(left), int(top), int(side)


def box_tile(img, r, number):
    h, w = img.shape[:2]
    left, top, side = crop_window([r[k] for k in ("x1", "y1", "x2", "y2")], w, h)
    scale = TILE_SIDE / side
    part = cv2.resize(img[top:top + side, left:left + side], (TILE_SIDE, TILE_SIDE), interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    x1, y1, x2, y2 = (round((r[k] - o) * scale) for k, o in (("x1", left), ("y1", top), ("x2", left), ("y2", top)))
    cv2.rectangle(part, (max(x1, 1), max(y1, 1)), (min(x2, TILE_SIDE - 2), min(y2, TILE_SIDE - 2)), (0, 255, 255), 2)
    return framed(part, f"box {number}   {SHORT[NAMES.index(r['class'])]}?")


def save_sheets(tiles, columns, rows, folder, stem):
    folder.mkdir(parents=True, exist_ok=True)
    made = 0
    for start in range(0, len(tiles), columns * rows):
        part = tiles[start:start + columns * rows]
        part += [np.full_like(part[0], 255)] * (-len(part) % columns)
        made += 1
        sheet = np.vstack([np.hstack(part[k:k + columns]) for k in range(0, len(part), columns)])
        if not cv2.imwrite(str(folder / f"{stem}_{made:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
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


def main():
    start = time.time()
    problems.clear()
    out = WORK / "label_check_73"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    version = get_library()
    print("CHECKS")
    xml_dir, weights = find_inputs()
    paths, sid = load_split(xml_dir)
    paths = {s: paths[s] for s in sorted(paths)}
    with ThreadPoolExecutor(32) as pool:
        labels = dict(zip(paths, pool.map(lambda s: read_label((xml_dir / f"{s}.xml").read_bytes(), s), paths)))
        pictures = dict(zip(paths, pool.map(lambda s: cv2.imread(str(paths[s])), paths)))
    broken = [s for s, p in pictures.items() if p is None]
    if broken:
        sys.exit(f"{len(broken)} validation photos cannot be opened, for example {broken[:3]}. Paste this line.")
    sizes = {s: (p.shape[1], p.shape[0]) for s, p in pictures.items()}
    total = sum(len(v["boxes"]) for v in labels.values())
    check(total == EXPECTED_VAL_BOXES, f"{total} validation labels (expected {EXPECTED_VAL_BOXES})")

    found, map50 = detect(weights, paths, labels)
    check(abs(map50 - VAL_MAP50) <= TOLERANCE, f"validation mAP@0.5 {map50:.2f}% (saved value {VAL_MAP50}%)")
    label_rows, model_rows = compare(labels, found, sizes)
    number = {(r["source"], r["class"]): 0 for r in label_rows + model_rows}
    number.update(Counter((r["source"], r["class"]) for r in label_rows))
    number.update(Counter((r["source"], r["class"]) for r in model_rows if r["source"] == "model_only"))
    hits = sum(r["source"] == "both" for r in label_rows)
    check(hits == sum(r["source"] == "both" for r in model_rows), f"{hits} labels are matched one to one with model boxes")

    rng = random.Random(SAMPLE_SEED)
    sample = rng.sample(sorted(paths), min(PHOTOS, len(paths)))
    by_image = {s: [r for r in label_rows if r["image"] == s] for s in sample}
    photo_sheets = save_sheets([photo_tile(pictures[s], by_image[s], k) for k, s in enumerate(sample, 1)], 2, 2, out / "sheets", "photos")
    chosen = pick_boxes(label_rows, model_rows, rng)
    box_sheets = save_sheets([box_tile(pictures[r["image"]], r, k) for k, r in enumerate(chosen, 1)], 3, 3, out / "sheets", "boxes")

    key_photos = [dict(photo=k, image=s, labels=len(by_image[s]), other_codes=" ".join(labels[s]["ignored"])) for k, s in enumerate(sample, 1)]
    key_labels = [dict(label=f"{k}-{r['number']}", photo=k, image=s, **{"class": r["class"]}, source=r["source"], kind=r["kind"], flags=r["flags"]) for k, s in enumerate(sample, 1) for r in by_image[s]]
    write_csv(out / "key_photos_73.csv", key_photos, ["photo", "image", "labels", "other_codes"])
    write_csv(out / "key_photo_labels_73.csv", key_labels, ["label", "photo", "image", "class", "source", "kind", "flags"])
    write_csv(out / "key_boxes_73.csv", [dict(box=k, image=r["image"], number=r["number"], **{"class": r["class"]}, source=r["source"], kind=r["kind"]) for k, r in enumerate(chosen, 1)], ["box", "image", "number", "class", "source", "kind"])
    write_csv(out / "label_verdicts_photos_73.csv", [dict(photo=r["photo"]) for r in key_photos], ["photo", "missing_linear", "missing_alligator", "missing_pothole", "unsure_missing"])
    write_csv(out / "label_verdicts_labels_73.csv", [dict(label=r["label"]) for r in key_labels], ["label", "verdict"])
    write_csv(out / "label_verdicts_boxes_73.csv", [dict(box=k) for k in range(1, len(chosen) + 1)], ["box", "verdict"])
    write_csv(out / "labels_73.csv", label_rows, ["image", "number", "class", "x1", "y1", "x2", "y2", "source", "kind", "flags"])
    write_csv(out / "model_boxes_73.csv", model_rows, ["image", "number", "class", "x1", "y1", "x2", "y2", "conf", "source", "kind"])
    counts = [{"source": s, "class": c, "boxes": number.get((s, c), 0)} for s in BOXES_PER_CLASS for c in NAMES]
    write_csv(out / "counts_73.csv", counts, ["source", "class", "boxes"])

    check(photo_sheets == -(-len(sample) // 4) and len(set(sample)) == len(sample), f"{len(sample)} random photos with {len(key_labels)} labels on {photo_sheets} sheets")
    check(box_sheets == -(-len(chosen) // 9) and len(chosen) > 0, f"{len(chosen)} mixed boxes on {box_sheets} sheets")
    check({r["image"] for r in label_rows + model_rows} <= set(paths), "only validation photos were used")
    flags = Counter(f for r in label_rows for f in r["flags"].split("; ") if f)
    ignored = Counter(c for v in labels.values() for c in v["ignored"])
    kinds = {name: {k: sum(r["kind"] == k and r["source"] == name for r in rows) for k in KINDS} for name, rows in (("model_only", model_rows), ("label_only", label_rows))}
    empty = sum(not v["boxes"] for v in labels.values())
    result = dict(script="73", label="Measured", split_sha256=sid, val_images=len(paths), val_labels=total, photos_without_labels=empty, photos=len(sample), photo_labels=len(key_labels), boxes=len(chosen), map50=round(map50, 2), conf=CONF, match_iou=MATCH_IOU,
                  counts=counts, kinds=kinds, flags=dict(flags), other_codes=dict(ignored), sample_seed=SAMPLE_SEED, ultralytics=version, opencv=cv2.__version__, minutes=round((time.time() - start) / 60, 1), problems=problems)
    (out / "summary_73.json").write_text(json.dumps(result, indent=2))
    target = pack(out, "label_check_73.zip")

    print("\n\nSUMMARY (73)  SHEETS FOR CHECKING THE VALIDATION LABELS  [Measured]")
    print(f"Only the {len(paths)} validation photos were opened. {total} labels; {empty} photos have none. YOLO11s at {CONF:.2f}, CPU only.")
    print(f"\n{'damage':<17}{'found by both':>15}{'model only':>12}{'label only':>12}")
    for c in NAMES:
        print(f"{c:<17}" + "".join(f"{number.get((s, c), 0):>{w}}" for s, w in zip(BOXES_PER_CLASS, (15, 12, 12))))
    print(f"\n{'what is at that place':<27}{'model only':>12}{'label only':>12}")
    for k in KINDS:
        print(f"{k:<27}{kinds['model_only'][k]:>12}{kinds['label_only'][k]:>12}")
    print("\nFaults a computer can see: " + (", ".join(f"{k} {v}" for k, v in sorted(flags.items())) or "none"))
    print("Label codes left out in training: " + (", ".join(f"{k} {v}" for k, v in sorted(ignored.items())) or "none"))
    print(f"\nTime {result['minutes']} min. File to download: {target.name} ({target.stat().st_size / 1e6:.1f} MB)")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

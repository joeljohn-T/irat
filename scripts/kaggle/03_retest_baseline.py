# ---------------------------------------------------------------------------
# IRAT major project | Phase 2 (Detector) | Tier 1
#
# WHAT IT DOES
#   1. Rebuilds the minor project's RDD2022 India split (seed 42, 80/10/10) and
#      saves the exact image list, so every later model uses the same images.
#   2. Re-tests the frozen YOLOv8s model (best.pt) on the validation and test
#      images, scored two ways:
#        standard : confidence 0.001, the normal way to compute mAP
#        cut_030  : confidence 0.30, the way the minor paper computed it
#   3. Reports precision and recall at confidence 0.30 exactly, and speed.
#   No training. The test images are not used to choose anything.
#
# HOW TO RUN (Kaggle, GPU T4, Internet on)
#   Inputs: intelligent-road-quality-assessment-dataset  and  trained-models
#   Paste into one cell and run. About 5 to 10 minutes.
#
# EXPECTED
#   Every check says OK. test / cut_030 gives mAP@0.5 = 51.22%.
#   test / standard is the number to use as the Phase 2 baseline.
#
# PASTE BACK
#   Everything from "CHECKS" to the end.
# ---------------------------------------------------------------------------
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ULTRALYTICS = "8.4.26"                      # version used in March 2026
try:
    import ultralytics
    assert ultralytics.__version__ == ULTRALYTICS
except (ImportError, AssertionError):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"ultralytics=={ULTRALYTICS}"], check=True)
    for m in [m for m in sys.modules if m.split(".")[0] == "ultralytics"]:
        del sys.modules[m]
    import ultralytics

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

# ---------------- settings (environment variables are only for testing) ----
INPUT = Path(os.environ.get("IRAT_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("IRAT_WORK", "/kaggle/working"))
SEED, TRAIN_RATIO, VAL_RATIO = 42, 0.80, 0.10
CLASS_MAP = {"D00": 0, "D10": 0, "D20": 1, "D40": 2}
NAMES = ["linear_crack", "alligator_crack", "pothole"]
IMG_SIZE = 640
REPORT_CONF = 0.30                          # irat/config.py YOLO_CONF
SCORING = {"standard": 0.001, "cut_030": REPORT_CONF}
MODEL_SHA256 = "8031a5df3448aaddb11f45a3a2aafe05ecc93f5c28576854edee5699aed93d2f"

# Values printed by the minor project's notebook
EXPECTED_IMAGES = {"train": 6164, "val": 770, "test": 772}
EXPECTED_BOXES = {"train": 1282 + 1598 + 2518, "val": 725, "test": 708}
LOCKED = {"map50": 51.22, "map50_95": 24.35, "precision": 58.78, "recall": 40.84}   # test, cut_030
TOLERANCE = 0.30                            # percentage points, for GPU differences

OUT = WORK / "phase2_baseline"
DATA = WORK / "yolo_dataset"
OUT.mkdir(parents=True, exist_ok=True)
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def find_one(what, hits):
    hits = sorted(hits)
    if not hits:
        sys.exit(f"Could not find {what} under {INPUT}. Add the two datasets named at the top as inputs.")
    return hits[0]


def to_yolo(xml_path):
    """Same conversion as the minor project: boxes as class, centre, size (0 to 1)."""
    root = ET.parse(xml_path).getroot()
    w, h = (int(root.find("size").find(k).text) for k in ("width", "height"))
    if w <= 0 or h <= 0:
        raise ValueError(f"{xml_path.name} has image size {w} x {h}")
    lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip()
        if name not in CLASS_MAP:
            continue
        x1, y1, x2, y2 = (float(obj.find("bndbox").find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        v = [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
        v = [max(0.0, min(1.0, a)) for a in v]
        lines.append(f"{CLASS_MAP[name]} " + " ".join(f"{a:.6f}" for a in v))
    return lines


# ---------------- 1. find the inputs ----------------
xml_dir = find_one("RDD2022 India labels", INPUT.glob("**/India/train/annotations/xmls"))
img_dir = xml_dir.parents[1] / "images"
model_file = find_one("best.pt", INPUT.glob("**/rdd2022_india_s/weights/best.pt"))

# ---------------- 2. rebuild the split exactly as in March ----------------
images = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
stems = [p.stem for p in sorted(images.values(), key=lambda p: p.name) if (xml_dir / f"{p.stem}.xml").exists()]
random.seed(SEED)
random.shuffle(stems)
n_train, n_val = int(len(stems) * TRAIN_RATIO), int(len(stems) * VAL_RATIO)
split = {"train": stems[:n_train], "val": stems[n_train:n_train + n_val], "test": stems[n_train + n_val:]}

rows, boxes = [], {}
for part, names in split.items():
    (DATA / "images" / part).mkdir(parents=True, exist_ok=True)
    (DATA / "labels" / part).mkdir(parents=True, exist_ok=True)
    boxes[part] = 0
    for s in names:
        link = DATA / "images" / part / images[s].name
        if not link.exists():
            link.symlink_to(images[s])      # a link, so no disk space is used
        lines = to_yolo(xml_dir / f"{s}.xml")
        (DATA / "labels" / part / f"{s}.txt").write_text("\n".join(lines))
        boxes[part] += len(lines)
        rows.append((s, part, len(lines)))

pd.DataFrame(rows, columns=["image", "split", "boxes"]).to_csv(OUT / "rdd2022_india_split.csv", index=False)
split_id = hashlib.sha256("\n".join(f"{a},{b}" for a, b, _ in rows).encode()).hexdigest()
yaml = DATA / "dataset.yaml"
yaml.write_text(f"path: {DATA}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                f"nc: {len(NAMES)}\nnames: {NAMES}\n")

print("\nCHECKS")
for part in split:
    check(len(split[part]) == EXPECTED_IMAGES[part], f"{part}: {len(split[part])} images (March {EXPECTED_IMAGES[part]})")
    check(boxes[part] == EXPECTED_BOXES[part], f"{part}: {boxes[part]} boxes (March {EXPECTED_BOXES[part]})")
check(len(set(stems)) == len(stems) and not set(split["train"]) & set(split["val"] + split["test"]),
      "no image is in two splits")
check(hashlib.sha256(model_file.read_bytes()).hexdigest() == MODEL_SHA256, "best.pt is the frozen minor-project model")

# ---------------- 3. test the model ----------------
device = 0 if torch.cuda.is_available() else "cpu"
model = YOLO(str(model_file))
check(list(model.names.values()) == NAMES, f"classes {list(model.names.values())}")

results, per_class, at_cut = [], [], []
for part in ("val", "test"):
    for scoring, conf in SCORING.items():
        b = model.val(data=str(yaml), split=part, imgsz=IMG_SIZE, batch=16, conf=conf, device=device,
                      verbose=False, plots=False, project=str(OUT), name=f"{part}_{scoring}", exist_ok=True).box
        p, r = b.mp * 100, b.mr * 100
        results.append(dict(split=part, scoring=scoring, conf=conf, map50=b.map50 * 100, map50_95=b.map * 100,
                            precision=p, recall=r, f1=2 * p * r / (p + r) if p + r > 0 else 0.0))
        for i, c in enumerate(b.ap_class_index):
            per_class.append(dict(split=part, scoring=scoring, name=NAMES[int(c)],
                                  ap50=b.ap50[i] * 100, ap50_95=b.ap[i] * 100))
            if scoring == "standard":       # precision and recall read off the curve at 0.30 exactly
                at_cut.append(dict(split=part, conf=REPORT_CONF, name=NAMES[int(c)],
                                   precision=np.interp(REPORT_CONF, b.px, b.p_curve[i]) * 100,
                                   recall=np.interp(REPORT_CONF, b.px, b.r_curve[i]) * 100))

results, per_class, at_cut = map(pd.DataFrame, (results, per_class, at_cut))

# ---------------- 4. speed, one image at a time ----------------
sample = [str(images[s]) for s in split["test"][:110]]
ms = []
for path in sample:
    if device != "cpu":
        torch.cuda.synchronize()
    t = time.perf_counter()
    model.predict(path, imgsz=IMG_SIZE, conf=REPORT_CONF, device=device, verbose=False)
    ms.append((time.perf_counter() - t) * 1000)
ms = np.array(ms[10:] if len(ms) > 20 else ms)        # the first images are warm-up
speed = dict(device=torch.cuda.get_device_name(0) if device != "cpu" else "cpu", images=len(ms),
             mean_ms=float(ms.mean()), median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
             fps=float(1000 / ms.mean()), includes="reading the image, resizing, model, box filtering")

# ---------------- 5. report ----------------
old = results[(results.split == "test") & (results.scoring == "cut_030")].iloc[0]
new = results[(results.split == "test") & (results.scoring == "standard")].iloc[0]
for k, v in LOCKED.items():
    check(abs(old[k] - v) <= TOLERANCE, f"test, cut_030, {k}: {old[k]:.2f}% (minor paper {v:.2f}%)")

results.to_csv(OUT / "baseline_results.csv", index=False)
per_class.to_csv(OUT / "baseline_per_class.csv", index=False)
at_cut.to_csv(OUT / "baseline_at_conf_030.csv", index=False)
(OUT / "baseline_info.json").write_text(json.dumps(dict(
    ultralytics=ultralytics.__version__, torch=torch.__version__, split_sha256=split_id,
    model_sha256=MODEL_SHA256, speed=speed, problems=problems), indent=2))

pd.set_option("display.width", 160)
print("\nMAIN RESULTS (%)")
print(results.assign(conf=results["conf"].astype(str)).round(2).to_string(index=False))
print("\nAP@0.5 PER CLASS, STANDARD SCORING (%)")
print(per_class[per_class.scoring == "standard"].round(2).to_string(index=False))
print("\nPRECISION AND RECALL AT CONFIDENCE 0.30 (%), used later for the map's detection rate")
print(at_cut.round(2).to_string(index=False))
print(f"\nSPEED  {speed['mean_ms']:.1f} ms per image, {speed['fps']:.1f} fps, {speed['device']} (minimum 15 fps)")
print(f"SPLIT ID  {split_id[:16]}")
print(f"\nMinor paper's way   mAP@0.5 {old.map50:.2f}%   mAP@0.5:0.95 {old.map50_95:.2f}%")
print(f"Standard way        mAP@0.5 {new.map50:.2f}%   mAP@0.5:0.95 {new.map50_95:.2f}%   <- Phase 2 baseline")
print(f"\nFiles saved in {OUT}")
print("RESULT:", "baseline reproduced" if not problems else "look at the PROBLEM lines")

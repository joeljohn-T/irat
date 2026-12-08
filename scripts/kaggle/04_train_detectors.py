# ---------------------------------------------------------------------------
# IRAT major project | Phase 2 (Detector) | Tier 1
#
# WHAT IT DOES
#   Trains YOLO11s and RT-DETR-l on the same RDD2022 India split as the
#   YOLOv8s baseline (seed 42, split ID ce7bd7818deff77b).
#     MODE = "trial" : 3 epochs of each model. Catches errors and estimates time.
#     MODE = "full"  : 100 epochs of the one model named in FULL_MODEL.
#   The test images are never copied or read here. They are used once, later,
#   in the comparison script.
#
# HOW TO RUN (Kaggle, accelerator "GPU T4 x2", Internet on)
#   Input: intelligent-road-quality-assessment-dataset
#   Trial: leave MODE = "trial", paste into one cell, run it.
#   Full : set MODE = "full" and FULL_MODEL, then Save Version > Save & Run All.
#          One model per version. Do this only after the trial has been checked.
#
# EXPECTED
#   Every check says OK and the split ID starts with ce7bd7818deff77b.
#   Trial: a time estimate for each model. Its accuracy means nothing yet.
#   Full : validation mAP@0.5 beside the YOLOv8s value, 46.81%.
#
# PASTE BACK
#   Everything from "SUMMARY" to the end, and any error.
# ---------------------------------------------------------------------------
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

# ---------------- CHANGE THESE TWO ONLY ----------------
MODE = "trial"                              # "trial" or "full"
FULL_MODEL = "yolo11s"                      # "yolo11s" or "rtdetr-l" (used when MODE = "full")

# ---------------- settings (environment variables are only for testing) ----
TESTING = os.environ.get("IRAT_TEST") == "1"        # tiny fake dataset on a CPU
MODE = os.environ.get("IRAT_MODE", MODE)
FULL_MODEL = os.environ.get("IRAT_MODEL", FULL_MODEL)
INPUT = Path(os.environ.get("IRAT_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("IRAT_WORK", "/kaggle/working"))
TMP = Path(os.environ.get("IRAT_TMP", "/tmp/irat"))  # fast disk, not kept as output

ULTRALYTICS = "8.4.26"                      # same version as the baseline
SEED, TRAIN_RATIO, VAL_RATIO = 42, 0.80, 0.10
CLASS_MAP = {"D00": 0, "D10": 0, "D20": 1, "D40": 2}
NAMES = ["linear_crack", "alligator_crack", "pothole"]
SPLIT_ID = "ce7bd7818deff77b"
EXPECTED_IMAGES = {"train": 6164, "val": 770, "test": 772}
EXPECTED_BOXES = {"train": 5398, "val": 725}
FULL_EPOCHS, TRIAL_EPOCHS = 100, 3
GPU_HOUR_LIMIT = 12                         # above this in total, decide before starting
BASELINE_VAL = {"map50": 46.81, "map50_95": 20.09}   # YOLOv8s, val, standard scoring [Measured]

# Settings the YOLOv8s baseline used in March 2026, shared by both models
COMMON = dict(imgsz=640, seed=0, patience=0, degrees=5, translate=0.1, scale=0.5, fliplr=0.5, mosaic=1.0,
              close_mosaic=10, mixup=0.1, copy_paste=0.1, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4)
MODELS = {
    "yolo11s": dict(batch=32, optimizer="auto"),    # identical to the baseline
    # RT-DETR is a transformer. "auto" would give it a learning rate about 14 times
    # its usual one, and batch 32 may not fit on two T4s. STATE THIS IN THE PAPER.
    "rtdetr-l": dict(batch=16, nbs=16, optimizer="AdamW", lr0=0.0001, momentum=0.9, weight_decay=0.0001,
                     warmup_bias_lr=0.0, deterministic=False),
}
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def make_split(stems_sorted_by_file_name):
    """The March split: shuffle with seed 42, then 80/10/10. Same as script 03."""
    stems = list(stems_sorted_by_file_name)
    random.seed(SEED)
    random.shuffle(stems)
    a, b = int(len(stems) * TRAIN_RATIO), int(len(stems) * VAL_RATIO)
    return {"train": stems[:a], "val": stems[a:a + b], "test": stems[a + b:]}


def split_hash(split):
    """Same fingerprint as script 03."""
    return hashlib.sha256("\n".join(f"{s},{part}" for part in split for s in split[part]).encode()).hexdigest()


def to_yolo(xml_text, name="label"):
    """Same conversion as the baseline: boxes as class, centre, size (0 to 1)."""
    root = ET.fromstring(xml_text)
    w, h = (int(root.find("size").find(k).text) for k in ("width", "height"))
    if w <= 0 or h <= 0:
        raise ValueError(f"{name} has image size {w} x {h}")
    lines = []
    for obj in root.findall("object"):
        code = obj.find("name").text.strip()
        if code not in CLASS_MAP:
            continue
        x1, y1, x2, y2 = (float(obj.find("bndbox").find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        v = [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
        v = [max(0.0, min(1.0, a)) for a in v]
        lines.append(f"{CLASS_MAP[code]} " + " ".join(f"{a:.6f}" for a in v))
    return lines


def seconds_per_epoch(elapsed):
    """Elapsed seconds at the end of each epoch -> typical epoch. Epoch 1 includes start-up, so it is left out."""
    if len(elapsed) < 2:
        raise ValueError("need at least 2 epochs to estimate the time")
    return median(b - a for a, b in zip(elapsed, elapsed[1:]))


def read_log(path):
    """Ultralytics results.csv -> list of {column: number}."""
    rows = [r.split(",") for r in Path(path).read_text().strip().splitlines()]
    head = [c.strip() for c in rows[0]]
    return [dict(zip(head, map(float, r))) for r in rows[1:]]


def prepare_data():
    """Rebuild the split, then copy ONLY the train and val images to the fast disk."""
    hits = sorted(INPUT.glob("**/India/train/annotations/xmls"))
    if not hits:
        sys.exit(f"Could not find the RDD2022 India labels under {INPUT}. Add the dataset named at the top as an input.")
    xml_dir = hits[0]
    images = {p.stem: p for p in (xml_dir.parents[1] / "images").iterdir()
              if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    labelled = {p.stem for p in xml_dir.iterdir() if p.suffix == ".xml"}
    split = make_split(p.stem for p in sorted(images.values(), key=lambda p: p.name) if p.stem in labelled)

    data, boxes = TMP / "yolo_dataset", {}
    shutil.rmtree(data, ignore_errors=True)         # no leftovers from an earlier run
    for part in ("train", "val"):                   # the test images stay out on purpose
        for kind in ("images", "labels"):
            (data / kind / part).mkdir(parents=True)

        def one(s):
            shutil.copyfile(images[s], data / "images" / part / images[s].name)
            lines = to_yolo((xml_dir / f"{s}.xml").read_bytes(), s)
            (data / "labels" / part / f"{s}.txt").write_text("\n".join(lines))
            return len(lines)

        with ThreadPoolExecutor(32) as pool:        # Kaggle input storage is slow one file at a time
            boxes[part] = sum(pool.map(one, split[part]))

    yaml = data / "dataset.yaml"
    yaml.write_text(f"path: {data}\ntrain: images/train\nval: images/val\nnc: {len(NAMES)}\nnames: {NAMES}\n")

    print("\nCHECKS")
    sid = split_hash(split)
    good = [not (set(split["train"]) & set(split["val"] + split["test"])) and not set(split["val"]) & set(split["test"])]
    check(good[0], "no image is in two splits")
    if not TESTING:
        good.append(check(sid.startswith(SPLIT_ID), f"split ID {sid[:16]} (baseline {SPLIT_ID})"))
        for part, n in EXPECTED_IMAGES.items():
            good.append(check(len(split[part]) == n, f"{part}: {len(split[part])} images (baseline {n})"))
        for part, n in EXPECTED_BOXES.items():
            good.append(check(boxes[part] == n, f"{part}: {boxes[part]} boxes (baseline {n})"))
    if not all(good):
        sys.exit("The split is not the baseline split. Stopped before training. Paste the lines above.")
    return yaml, sid


def train_one(name, epochs, yaml, device, out):
    """Train one model, then score its best weights on the validation images the standard way."""
    import torch
    from ultralytics import RTDETR, YOLO
    load = RTDETR if name.startswith("rtdetr") else YOLO
    settings = {**COMMON, **MODELS[name]}
    if TESTING:
        settings.update(imgsz=192, batch=4, workers=0)      # RT-DETR needs 300+ positions per image
    folder = out / name
    shutil.rmtree(folder, ignore_errors=True)
    print(f"\n{'=' * 20} {name}: {epochs} epochs {'=' * 20}")
    start = time.time()
    model = load(str(TMP / f"{name}.pt"))           # COCO weights, downloaded the first time
    model.train(data=str(yaml), epochs=epochs, device=device, project=str(out), name=name, exist_ok=True, **settings)
    hours = (time.time() - start) / 3600
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log = read_log(folder / "results.csv")
    check(len(log) == epochs, f"{name}: {len(log)} of {epochs} epochs finished")
    check(all(math.isfinite(v) for r in log for k, v in r.items() if "loss" in k), f"{name}: no loss became NaN")

    best = load(str(folder / "weights" / "best.pt"))
    check(list(best.names.values()) == NAMES, f"{name}: classes {list(best.names.values())}")
    b = best.val(data=str(yaml), split="val", imgsz=settings["imgsz"], batch=16, conf=0.001,
                 device="cpu" if device == "cpu" else 0, verbose=False, plots=False,
                 project=str(out), name=f"{name}_val", exist_ok=True).box
    sec = seconds_per_epoch([r["time"] for r in log])
    return dict(
        model=name, epochs=epochs, hours=hours, seconds_per_epoch=sec, full_run_hours=sec * FULL_EPOCHS / 3600,
        parameters_million=sum(p.numel() for p in best.model.parameters()) / 1e6,
        best_epoch=int(max(log, key=lambda r: r["metrics/mAP50-95(B)"])["epoch"]),
        val_map50=float(b.map50 * 100), val_map50_95=float(b.map * 100),
        val_precision=float(b.mp * 100), val_recall=float(b.mr * 100),
        val_ap50_per_class={NAMES[int(c)]: float(b.ap50[i] * 100) for i, c in enumerate(b.ap_class_index)},
        best_pt_sha256=hashlib.sha256((folder / "weights" / "best.pt").read_bytes()).hexdigest(),
        settings=settings)


def main():
    if MODE not in ("trial", "full") or FULL_MODEL not in MODELS:
        sys.exit(f'MODE must be "trial" or "full", and FULL_MODEL one of {list(MODELS)}.')
    os.environ["WANDB_MODE"] = "disabled"           # no login question during a background run
    try:
        import ultralytics
        assert ultralytics.__version__ == ULTRALYTICS
    except (ImportError, AssertionError):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"ultralytics=={ULTRALYTICS}"], check=True)
        for m in [m for m in sys.modules if m.split(".")[0] == "ultralytics"]:
            del sys.modules[m]
        import ultralytics
    import torch
    ultralytics.settings.update({"wandb": False})

    gpus = torch.cuda.device_count()
    if gpus != 2 and not TESTING:
        sys.exit(f'Found {gpus} GPU(s). Set the accelerator to "GPU T4 x2" and run again.')
    device = "cpu" if TESTING else [0, 1]
    TMP.mkdir(parents=True, exist_ok=True)
    out = WORK / f"phase2_{MODE}"
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(TMP)                                   # downloads land here, not in the saved output

    yaml, sid = prepare_data()
    todo = list(MODELS) if MODE == "trial" else [FULL_MODEL]
    epochs = int(os.environ.get("IRAT_EPOCHS", TRIAL_EPOCHS if MODE == "trial" else FULL_EPOCHS))
    done = []
    for name in todo:
        try:
            done.append(train_one(name, epochs, yaml, device, out))
        except Exception as e:                      # one model failing must not hide the other's result
            traceback.print_exc()
            check(False, f"{name} failed: {type(e).__name__}: {str(e)[:300]}")

    info = dict(mode=MODE, ultralytics=ultralytics.__version__, torch=torch.__version__, split_sha256=sid,
                gpus=[torch.cuda.get_device_name(i) for i in range(gpus)], results=done, problems=problems)
    (out / f"summary_{MODE}_{'_'.join(todo)}.json").write_text(json.dumps(info, indent=2))

    print("\n\nSUMMARY")
    print(f"MODE {MODE}   SPLIT ID {sid[:16]}   ultralytics {ultralytics.__version__}   torch {torch.__version__}")
    for r in done:
        print(f"\n{r['model']}: {r['parameters_million']:.1f} million parameters, {r['epochs']} epochs "
              f"in {r['hours']:.2f} hours, {r['seconds_per_epoch']:.0f} s per epoch")
        if MODE == "trial":
            print(f"  full run ({FULL_EPOCHS} epochs) would take about {r['full_run_hours']:.1f} hours")
            print(f"  validation mAP@0.5 {r['val_map50']:.2f}% after {r['epochs']} epochs (only shows it is learning)")
        else:
            print(f"  validation, standard scoring [Measured], best epoch {r['best_epoch']}:")
            print(f"  mAP@0.5 {r['val_map50']:.2f}% (YOLOv8s {BASELINE_VAL['map50']}%)   "
                  f"mAP@0.5:0.95 {r['val_map50_95']:.2f}% (YOLOv8s {BASELINE_VAL['map50_95']}%)")
            print(f"  precision {r['val_precision']:.2f}%   recall {r['val_recall']:.2f}%")
            print("  AP@0.5 per class: " + ", ".join(f"{k} {v:.2f}" for k, v in r["val_ap50_per_class"].items()))
    if MODE == "trial" and len(done) == len(MODELS):
        total = sum(r["full_run_hours"] for r in done)
        print(f"\nBOTH FULL RUNS: about {total:.1f} GPU hours. "
              + ("Under the limit." if total <= GPU_HOUR_LIMIT else f"OVER {GPU_HOUR_LIMIT} HOURS: decide before starting."))
    print("\nPROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print(f"Files saved in {out}")
    print("RESULT:", f"{MODE} finished" if not problems else "look at the PROBLEM lines")


if __name__ == "__main__":
    main()

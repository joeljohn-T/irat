# ---------------------------------------------------------------------------
# IRAT major project | Phase 2 (Detector) | Tier 1
#
# WHAT IT DOES
#   Compares YOLOv8s, YOLO11s and RT-DETR-l in one session on one GPU.
#     1. Validation images: checks that each model gives its recorded score, and
#        chooses the confidence thresholds. It STOPS here if a score is wrong, so
#        the test images are not used on a broken set-up.
#     2. Test images: each model once, standard scoring (confidence 0.001).
#     3. Size and speed of each model.
#   No training. Nothing is chosen on the test images.
#
#   RT-DETR SCORING BUG: ultralytics 8.4.26 sorts the RT-DETR boxes by confidence
#   but filters them with the unsorted scores, so it can drop good boxes. Script 04
#   was scored that way. It only matters when some boxes score below 0.001, so the
#   effect may be zero. Here RT-DETR is scored both ways on validation, to measure
#   it, and only the corrected way on test. If the bug moved validation mAP@0.5 by
#   more than RTDETR_GAP_LIMIT points, the script STOPS before the test images,
#   because RT-DETR may need retraining first. To go on anyway, set the limit to 100.
#
# HOW TO RUN (Kaggle, accelerator "GPU T4 x2", Internet on; only one GPU is used)
#   Inputs: intelligent-road-quality-assessment-dataset, trained-models, and
#           Add Input > Notebook Output Files > irat-04-train-yolo11s
#                                           and irat-04-train-rtdetr
#   Paste into one cell, then Save Version > Save & Run All. Run it once.
#   Probably 10 to 20 minutes (a guess, not measured).
#
# EXPECTED
#   Every check says OK and the split ID starts with ce7bd7818deff77b.
#   YOLOv8s on test gives mAP@0.5 = 45.57% and mAP@0.5:0.95 = 18.77%.
#   The number to look for: RT-DETR-l mAP@0.5 on test beside 45.57%.
#
# PASTE BACK
#   Everything from "SUMMARY" to the end, and any PROBLEM line or error.
# ---------------------------------------------------------------------------
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

# ---------------- settings (environment variables are only for testing) ----
INPUT = Path(os.environ.get("IRAT_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("IRAT_WORK", "/kaggle/working"))
TMP = Path(os.environ.get("IRAT_TMP", "/tmp/irat"))  # fast disk, not kept as output
NEED_GPU = True

ULTRALYTICS = "8.4.26"                      # same version as scripts 03 and 04
SEED, TRAIN_RATIO, VAL_RATIO = 42, 0.80, 0.10
CLASS_MAP = {"D00": 0, "D10": 0, "D20": 1, "D40": 2}
NAMES = ["linear_crack", "alligator_crack", "pothole"]
SPLIT_ID = "ce7bd7818deff77b"
EXPECTED_IMAGES = {"train": 6164, "val": 770, "test": 772}
EXPECTED_BOXES = {"val": 725, "test": 708}
IMG_SIZE, BATCH = 640, 16
SCORE_CONF = 0.001                          # standard scoring
REPORT_CONF = 0.30                          # irat/config.py YOLO_CONF
SWEEP = np.arange(5, 96) / 100              # thresholds tried on validation: 0.05 to 0.95
SPEED_WARMUP, SPEED_IMAGES, SPEED_ROUNDS = 10, 100, 3

MODELS = ["yolov8s", "yolo11s", "rtdetr-l"]
YOLOV8S_SHA256 = "8031a5df3448aaddb11f45a3a2aafe05ecc93f5c28576854edee5699aed93d2f"
YOLOV8S = {"val": (46.81, 20.09), "test": (45.57, 18.77)}   # script 03, mAP@0.5 and mAP@0.5:0.95 [Measured]
RTDETR_GAP_LIMIT = 1.0                      # percentage points (a judgement, not a standard)
TOLERANCE = 0.30                            # percentage points, for GPU differences (same as script 03)
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def make_split(stems_sorted_by_file_name):
    """The March split: shuffle with seed 42, then 80/10/10. Same as scripts 03 and 04."""
    stems = list(stems_sorted_by_file_name)
    random.seed(SEED)
    random.shuffle(stems)
    a, b = int(len(stems) * TRAIN_RATIO), int(len(stems) * VAL_RATIO)
    return {"train": stems[:a], "val": stems[a:a + b], "test": stems[a + b:]}


def split_hash(split):
    """Same fingerprint as scripts 03 and 04."""
    return hashlib.sha256("\n".join(f"{s},{part}" for part in split for s in split[part]).encode()).hexdigest()


def to_yolo(xml_text, name="label"):
    """Same conversion as scripts 03 and 04: boxes as class, centre, size (0 to 1)."""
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


def f1(p, r):
    """Harmonic mean of precision and recall, 0 when both are 0."""
    p, r = np.asarray(p, float), np.asarray(r, float)
    total = p + r
    return np.divide(2 * p * r, total, out=np.zeros_like(total), where=total > 0)


def best_threshold(thresholds, scores):
    """Threshold with the highest score. A tie goes to the lower threshold (finds more damage)."""
    return float(thresholds[int(np.argmax(scores))])


def curves_at(box, thresholds):
    """Precision and recall per class, read off the standard-scoring curves at each threshold."""
    if [int(c) for c in box.ap_class_index] != list(range(len(NAMES))):
        raise ValueError(f"expected all classes {NAMES}, found class numbers {list(box.ap_class_index)}")
    p = np.array([np.interp(thresholds, box.px, c) for c in box.p_curve])
    r = np.array([np.interp(thresholds, box.px, c) for c in box.r_curve])
    return p, r                             # each: classes x thresholds


def keep_above(sorted_output, conf):
    """Filter each image's boxes with their OWN confidence (the step ultralytics 8.4.26 gets wrong)."""
    return [{k: v[o["conf"] > conf] for k, v in o.items()} for o in sorted_output]


def bug_effect(with_bug, corrected):
    """What the RT-DETR scoring bug did to validation mAP@0.5 (%), and whether to stop before the test images."""
    gap = corrected - with_bug
    text = f"RT-DETR BUG EFFECT on validation mAP@0.5: {with_bug:.2f}% with the bug, {corrected:.2f}% corrected ({gap:+.2f}). "
    if abs(gap) > RTDETR_GAP_LIMIT:
        return text + "LARGE: decide about retraining before using the test images.", True
    if abs(gap) >= 0.005:
        return text + "SMALL: use the corrected number everywhere and say so in the paper.", False
    return text + "NONE: the recorded number stands.", False


def corrected_rtdetr_validator():
    from ultralytics.models.rtdetr.val import RTDETRValidator

    class Corrected(RTDETRValidator):
        def postprocess(self, preds):
            conf, self.args.conf = self.args.conf, -1.0     # keep every box, sorted by confidence
            try:
                out = super().postprocess(preds)
            finally:
                self.args.conf = conf
            return keep_above(out, conf)

    return Corrected


def scan_inputs():
    """One walk over the inputs (Kaggle storage is slow): label folder, best.pt files, training summaries."""
    xml_dir, weights, summaries = None, [], {}
    for folder, dirs, files in os.walk(INPUT, followlinks=True):
        here = Path(folder)
        if here.as_posix().endswith("India/train/annotations/xmls"):
            xml_dir = xml_dir or here
        dirs[:] = sorted(d for d in dirs if d != "images")
        weights += [here / f for f in files if f == "best.pt"]
        for name in MODELS[1:]:
            if f"summary_full_{name}.json" in files:
                summaries[name] = json.loads((here / f"summary_full_{name}.json").read_text())
    missing = [f"summary_full_{n}.json (output of the notebook that trained {n})" for n in MODELS[1:] if n not in summaries]
    if xml_dir is None:
        missing.append("the RDD2022 India labels (intelligent-road-quality-assessment-dataset)")
    if missing:
        sys.exit("Could not find under " + str(INPUT) + ": " + "; ".join(missing) + ". Add the inputs named at the top.")
    return xml_dir, weights, summaries


def match_weights(files, wanted):
    """Pick each model's best.pt by its SHA-256, so a wrong or renamed folder cannot mix the models up."""
    by_hash = {hashlib.sha256(f.read_bytes()).hexdigest(): f for f in files}
    return {name: by_hash.get(sha) for name, sha in wanted.items()}


def prepare_data(xml_dir):
    """Rebuild the split, then copy ONLY the val and test images to the fast disk."""
    images = {p.stem: p for p in (xml_dir.parents[1] / "images").iterdir()
              if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    labelled = {p.stem for p in xml_dir.iterdir() if p.suffix == ".xml"}
    split = make_split(p.stem for p in sorted(images.values(), key=lambda p: p.name) if p.stem in labelled)

    data, boxes = TMP / "yolo_dataset_05", {}
    shutil.rmtree(data, ignore_errors=True)         # no leftovers from an earlier run
    for part in ("val", "test"):
        for kind in ("images", "labels"):
            (data / kind / part).mkdir(parents=True)

        def one(s):
            shutil.copyfile(images[s], data / "images" / part / images[s].name)
            lines = to_yolo((xml_dir / f"{s}.xml").read_bytes(), s)
            (data / "labels" / part / f"{s}.txt").write_text("\n".join(lines))
            return len(lines)

        with ThreadPoolExecutor(32) as pool:
            boxes[part] = sum(pool.map(one, split[part]))

    yaml = data / "dataset.yaml"                    # "train" is a required key; nothing is trained here
    yaml.write_text(f"path: {data}\ntrain: images/val\nval: images/val\ntest: images/test\n"
                    f"nc: {len(NAMES)}\nnames: {NAMES}\n")

    sid = split_hash(split)
    good = [check(not (set(split["train"]) & set(split["val"] + split["test"])) and not set(split["val"]) & set(split["test"]),
                  "no image is in two splits"),
            check(sid.startswith(SPLIT_ID), f"split ID {sid[:16]} (baseline {SPLIT_ID})")]
    good += [check(len(split[k]) == n, f"{k}: {len(split[k])} images (baseline {n})") for k, n in EXPECTED_IMAGES.items()]
    good += [check(boxes[k] == n, f"{k}: {boxes[k]} boxes (baseline {n})") for k, n in EXPECTED_BOXES.items()]
    if not all(good):
        sys.exit("The split is not the baseline split. Stopped before any scoring. Paste the lines above.")
    return yaml, sid, [str(data / "images" / "val" / images[s].name) for s in split["val"]]


def time_models(models, paths, device):
    """Batch 1, reading the file included. Models take turns, so a warm or busy GPU affects all of them."""
    import torch
    sync = torch.cuda.synchronize if device != "cpu" else (lambda: None)
    ms = {name: [] for name in models}
    for p in paths:
        Path(p).read_bytes()                        # every model then reads from memory, not just the later ones
    for _ in range(SPEED_ROUNDS):
        for name, model in models.items():
            for i, p in enumerate(paths[:SPEED_WARMUP + SPEED_IMAGES]):
                sync()
                t = time.perf_counter()
                model.predict(p, imgsz=IMG_SIZE, conf=REPORT_CONF, device=device, verbose=False)
                sync()
                if i >= SPEED_WARMUP:
                    ms[name].append((time.perf_counter() - t) * 1000)
    return {name: dict(images=len(v), mean_ms=float(np.mean(v)), median_ms=float(np.median(v)),
                       p95_ms=float(np.percentile(v, 95)), fps=float(1000 / np.mean(v))) for name, v in ms.items()}


def main():
    os.environ["WANDB_MODE"] = "disabled"
    try:
        import ultralytics
        assert ultralytics.__version__ == ULTRALYTICS
    except (ImportError, AssertionError):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"ultralytics=={ULTRALYTICS}"], check=True)
        for m in [m for m in sys.modules if m.split(".")[0] == "ultralytics"]:
            del sys.modules[m]
        import ultralytics
    import pandas as pd
    import torch
    from ultralytics import RTDETR, YOLO
    from ultralytics.utils.torch_utils import get_flops
    ultralytics.settings.update({"wandb": False})

    if NEED_GPU and not torch.cuda.is_available():
        sys.exit('No GPU found. Set the accelerator to "GPU T4 x2" and run again.')
    device = 0 if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == 0 else "cpu"
    out = WORK / "phase2_comparison"
    out.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    os.chdir(TMP)

    # ---------------- 1. inputs ----------------
    print("\nCHECKS")
    xml_dir, weight_files, summaries = scan_inputs()
    yaml, sid, val_paths = prepare_data(xml_dir)
    wanted, recorded = {"yolov8s": YOLOV8S_SHA256}, {"yolov8s": YOLOV8S["val"]}
    for name, s in summaries.items():
        r = next(x for x in s["results"] if x["model"] == name)
        wanted[name], recorded[name] = r["best_pt_sha256"], (r["val_map50"], r["val_map50_95"])
        check(s["split_sha256"] == sid, f"{name}: trained on this split")
        check(not s["problems"], f"{name}: training finished without problems")
    files = match_weights(weight_files, wanted)
    for name in MODELS:
        check(files[name] is not None, f"{name}: best.pt found, SHA-256 {wanted[name][:8]}")
    if problems:
        sys.exit("Stopped before any scoring. Paste the lines above.")

    models = {}
    for name in MODELS:
        models[name] = (RTDETR if name.startswith("rtdetr") else YOLO)(str(files[name]))
        check(list(models[name].names.values()) == NAMES, f"{name}: classes {list(models[name].names.values())}")

    def score(name, part, corrected=True):
        """One pass over one set of images, standard scoring."""
        fix = corrected and name.startswith("rtdetr")
        return models[name].val(validator=corrected_rtdetr_validator() if fix else None,
                                data=str(yaml), split=part, imgsz=IMG_SIZE, batch=BATCH, conf=SCORE_CONF, device=device,
                                verbose=False, plots=False, save_json=part == "test", project=str(out),
                                name=f"{part}_{name}" + ("_with_bug" if not corrected and name.startswith("rtdetr") else ""),
                                exist_ok=True)

    def row(name, part, m):
        """mAP and AP per class. The precision and recall here sit at the best F1 point of THIS image set."""
        b = m.box
        return dict(model=name, split=part, map50=b.map50 * 100, map50_95=b.map * 100,
                    precision_best_f1=b.mp * 100, recall_best_f1=b.mr * 100,
                    **{f"ap50_{NAMES[int(c)]}": b.ap50[i] * 100 for i, c in enumerate(b.ap_class_index)}, evidence="Measured")

    # ---------------- 2. validation: reproduce, then choose thresholds ----------------
    val_rows, sweep_rows, chosen = [], [], []
    for name in MODELS:
        m = score(name, "val", corrected=False)     # exactly how scripts 03 and 04 scored it
        for k, got, old in zip(("mAP@0.5", "mAP@0.5:0.95"), (m.box.map50 * 100, m.box.map * 100), recorded[name]):
            check(abs(got - old) <= TOLERANCE, f"{name}: validation {k} {got:.2f}% (recorded {old:.2f}%)")
        if name.startswith("rtdetr"):
            val_rows.append(dict(row(name, "val", m), model=f"{name} (as shipped, with the bug)"))
            with_bug = m.box.map50 * 100
            m = score(name, "val")
            effect, too_large = bug_effect(with_bug, m.box.map50 * 100)
        val_rows.append(row(name, "val", m))

        p, r = curves_at(m.box, SWEEP)
        f = f1(p, r)
        overall, pothole = f.mean(axis=0), f[NAMES.index("pothole")]
        p30, r30 = curves_at(m.box, np.array([REPORT_CONF]))
        f30 = f1(p30, r30)[:, 0]
        chosen.append(dict(model=name, best_conf_overall=best_threshold(SWEEP, overall), f1_overall=overall.max() * 100,
                           f1_overall_at_030=f30.mean() * 100, best_conf_pothole=best_threshold(SWEEP, pothole),
                           f1_pothole=pothole.max() * 100, f1_pothole_at_030=f30[NAMES.index("pothole")] * 100,
                           chosen_on="validation", evidence="Measured"))
        for j, t in enumerate(SWEEP):
            sweep_rows.append(dict(model=name, conf=t, f1_overall=overall[j] * 100,
                                   **{f"{k}_{c}": v[i, j] * 100 for i, c in enumerate(NAMES)
                                      for k, v in (("precision", p), ("recall", r), ("f1", f))}))
    val_rows, chosen = pd.DataFrame(val_rows), pd.DataFrame(chosen)
    val_rows.to_csv(out / "validation_results.csv", index=False)
    chosen.to_csv(out / "thresholds_from_validation.csv", index=False)      # saved before the test images are used
    pd.DataFrame(sweep_rows).to_csv(out / "threshold_sweep_validation.csv", index=False)
    if problems:
        sys.exit("A model did not give its recorded validation score. Stopped BEFORE the test images. Paste the lines above.")

    if too_large:
        print("\nVALIDATION, standard scoring [Measured]\n" + val_rows.round(2).to_string(index=False))
        sys.exit(effect + " Stopped BEFORE the test images. Paste everything from VALIDATION to here.")

    # Size after the validation pass, when layers are fused: the same way script 04 counted 9.4 and 32.0 million
    size = {name: dict(params_million=sum(p.numel() for p in models[name].model.parameters()) / 1e6,
                       gflops=float(get_flops(models[name].model, IMG_SIZE))) for name in MODELS}

    # ---------------- 3. test: each model once ----------------
    test_rows, at_rows, stage_ms = [], [], {}
    for name in MODELS:
        m = score(name, "test")
        stage_ms[name] = {f"batch{BATCH}_{k}_ms": float(m.speed[k]) for k in ("preprocess", "inference", "postprocess")}
        test_rows.append(dict(row(name, "test", m), **size[name]))
        c = chosen.set_index("model").loc[name]
        for why, t in (("config 0.30", REPORT_CONF), ("best overall on val", c.best_conf_overall),
                       ("best pothole on val", c.best_conf_pothole)):
            p, r = (a[:, 0] for a in curves_at(m.box, np.array([t])))
            f = f1(p, r)
            for i, cls in enumerate(NAMES):
                at_rows.append(dict(model=name, threshold=why, conf=t, name=cls, precision=p[i] * 100, recall=r[i] * 100, f1=f[i] * 100))
            at_rows.append(dict(model=name, threshold=why, conf=t, name="mean of classes",
                                precision=p.mean() * 100, recall=r.mean() * 100, f1=f.mean() * 100))
    test_rows, at_rows = pd.DataFrame(test_rows), pd.DataFrame(at_rows).assign(evidence="Measured")
    test_rows.to_csv(out / "test_results.csv", index=False)
    at_rows.to_csv(out / "test_at_thresholds.csv", index=False)
    base = test_rows.set_index("model").loc["yolov8s"]
    for k, got, old in zip(("mAP@0.5", "mAP@0.5:0.95"), (base.map50, base.map50_95), YOLOV8S["test"]):
        check(abs(got - old) <= TOLERANCE, f"yolov8s: test {k} {got:.2f}% (script 03 {old:.2f}%)")

    # ---------------- 4. speed, on validation images ----------------
    speed = time_models(models, val_paths[:SPEED_WARMUP + SPEED_IMAGES], device)
    speed = pd.DataFrame([dict(model=n, gpu=gpu, **speed[n], **stage_ms[n], evidence="Measured") for n in MODELS])
    speed.to_csv(out / "speed.csv", index=False)

    (out / "comparison_info.json").write_text(json.dumps(dict(
        ultralytics=ultralytics.__version__, torch=torch.__version__, gpu=gpu, split_sha256=sid, weights_sha256=wanted,
        rtdetr_bug_effect=effect,
        rtdetr_scoring="corrected: boxes filtered with their own confidence", problems=problems), indent=2))

    # ---------------- 5. report ----------------
    def show(title, table):
        print(f"\n{title}")
        print(table.drop(columns=["evidence", "split", "chosen_on", "gpu"], errors="ignore").round(2).to_string(index=False))

    pd.set_option("display.width", 250, "display.max_columns", 50)
    print("\n\nSUMMARY")
    print(f"SPLIT ID {sid[:16]}   ultralytics {ultralytics.__version__}   torch {torch.__version__}   {gpu}")
    print("All numbers below are [Measured]. Accuracy in %.")
    show("1. VALIDATION (770 images), standard scoring", val_rows)
    print("   " + effect)
    show("2. THRESHOLDS CHOSEN ON VALIDATION (highest F1). 0.30 in config.py is NOT changed by this script", chosen)
    show("3. TEST (772 images, each model once), standard scoring", test_rows)
    print("   precision_best_f1 and recall_best_f1 sit at the best point of the test curve itself. Use table 4 for the paper's P and R.")
    show("4. TEST PRECISION AND RECALL at thresholds fixed before the test", at_rows)
    show("5. SPEED, one image at a time, reading the file included (batch columns: the test pass)", speed)
    print("   Files are read from fast disk here. Script 03 (20.5 ms) read from Kaggle storage, so compare only within this table.")
    print("\nDIFFERENCE FROM YOLOv8s ON TEST (percentage points)")
    for _, r in test_rows.iloc[1:].iterrows():
        print(f"  {r.model}: mAP@0.5 {r.map50 - base.map50:+.2f}   mAP@0.5:0.95 {r.map50_95 - base.map50_95:+.2f}   "
              f"pothole AP@0.5 {r.ap50_pothole - base.ap50_pothole:+.2f}   size x{r.params_million / base.params_million:.1f}")
    print("  RT-DETR-l is not size-matched. YOLO-RD's 55.62% is on Japan images, so it is not like for like.")
    print("\nPROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print(f"Files saved in {out}")
    print("RESULT:", "comparison finished" if not problems else "look at the PROBLEM lines")


if __name__ == "__main__":
    main()

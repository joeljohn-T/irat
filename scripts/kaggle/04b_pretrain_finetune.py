# ---------------------------------------------------------------------------
# IRAT major project | Phase 2 (Detector, option A) | Tier 1 | script 04b
#
# WHAT IT DOES
#   Pretrains YOLO11s on RDD2022 Japan, Czech Republic, Norway, United States
#   and China_MotorBike (labelled train folders only), then fine-tunes it on
#   the same India train split as every other detector (split ID
#   ce7bd7818deff77b). India validation picks nothing new: it only scores.
#   China_Drone is left out (top-down drone view). No India image is used in
#   pretraining. The India test images are never copied or read.
#     MODE = "prepare" : CPU only, Internet on. Downloads the full RDD2022 zip
#                        once from the authors' figshare record 21431547
#                        (13.26 GB, MD5 checked; the old per-country S3 zips
#                        return HTTP 403). Reads ONLY the train folders of the
#                        five countries straight from that zip (India,
#                        China_Drone and every test folder are never read),
#                        shrinks every image to 640 px on its long side
#                        (training is at 640 anyway), converts the labels,
#                        saves ONE zip as notebook output and deletes the big
#                        zip. No GPU hours used.
#     MODE = "trial"   : GPU. Pretrains 3 epochs on a quarter of the images,
#                        fine-tunes 3 epochs, then estimates the full time.
#     MODE = "full"    : GPU. Pretrains PRETRAIN_EPOCHS, fine-tunes 100 epochs.
#
# DIFFERENCES FROM THE MARCH SETTINGS (state in the paper)
#   Pretraining: 30 epochs on the five countries, no validation during it
#   (val=False). Fine-tuning: exactly the March settings (100 epochs, 640,
#   batch 32, optimizer auto, same augmentation); only the starting weights
#   differ (pretrained here instead of COCO).
#
# HOW TO RUN (Kaggle)
#   1. prepare: figshare's bot check blocks downloads from Kaggle (HTTP 403, 12 Dec 2026),
#      so download the zip in a browser, upload it as a private Kaggle dataset and add
#      it as an input (Kaggle unzips it; the extracted folder is read the same way).
#      New notebook, accelerator NONE, Internet on, MODE = "prepare",
#      Save Version > Save & Run All (about 30 to 60 min, estimate; needs
#      about 20 GB free in /tmp, checked before the download).
#   2. trial  : new notebook, accelerator "GPU T4 x2", Internet on. Inputs:
#      intelligent-road-quality-assessment-dataset AND the prepare notebook's
#      output (Add Input > Notebook Output Files). MODE = "trial". Run the cell.
#   3. full   : same notebook, MODE = "full", Save Version > Save & Run All.
#      Only after the trial's estimate has been checked against the GPU hours left.
#
# EXPECTED
#   prepare: MD5 OK, per-country image and box counts (train images: Japan
#            10506, Norway 8161, United_States 4805, Czech 2829,
#            China_MotorBike 1977; total 28278), ALL CHECKS PASSED.
#   trial  : split ID ce7bd7818deff77b, a time estimate (about 5 GPU hours).
#   full   : India validation mAP@0.5 and pothole AP@0.5 beside YOLO11s
#            (47.53% and 46.32%), standard scoring.
#
# PASTE BACK
#   Everything from "SUMMARY" to the end, and any error.
# ---------------------------------------------------------------------------
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

# ---------------- CHANGE THIS ONLY ----------------
MODE = "prepare"                            # "prepare", "trial" or "full"

# ---------------- settings (environment variables are only for testing) ----
TESTING = os.environ.get("IRAT_TEST") == "1"        # tiny fake dataset on a CPU
MODE = os.environ.get("IRAT_MODE", MODE)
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

# Pretraining countries. China_Drone is left out on purpose (drone view, not a vehicle view).
COUNTRIES = ["Japan", "Czech", "Norway", "United_States", "China_MotorBike"]
LEFT_OUT = ["India", "China_Drone"]
# Source: figshare record 21431547 (RDD2022 authors), one zip with plain country folders inside.
RDD_URL = os.environ.get("IRAT_RDD_URL", "https://ndownloader.figshare.com/files/38030910")
RDD_ZIP = "RDD2022_released_through_CRDDC2022.zip"
RDD_BYTES = 13_264_172_619
RDD_MD5 = "b62bd51d2ffcfaa76c60f234f0cc2bb3"
# Train images per country in the authors' file list (File_List_CRDDC_RDD2022.txt) [Measured].
EXPECTED_TRAIN = {"Japan": 10506, "Czech": 2829, "Norway": 8161, "United_States": 4805, "China_MotorBike": 1977}
NEED_GB = 20                                # 13.3 GB zip + shrunk images + room
PACKED = "rdd2022_pretrain_640.zip"         # what "prepare" saves and the GPU modes look for
LONG_SIDE = 640                             # = training image size

PRETRAIN_EPOCHS, FINETUNE_EPOCHS, TRIAL_EPOCHS = 30, 100, 3
TRIAL_FRACTION = 0.25                       # trial pretrains on a quarter of the images
GPU_HOUR_LIMIT = 6                          # above this, decide before starting
TO_BEAT = {"map50": 47.53, "pothole_ap50": 46.32}    # YOLO11s, India val, standard scoring [Measured]
YOLOV8S_VAL = {"map50": 46.81, "pothole_ap50": 44.01}

# Settings the YOLOv8s baseline used in March 2026 (same as script 04)
COMMON = dict(imgsz=640, seed=0, patience=0, degrees=5, translate=0.1, scale=0.5, fliplr=0.5, mosaic=1.0,
              close_mosaic=10, mixup=0.1, copy_paste=0.1, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
              batch=32, optimizer="auto")
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


# ---------------- same as scripts 03 and 04 (tests/test_pretrain_finetune.py compares them) ----------------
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


def to_yolo(xml_text, name="label", size=None):
    """Same conversion as the baseline. `size` = (width, height) of the real image, used for
    pretraining images because some label files may state a different size."""
    root = ET.fromstring(xml_text)
    w, h = size if size else (int(root.find("size").find(k).text) for k in ("width", "height"))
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


# ---------------- new in 04b (tested) ----------------
def label_size(xml_text):
    root = ET.fromstring(xml_text)
    s = root.find("size")
    return int(float(s.find("width").text)), int(float(s.find("height").text))


def all_codes(xml_text):
    return Counter(o.find("name").text.strip() for o in ET.fromstring(xml_text).findall("object"))


def shrink_size(w, h, long_side=LONG_SIDE):
    """New (w, h) with the long side at most `long_side`; never enlarged; never 0."""
    if w <= 0 or h <= 0:
        raise ValueError(f"image size {w} x {h}")
    f = min(1.0, long_side / max(w, h))
    return max(1, round(w * f)), max(1, round(h * f))


TRAIN_XML = re.compile(r"(?:^|/)train/annotations/xmls/([^/]+)\.xml$", re.I)
TRAIN_IMG = re.compile(r"(?:^|/)train/images/([^/]+)\.(?:jpg|jpeg|png)$", re.I)


def pair_members(names):
    """Zip member names -> {stem: (xml member, image member)} for LABELLED TRAIN images only.
    Anything under a test folder is never returned."""
    xmls, imgs = {}, {}
    for n in names:
        if re.search(r"(?:^|/)test/", n, re.I):
            continue
        m = TRAIN_XML.search(n)
        if m:
            xmls[m.group(1)] = n
        m = TRAIN_IMG.search(n)
        if m:
            imgs[m.group(1)] = n
    return {s: (xmls[s], imgs[s]) for s in sorted(xmls) if s in imgs}


def country_members(names, country):
    """Member names of the full RDD2022 zip -> only those under <country>/train/ (with or without a
    leading folder such as RDD2022/). The country must be a whole folder name, so "China_MotorBike"
    never matches "China_Drone" and nothing matches India. Test folders are never returned."""
    if country in LEFT_OUT:
        raise ValueError(f"{country} must not be used for pretraining")
    folder = re.compile(rf"(?:^|/){re.escape(country)}/train/", re.I)
    return [n for n in names if folder.search(n) and not re.search(r"(?:^|/)test/", n, re.I)]


def md5_of(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def out_stem(country, stem):
    """Pretraining file names always start with the country, so they can never clash with India files."""
    return stem if stem.lower().startswith(country.lower()) else f"{country}_{stem}"


def pretrain_hours(trial_sec_per_epoch, fraction=TRIAL_FRACTION, epochs=PRETRAIN_EPOCHS):
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    return trial_sec_per_epoch / fraction * epochs / 3600


# ---------------- prepare: download, shrink, convert, pack ----------------
def download(url, path, size=None, attempts=6):
    """Resumes with a Range request after a broken connection (figshare re-signs its link each time).
    Stops at once on HTTP 401/403/404: retrying cannot fix those."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, attempts + 1):
        have = path.stat().st_size if path.exists() else 0
        if size and have == size:
            return have
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            if have:
                req.add_header("Range", f"bytes={have}-")
            with urllib.request.urlopen(req, timeout=120) as r:
                resumed = have and r.status == 206
                print(f"  attempt {attempt}: HTTP {r.status}, " + (f"resuming at {have / 1e9:.2f} GB" if resumed else "from the start"))
                with open(path, "ab" if resumed else "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 22)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise RuntimeError(f"HTTP {e.code} from {url}: the download is refused (figshare's bot check "
                                   "blocks scripts). Download the zip in a browser, add it as a Kaggle dataset "
                                   "input and run again. Paste this line back.")
            print(f"  attempt {attempt}: HTTP {e.code}")
        except Exception as e:
            print(f"  attempt {attempt}: {type(e).__name__}: {str(e)[:200]}")
        got = path.stat().st_size if path.exists() else 0
        if got and (size is None or got == size):
            return got
        if size and got > size:
            path.unlink()                               # corrupt: start again
        time.sleep(10 * attempt)
    raise RuntimeError(f"could not download {url} after {attempts} attempts")


def input_glob(pattern):
    """Paths under INPUT that end with the part after "**/" (for example "**/India/train/annotations/xmls").
    Walks with os.walk and follows links: Kaggle mounts inputs under /kaggle/input/datasets/<user>/<name>
    on a file system where Path.glob("**/...") found nothing (12 Dec 2026)."""
    if not pattern.startswith("**/"):
        raise ValueError("pattern must start with **/")
    tail = pattern[3:].strip("/")
    hits = []
    for dirpath, dirnames, filenames in os.walk(INPUT, followlinks=True):
        rel = Path(dirpath).relative_to(INPUT).as_posix()
        for name in dirnames + filenames:
            r = f"{rel}/{name}" if rel != "." else name
            if r == tail or r.endswith("/" + tail):
                hits.append(Path(dirpath) / name)
    return sorted(hits)


def show_input(depth=8, limit=80):
    """Print the folders under INPUT (to `depth` levels), so a failed search can be diagnosed from the log.
    Counts are taken before the depth cut, so a folder at the last level shows its real contents."""
    print(f"folders under {INPUT} (up to {depth} levels):")
    shown = 0
    for dirpath, dirnames, filenames in os.walk(INPUT, followlinks=True):
        rel = Path(dirpath).relative_to(INPUT)
        n_dirs = len(dirnames)
        cut = len(rel.parts) >= depth and n_dirs > 0
        if len(rel.parts) >= depth:
            dirnames[:] = []
        if shown < limit:
            link = " (link)" if Path(dirpath).is_symlink() else ""
            more = " (not listed deeper)" if cut else ""
            print(f"  {rel.as_posix()}/{link}  [{n_dirs} folders, {len(filenames)} files]{more}")
            shown += 1


def country_train(root, country):
    """The <country>/train folder under root, or None. Accepts root/<country>/train and the doubled
    root/<country>/<country>/train that the figshare zip has once Kaggle unpacks it (12 Dec 2026:
    RDD2022/Japan/Japan/train/...)."""
    for folder in (Path(root) / country / "train", Path(root) / country / country / "train"):
        if (folder / "annotations" / "xmls").is_dir():
            return folder
    return None


def rdd_folder():
    """An extracted RDD2022 copy under INPUT: the nearest folder that holds all five pretraining
    countries, each with train/annotations/xmls (directly or one country folder deeper).
    None if there is no such folder."""
    for xmls in input_glob("**/Japan/train/annotations/xmls"):
        for root in xmls.parents[3:]:               # parents[3] = folder above <Japan>/; then its parents
            if root == INPUT.parent:
                break
            if all(country_train(root, c) is not None for c in COUNTRIES):
                return root
    return None


def list_files(root):
    """Every file under root as a relative path with "/" (the same form as zip member names).
    os.walk with links followed: Path.rglob does not enter Kaggle's linked input folders."""
    root = Path(root)
    out = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        rel = Path(dirpath).relative_to(root)
        out += [(rel / f).as_posix() for f in filenames]
    return sorted(out)


def rdd_zip():
    """The full RDD2022 zip. A copy under INPUT (for example a Kaggle dataset) is used if present;
    otherwise it is downloaded from figshare. Returns (path, downloaded)."""
    local = input_glob(f"**/{RDD_ZIP}")
    if local:
        print(f"using {local[0]}")
        return local[0], False
    print(f"no RDD2022 zip or extracted folder found under {INPUT}")
    show_input()
    path = TMP / "zips" / RDD_ZIP
    path.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path.parent).free / 1e9
    print(f"\ndownloading {RDD_ZIP} from {RDD_URL} (free disk {free:.0f} GB) ...")
    if not TESTING and free < NEED_GB:
        sys.exit(f"Only {free:.0f} GB free in {path.parent}; need about {NEED_GB} GB. Paste this line back.")
    t = time.time()
    n = download(RDD_URL, path, None if TESTING else RDD_BYTES)
    print(f"  {n / 1e9:.2f} GB in {(time.time() - t) / 60:.1f} min")
    return path, True


def prepare():
    import cv2
    import numpy as np
    pack = TMP / "pretrain"
    shutil.rmtree(pack, ignore_errors=True)
    for kind in ("images", "labels"):
        (pack / kind / "train").mkdir(parents=True)
    check(not set(COUNTRIES) & set(LEFT_OUT), f"countries {COUNTRIES}; left out {LEFT_OUT}")

    manifest = dict(countries={}, image_sha256=[], long_side=LONG_SIDE,
                    source=f"figshare 21431547 ({RDD_URL}), {RDD_ZIP}, MD5 {RDD_MD5}",
                    licence="CC BY-SA 4.0 (RDD2022 GitHub page; the figshare record states none)")
    folder = None if input_glob(f"**/{RDD_ZIP}") else rdd_folder()
    if folder is not None:
        # Kaggle unzips an uploaded zip, so the dataset copy arrives as folders. The MD5 can only be
        # checked on the zip itself (before upload); here the per-country counts are the check.
        print(f"using the extracted RDD2022 folder {folder} (Kaggle dataset copy of the figshare zip)")
        path, downloaded = None, False
        all_names = list_files(folder)
        manifest["source"] += f"; read from the extracted copy {folder}"
    else:
        path, downloaded = rdd_zip()
        if not TESTING:
            size = path.stat().st_size
            check(size == RDD_BYTES, f"zip size {size} bytes (figshare {RDD_BYTES})")
            t = time.time()
            md5 = md5_of(path)
            if not check(md5 == RDD_MD5, f"zip MD5 {md5} (figshare {RDD_MD5}), {time.time() - t:.0f} s"):
                sys.exit("The zip is damaged or not the figshare file. Stopped. Paste the lines above.")
        with zipfile.ZipFile(path) as z:
            all_names = z.namelist()
    print(f"{len(all_names)} files in the source")

    for country in COUNTRIES:
        t0 = time.time()
        names = country_members(all_names, country)
        pairs = pair_members(names)
        n_test = sum(1 for n in all_names
                     if re.search(rf"(?:^|/){re.escape(country)}/test/", n, re.I) and not n.endswith("/"))
        if not TESTING:
            check(len(pairs) == EXPECTED_TRAIN[country],
                  f"{country}: {len(pairs)} labelled train images (authors' file list {EXPECTED_TRAIN[country]})")
        local = threading.local()

        def one(stem):
            xml_name, img_name = pairs[stem]
            if folder is not None:
                xml, raw = (folder / xml_name).read_bytes(), (folder / img_name).read_bytes()
            else:
                if not hasattr(local, "z"):
                    local.z = zipfile.ZipFile(path)
                xml, raw = local.z.read(xml_name), local.z.read(img_name)
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return dict(skipped=stem)
            h, w = img.shape[:2]
            lines = to_yolo(xml, stem, size=(w, h))
            nw, nh = shrink_size(w, h)
            if (nw, nh) != (w, h):
                img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            name = out_stem(country, stem)
            cv2.imwrite(str(pack / "images" / "train" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (pack / "labels" / "train" / f"{name}.txt").write_text("\n".join(lines))
            try:
                mismatch = label_size(xml) != (w, h)
            except Exception:
                mismatch = True
            return dict(name=name, sha=hashlib.sha256(raw).hexdigest(), codes=all_codes(xml),
                        classes=Counter(int(l.split()[0]) for l in lines), mismatch=mismatch,
                        shrunk=(nw, nh) != (w, h))

        with ThreadPoolExecutor(8) as pool:
            res = list(pool.map(one, list(pairs)))
        ok = [r for r in res if "name" in r]
        classes, codes = Counter(), Counter()
        for r in ok:
            classes.update(r["classes"])
            codes.update(r["codes"])
        info = dict(images=len(ok), skipped=[r["skipped"] for r in res if "skipped" in r],
                    boxes={NAMES[k]: classes[k] for k in range(len(NAMES))},
                    background_images=sum(1 for r in ok if not r["classes"]),
                    ignored_codes={k: v for k, v in sorted(codes.items()) if k not in CLASS_MAP},
                    label_size_mismatch=sum(r["mismatch"] for r in ok), shrunk=sum(r["shrunk"] for r in ok),
                    test_files_skipped=n_test, seconds=round(time.time() - t0))
        manifest["countries"][country] = info
        manifest["image_sha256"] += [r["sha"] for r in ok]
        print(f"{country}: {info['images']} images, boxes {info['boxes']}, background {info['background_images']}, "
              f"ignored codes {info['ignored_codes']}, label size differs {info['label_size_mismatch']}, "
              f"shrunk {info['shrunk']}, test files left out {n_test}, {info['seconds']} s")
        check(len(ok) > 0, f"{country}: images found")
        check(not info["skipped"], f"{country}: {len(info['skipped'])} images could not be read")

    if downloaded:
        path.unlink()                                   # 13 GB: free the disk before packing
        print(f"deleted {path}")
    names = [p.stem for p in (pack / "images" / "train").iterdir()]
    check(len(names) == len(set(names)), "no two pretraining images share a name")
    check(not any(n.lower().startswith(("india", "china_drone")) for n in names), "no India or China_Drone file name")
    check(len(set(manifest["image_sha256"])) == len(manifest["image_sha256"]),
          f"{len(manifest['image_sha256']) - len(set(manifest['image_sha256']))} identical images across countries")
    (pack / "manifest.json").write_text(json.dumps(manifest))
    out = WORK / PACKED
    print(f"\npacking {len(names)} images into {out} ...")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:     # images are already compressed
        for p in sorted(pack.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(pack).as_posix())
    return manifest, out


# ---------------- GPU modes ----------------
def unpack():
    hits = input_glob(f"**/{PACKED}")
    if not hits:
        sys.exit(f"Could not find {PACKED} under {INPUT}. Run MODE = \"prepare\" first and add its output as an input.")
    pack = TMP / "pretrain"
    shutil.rmtree(pack, ignore_errors=True)
    print(f"unpacking {hits[0]} ...")
    with zipfile.ZipFile(hits[0]) as z:
        z.extractall(pack)
    manifest = json.loads((pack / "manifest.json").read_text())
    n = len(list((pack / "images" / "train").iterdir()))
    check(n == sum(c["images"] for c in manifest["countries"].values()), f"pretraining images {n} match the manifest")
    check(sorted(manifest["countries"]) == sorted(COUNTRIES), f"countries {sorted(manifest['countries'])}")
    return pack, manifest


def prepare_india():
    """Script 04's India preparation, plus a hash of every train/val image (to prove none is in pretraining)."""
    hits = input_glob("**/India/train/annotations/xmls")
    if not hits:
        sys.exit(f"Could not find the RDD2022 India labels under {INPUT}. Add the dataset named at the top as an input.")
    xml_dir = hits[0]
    images = {p.stem: p for p in (xml_dir.parents[1] / "images").iterdir()
              if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    labelled = {p.stem for p in xml_dir.iterdir() if p.suffix == ".xml"}
    split = make_split(p.stem for p in sorted(images.values(), key=lambda p: p.name) if p.stem in labelled)

    data, boxes, hashes = TMP / "yolo_dataset", {}, set()
    shutil.rmtree(data, ignore_errors=True)
    for part in ("train", "val"):                   # the test images stay out on purpose
        for kind in ("images", "labels"):
            (data / kind / part).mkdir(parents=True)

        def one(s):
            raw = images[s].read_bytes()
            (data / "images" / part / images[s].name).write_bytes(raw)
            lines = to_yolo((xml_dir / f"{s}.xml").read_bytes(), s)
            (data / "labels" / part / f"{s}.txt").write_text("\n".join(lines))
            return len(lines), hashlib.sha256(raw).hexdigest()

        with ThreadPoolExecutor(32) as pool:
            res = list(pool.map(one, split[part]))
        boxes[part] = sum(r[0] for r in res)
        hashes |= {r[1] for r in res}

    yaml = data / "dataset.yaml"
    yaml.write_text(f"path: {data}\ntrain: images/train\nval: images/val\nnc: {len(NAMES)}\nnames: {NAMES}\n")
    sid = split_hash(split)
    good = [check(not (set(split["train"]) & set(split["val"] + split["test"])) and not set(split["val"]) & set(split["test"]),
                  "no image is in two splits")]
    if not TESTING:
        good.append(check(sid.startswith(SPLIT_ID), f"split ID {sid[:16]} (baseline {SPLIT_ID})"))
        for part, n in EXPECTED_IMAGES.items():
            good.append(check(len(split[part]) == n, f"{part}: {len(split[part])} images (baseline {n})"))
        for part, n in EXPECTED_BOXES.items():
            good.append(check(boxes[part] == n, f"{part}: {boxes[part]} boxes (baseline {n})"))
    copied = {p.stem for part in ("train", "val") for p in (data / "images" / part).iterdir()}
    good.append(check(not copied & set(split["test"]), "no India test image copied or read"))
    if not all(good):
        sys.exit("The split is not the baseline split. Stopped before training. Paste the lines above.")
    return yaml, sid, hashes, data


def train(model_path, yaml, epochs, device, out, name, **extra):
    import torch
    from ultralytics import YOLO
    settings = {**COMMON, **extra}
    if TESTING:
        settings.update(imgsz=192, batch=4, workers=0)
    shutil.rmtree(out / name, ignore_errors=True)
    print(f"\n{'=' * 20} {name}: {epochs} epochs {'=' * 20}")
    start = time.time()
    YOLO(str(model_path)).train(data=str(yaml), epochs=epochs, device=device, project=str(out), name=name,
                                exist_ok=True, **settings)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log = read_log(out / name / "results.csv")
    check(len(log) == epochs, f"{name}: {len(log)} of {epochs} epochs finished")
    check(all(math.isfinite(v) for r in log for k, v in r.items() if "loss" in k), f"{name}: no loss became NaN")
    return log, (time.time() - start) / 3600, settings


def score(weights, yaml, device, out, name, imgsz):
    from ultralytics import YOLO
    best = YOLO(str(weights))
    check(list(best.names.values()) == NAMES, f"{name}: classes {list(best.names.values())}")
    b = best.val(data=str(yaml), split="val", imgsz=imgsz, batch=16, conf=0.001,
                 device="cpu" if device == "cpu" else 0, verbose=False, plots=False,
                 project=str(out), name=f"{name}_val", exist_ok=True).box
    per = {NAMES[int(c)]: float(b.ap50[i] * 100) for i, c in enumerate(b.ap_class_index)}
    vals = [b.map50, b.map, b.mp, b.mr] + list(per.values())
    check(all(math.isfinite(float(v)) for v in vals), f"{name}: no NaN in the validation scores")
    if not TESTING:
        check(sorted(per) == sorted(NAMES), f"{name}: a validation score for every class ({sorted(per)})")
    return dict(val_map50=float(b.map50 * 100), val_map50_95=float(b.map * 100), val_precision=float(b.mp * 100),
                val_recall=float(b.mr * 100), val_ap50_per_class=per,
                parameters_million=sum(p.numel() for p in best.model.parameters()) / 1e6)


def gpu_modes(gpus):
    device = "cpu" if TESTING else [0, 1]
    out = WORK / f"phase2_04b_{MODE}"
    out.mkdir(parents=True, exist_ok=True)

    pack, manifest = unpack()
    yaml, sid, india_hashes, india = prepare_india()
    check(not india_hashes & set(manifest["image_sha256"]),
          f"no India train/val image (by content) in pretraining ({len(manifest['image_sha256'])} images compared)")
    names = [p.stem for p in (pack / "images" / "train").iterdir()]
    check(not any(n.lower().startswith(("india", "china_drone")) for n in names), "no India or China_Drone file name")
    # Pretraining set: the five countries. Its "val" is India val, scored only once at the end.
    pyaml = pack / "dataset.yaml"
    pyaml.write_text(f"path: {pack}\ntrain: images/train\nval: {india / 'images' / 'val'}\n"
                     f"nc: {len(NAMES)}\nnames: {NAMES}\n")
    if problems:
        sys.exit("A check failed before training. Paste the lines above.")

    trial = MODE == "trial"
    ep_pre = int(os.environ.get("IRAT_EPOCHS", TRIAL_EPOCHS if trial else PRETRAIN_EPOCHS))
    ep_fine = int(os.environ.get("IRAT_EPOCHS", TRIAL_EPOCHS if trial else FINETUNE_EPOCHS))
    fraction = TRIAL_FRACTION if trial else 1.0
    result = dict(mode=MODE, split_sha256=sid, pretrain_countries=manifest["countries"])
    try:
        log_p, h_p, set_p = train(TMP / "yolo11s.pt", pyaml, ep_pre, device, out, "pretrain", val=False, fraction=fraction)
        result["pretrain"] = dict(epochs=ep_pre, hours=h_p, fraction=fraction, settings=set_p,
                                  seconds_per_epoch=seconds_per_epoch([r["time"] for r in log_p]))
        pre_w = out / "pretrain" / "weights" / "last.pt"
        result["after_pretrain_only"] = score(pre_w, yaml, device, out, "pretrain", set_p["imgsz"])

        log_f, h_f, set_f = train(pre_w, yaml, ep_fine, device, out, "finetune")
        best = out / "finetune" / "weights" / "best.pt"
        result["finetune"] = dict(epochs=ep_fine, hours=h_f, settings=set_f,
                                  seconds_per_epoch=seconds_per_epoch([r["time"] for r in log_f]),
                                  best_epoch=int(max(log_f, key=lambda r: r["metrics/mAP50-95(B)"])["epoch"]),
                                  best_pt_sha256=hashlib.sha256(best.read_bytes()).hexdigest(),
                                  **score(best, yaml, device, out, "finetune", set_f["imgsz"]))
    except SystemExit:
        raise
    except Exception as e:
        traceback.print_exc()
        check(False, f"training failed: {type(e).__name__}: {str(e)[:300]}")
    return result, out


def main():
    if MODE not in ("prepare", "trial", "full"):
        sys.exit('MODE must be "prepare", "trial" or "full".')
    os.environ["WANDB_MODE"] = "disabled"
    TMP.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)

    if MODE == "prepare":
        try:
            import torch
            if torch.cuda.device_count() and not TESTING:
                sys.exit('MODE "prepare" needs no GPU. Set the accelerator to None (saves GPU hours) and run again.')
        except ImportError:
            pass
        t = time.time()
        manifest, packed = prepare()
        c = manifest["countries"]
        print("\n\nSUMMARY (prepare)")
        print(f"{'country':16} {'images':>7} {'linear':>7} {'alligator':>9} {'pothole':>8} {'background':>10} {'size differs':>12}")
        for k, v in c.items():
            print(f"{k:16} {v['images']:>7} {v['boxes']['linear_crack']:>7} {v['boxes']['alligator_crack']:>9} "
                  f"{v['boxes']['pothole']:>8} {v['background_images']:>10} {v['label_size_mismatch']:>12}")
        tot = {n: sum(v["boxes"][n] for v in c.values()) for n in NAMES}
        print(f"{'TOTAL':16} {sum(v['images'] for v in c.values()):>7} {tot['linear_crack']:>7} "
              f"{tot['alligator_crack']:>9} {tot['pothole']:>8}")
        print(f"packed: {packed} ({packed.stat().st_size / 1e9:.2f} GB) in {(time.time() - t) / 60:.0f} min")
        print("source: " + manifest["source"])
        print("left out: " + ", ".join(LEFT_OUT) + "; test folders never used")
        print("\nPROBLEMS: " + ("none" if not problems else "; ".join(problems)))
        print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
        return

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
    os.chdir(TMP)                                   # weight downloads land here, not in the saved output

    r, out = gpu_modes(gpus)
    r.update(ultralytics=ultralytics.__version__, torch=torch.__version__,
             gpus=[torch.cuda.get_device_name(i) for i in range(gpus)], problems=problems)
    (out / f"summary_04b_{MODE}.json").write_text(json.dumps(r, indent=2))

    print("\n\nSUMMARY")
    print(f"MODE {MODE}   SPLIT ID {r['split_sha256'][:16]}   ultralytics {ultralytics.__version__}   torch {torch.__version__}")
    print("pretraining images: " + ", ".join(f"{k} {v['images']}" for k, v in r["pretrain_countries"].items())
          + f" (total {sum(v['images'] for v in r['pretrain_countries'].values())})")
    if "pretrain" in r:
        p = r["pretrain"]
        print(f"\npretrain: {p['epochs']} epochs on {p['fraction']:.0%} of the images in {p['hours']:.2f} h, "
              f"{p['seconds_per_epoch']:.0f} s per epoch")
        a = r["after_pretrain_only"]
        print(f"  India val after pretraining only (no India images seen): mAP@0.5 {a['val_map50']:.2f}%, "
              f"pothole AP@0.5 {a['val_ap50_per_class'].get('pothole', float('nan')):.2f}%")
    if "finetune" in r:
        f = r["finetune"]
        print(f"finetune: {f['epochs']} epochs in {f['hours']:.2f} h, {f['seconds_per_epoch']:.0f} s per epoch")
        if MODE == "trial":
            hp = pretrain_hours(r["pretrain"]["seconds_per_epoch"])
            hf = f["seconds_per_epoch"] * FINETUNE_EPOCHS / 3600
            print(f"\nFULL RUN ESTIMATE: pretrain {PRETRAIN_EPOCHS} epochs {hp:.1f} h + finetune "
                  f"{FINETUNE_EPOCHS} epochs {hf:.1f} h + about 0.2 h set-up = {hp + hf + 0.2:.1f} GPU hours. "
                  + ("Under the limit." if hp + hf + 0.2 <= GPU_HOUR_LIMIT else f"OVER {GPU_HOUR_LIMIT} HOURS: decide before starting."))
            print(f"validation mAP@0.5 {f['val_map50']:.2f}% after {f['epochs']} epochs (only shows it is learning)")
        else:
            pot = f["val_ap50_per_class"].get("pothole", float("nan"))
            print(f"\nINDIA VALIDATION, standard scoring [Measured], best epoch {f['best_epoch']}, "
                  f"{f['parameters_million']:.1f} million parameters:")
            print(f"  mAP@0.5 {f['val_map50']:.2f}%   (YOLO11s {TO_BEAT['map50']}%, YOLOv8s {YOLOV8S_VAL['map50']}%)")
            print(f"  pothole AP@0.5 {pot:.2f}%   (YOLO11s {TO_BEAT['pothole_ap50']}%, YOLOv8s {YOLOV8S_VAL['pothole_ap50']}%)")
            print(f"  mAP@0.5:0.95 {f['val_map50_95']:.2f}%   precision {f['val_precision']:.2f}%   recall {f['val_recall']:.2f}%")
            print("  AP@0.5 per class: " + ", ".join(f"{k} {v:.2f}" for k, v in f["val_ap50_per_class"].items()))
            beat = f["val_map50"] > TO_BEAT["map50"] and pot > TO_BEAT["pothole_ap50"]
            print(f"  BEATS YOLO11s ON BOTH: {'YES' if beat else 'NO'}")
            print(f"  best.pt SHA-256 {f['best_pt_sha256'][:16]}")
    print("\nPROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print(f"Files saved in {out}")
    print("RESULT:", f"{MODE} finished" if not problems else "look at the PROBLEM lines")


if __name__ == "__main__":
    main()

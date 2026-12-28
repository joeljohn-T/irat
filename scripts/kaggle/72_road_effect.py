import csv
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
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SEEDS = (0, 1)
REMOVE_FROM = 20
SHARED_FROM = 50
RESAMPLES = 2000
RESAMPLE_SEED = 72
DRAW_SEED = 7200
MAX_HOURS = 11.0
REHEARSAL_IMAGES = 64

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/tmp/irat72")
ULTRALYTICS = "8.4.26"
START_WEIGHTS = "yolo11s.pt"
DEVICE = [0, 1]
EPOCHS = 100
IMG_SIZE = 640
SCORE_BATCH = 16
SCORE_CONF = 0.001
TOLERANCE = 0.30
SETTINGS = dict(imgsz=IMG_SIZE, batch=32, optimizer="auto", patience=0, degrees=5, translate=0.1, scale=0.5, fliplr=0.5, mosaic=1.0,
                close_mosaic=10, mixup=0.1, copy_paste=0.1, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4)
SPLIT_SEED, TRAIN_RATIO, VAL_RATIO = 42, 0.80, 0.10
CLASS_MAP = {"D00": 0, "D10": 0, "D20": 1, "D40": 2}
NAMES = ["linear_crack", "alligator_crack", "pothole"]
SPLIT_ID = "ce7bd7818deff77b"
EXPECTED_IMAGES = {"train": 6164, "val": 770, "test": 772}
EXPECTED_BOXES = {"train": 5398, "val": 725, "test": 708}
EXPECTED_LISTS = {"linked train images": 2642, "test images with a match of 50 or more": 487, "test images with a match of 20 or more": 670}
ORIGINAL_SHA = "1a7dff2e2b086ad0"
ORIGINAL = {"val": (47.53, 19.75), "test": (45.76, 19.74)}
ARMS = ("separated", "random")
problems = []

LINKED_TRAIN = (
    "c47c81180a6440030020420d7602082cb7180820800752514a583202d80c411405c00061602a66a3010081101a024036200010201480031011b4640c0a02c40623"
    "920601800e44671250002182060550189f026088648051314fc910501886600b1010b81084313020202948854c2a0c123009413b30a40040b40b19108004185100"
    "82247e38c0034116600e8004122c01000412464ca462b42481c20850111408009b9404029aa26ca71584200c64003420620000100220092c0da174501010000ac2"
    "620885803022905a223068258542182800f10c0a4a022b6084b0801000a080240802419a00832401000022484003208a31682002182082c0c10019056181029002"
    "274112a681720560070d58090102511600801449402221f898d4009202018008480808040402b3202040106850600c18b0c520808000230850440040a0601002c9"
    "2069488081ac9900850c8400021e021300a0424101c015f21090103832598ea2400081a8140140c080900734147013002010821a3214804d009a0b4a050009c290"
    "448cc80000c06652a8ca0065108801c92ae180a00079d10e2040208c9f3a5506288004560906000940007440880023100800f03800a5229216906b022f30c80154"
    "a081631101003400002991e01442c06300012630801e680286044e0e3607521c0525851141c20084200578664400811460983e0052680aa14920130d0970e02404"
    "1d21008690496706050008010522481010e000c03cd09010a81a9060002c18b8090a1dad46065216903e20008d30025060041402063840a015028f160080904015"
    "000285905f6e501212a4226300a800a07384ca829096162b48c8c42800008329410240b57908002084d710080008140982194204241002426980020040e1220838"
    "30804038854000344100168210410018856d84030c8cda102425713b0470108008b0a0284441e130002c025201800028c404c082028283f895823e03006006ab50"
    "b430460c5451224504038410402225183243000e82a892618180246b804804024095a27052020ca422e38c2c222000010406041526c180110b75020314b0512212"
    "10204a8014a00e4821094e33002800028ba22158a04411024601806c17078d14119810110c58112008103028871c8024219438183d009c009d0840a8404c12c074"
    "315914096010d10c75652041208243012280a0c090b28380804080a42a0943b020045a62f9c080e0800512c030d00b362e1144547d4071440815f0031555002584"
    "0100000900031502d141010285481702045008800882414070046080ca409480142000010000802349809b02080805815142609209d8c21980d1006f03602c8002"
    "004216c0a0c100386342850934b4018451503083110bc18122008120120021a02a840b40901269642703004013400008060e40130020e20800a241102209280e03"
    "20a08452800001002420a43410c004c220280408407200120d0cc4a3216081042050890100ad18822e3d5306008000406e9c88810e150920a0080664490141e020"
    "176502c0a42703401022c00811362c1e29e4a013920072a1280009a04c8e553001649080720048080240c031a41209822a0b9044840400024a2234d183e8502421"
    "0e0756800004b048200a22840140002280c41410302c28099d28a00f440ba0c10f00a00004a0e0003390c0c12081038d100822822a300050010082072469118000"
    "400"
)
TEST_50 = (
    "18000001000002000c2090000000000000100020000008400000400000002000000800080100000000048000040000000080000000010200040000000400100400"
    "0080000000000000800000008000004004086000808200000022002801000000100000802000008020080200000020000000480000000000004400040000000000"
    "0400000000000001000211800008000000000000000000000000000000000080000810000000000000000020001084184020002000002000008000000000010001"
    "0000000000000000040100020008010000000000080000040000008800000010000140000008000010000800800004000000100000800040400000014004000000"
    "0000010108400000000210602000000010008141048000000000004004000000480020000010000000000000000000402000000000008000208000000004010028"
    "0000000000000000000114000000400000004002410000100000080008201001020000400000020480000800000800000000040402100008000002000200001000"
    "0000000000108000400020002001000000000004000004000000000000000010000408000000000000000000024000000800004000000040004000000000000004"
    "0020000000000004004020000000000108c01000020005000412000000000000080080000300001000004000120080000020080040000080000000000000000000"
    "0000001000000602000010000080040000800000200040000000000008000000000020000000000000001000006000008000050000000000000002000000000000"
    "0000040000000000040000408000000000000000000000400060000028000000000000200000010080000100000010008800400000400010000080000040000000"
    "0000000020020000000004000000005000000008000002000000000400001024000080080000000000020000010080000000000000800002000000800190100000"
    "0800000000000004000000000000044080000004000600a00000000000010800000000004000000000000000010000000002000000000002000000080020800000"
    "0000000800000000030100020004000400040004000024000200000800030000200000000000000000204012000040008000100000000080000010002100400000"
    "2020000024000000010000004000088000000010000004428002000000000000000008000000400012020020002004800000000000000020000000008000000004"
    "0042006120080000800002010010001000000100000000200000140000000000014000002811080000000040020000204048420000000000000041000001000252"
    "0000000000000000400004000000000020000000000000000080000080100010000000000080000000000080000018010002240049000000004000080000000000"
    "0000000000000000080000108000800000000020000000020000000028000000a00000000020100000000000250000000001000004812000040000000028010000"
    "0100009000004280400004000000000000200080000000000001000000000030000020401030024210000080000220000000008000160000000000400000009180"
    "00000001200010000008000080000000020000000000282000000001000000c4080000001000000000000000000000000010000900080202000000000800040800"
    "20"
)
TEST_20 = (
    "18020001000002000c2090000000000000100020000008400000400008002000000800098140000000048040040000000080000000010200040000000400100400"
    "0080000000000000820000008000084004086000808200800122002801000000100000c12800018120080200000020400000480000000100004400040000004020"
    "0400000000000001000211800008000000800000000000000000020020000080020810000000000000100020001084984020002000002000008000000001010001"
    "0000000000000000040100822008010000000000080000040000008800008010000160000008000010100800800004000000110000800040420000014004000010"
    "0000011108400000000210602000000010008141048000000000004004000000480222000090000000000000000000402000040008008000208000000004010028"
    "4000000000000401000114200000400200084002410000100400080008201001230200401000020484000808000804000002040402100008000002000200001020"
    "0000000000108044400020002021000800010004004004000004000004000010000c08000000000000000000024000000800004400000040004000000000000014"
    "2020000000000004004060000000000108c01000020005000412000000000000080080000300001000004000320080000020080240001088000000002000009000"
    "0000001000000682080810000080040000800000300040000000000008000002000021000000008000001000006000408000050000008000000002000000000000"
    "00000400000000000400004085000000000000000000004000600000a8000001000000200800010080000100000010008800400000400010000080000044000000"
    "0000000020024000000006000008005000000008002002008000000400221024000080480000000000020000010080000000000000900002004000800192100000"
    "0c00000000000004000000000000044080020004000608a08000000000010800000000084200000000020001012000000002008000002002000000080020800000"
    "0000000800400000030100020004000400040004008024000200000800030000200000000000000050204052000040008010101000000080000010002110400000"
    "2020000024000000010000004000088000000010000004628002000000000020000008000020400052021020402004800000000000000020000000008000010104"
    "0042006120080000800002010010001400002100000000200280140000000100014200002811080040000040020000204048c20000000000000041000001000252"
    "000080000020002040400d000000000020000002000000000080c00080100010000000800080000000020080001018010002240049000000044000080000000080"
    "2050000000000000080000108000800000000020000500060000004028000200a00000000020100000000000250000000001300004812004440000004128010040"
    "01000090000042c0440004000000000400200080000000000041004000000030000022401030024a10000080000220000000408000160200008000400000009180"
    "00000081200010400008000180020000020000000000282000400001000000c4080000001000000000000000000000000010000900080202010000000900040800"
    "20"
)


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text, flush=True)
    if not ok:
        problems.append(text)
    return ok


def names_in(bits):
    value = int(bits, 16)
    return {f"India_{k:06d}" for k in range(value.bit_length()) if value >> k & 1}


def make_split(stems_sorted_by_file_name):
    stems = list(stems_sorted_by_file_name)
    random.seed(SPLIT_SEED)
    random.shuffle(stems)
    a, b = int(len(stems) * TRAIN_RATIO), int(len(stems) * VAL_RATIO)
    return {"train": stems[:a], "val": stems[a:a + b], "test": stems[a + b:]}


def split_hash(split):
    return hashlib.sha256("\n".join(f"{s},{part}" for part in split for s in split[part]).encode()).hexdigest()


def to_yolo(xml_text, name="label"):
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
        sys.exit(f"Could not find the first YOLO11s best.pt ({len(weights)} other best.pt files seen). Add Input > Notebook Output Files > irat-04-train-yolo11s.")
    return sorted(labels)[0], original[0]


def prepare_pool(xml_dir):
    folder = xml_dir.parents[1] / "images"
    images = {Path(n).stem: folder / n for n in os.listdir(folder) if Path(n).suffix.lower() in (".jpg", ".jpeg", ".png")}
    labelled = {Path(n).stem for n in os.listdir(xml_dir) if n.endswith(".xml")}
    split = make_split(p.stem for p in sorted(images.values(), key=lambda p: p.name) if p.stem in labelled)
    sid = split_hash(split)
    good = [check(sid.startswith(SPLIT_ID), f"split ID {sid[:16]} (expected {SPLIT_ID})")]
    good += [check(len(split[k]) == n, f"{k}: {len(split[k])} images (expected {n})") for k, n in EXPECTED_IMAGES.items()]
    good.append(check(len(set().union(*split.values())) == sum(map(len, split.values())), "no image is in two parts"))
    if not all(good):
        sys.exit("The split is not the one used before. Stopped before training. Paste the lines above.")
    pool, classes = TMP / "pool", {}
    shutil.rmtree(pool, ignore_errors=True)
    for part in split:
        for kind in ("images", "labels"):
            (pool / kind / part).mkdir(parents=True)

        def one(s):
            shutil.copyfile(images[s], pool / "images" / part / images[s].name)
            lines = to_yolo((xml_dir / f"{s}.xml").read_bytes(), s)
            (pool / "labels" / part / f"{s}.txt").write_text("\n".join(lines))
            return s, [int(line.split()[0]) for line in lines]

        with ThreadPoolExecutor(32) as workers:
            classes.update(workers.map(one, split[part]))
        boxes = sum(len(classes[s]) for s in split[part])
        good.append(check(boxes == EXPECTED_BOXES[part], f"{part}: {boxes} boxes (expected {EXPECTED_BOXES[part]})"))
    if not all(good):
        sys.exit("The labels are not the ones used before. Stopped before training. Paste the lines above.")
    return pool, {s: p.name for s, p in images.items()}, split, classes, sid


def check_lists(split, linked, test50, test20):
    for (text, n), names in zip(EXPECTED_LISTS.items(), (linked, test50, test20)):
        check(len(names) == n, f"{len(names)} {text} (expected {n})")
    check(linked <= set(split["train"]), "every linked train image is in train")
    check(test50 <= test20 <= set(split["test"]), "every listed test image is in test")
    if problems:
        sys.exit("The lists from script 71b do not fit this split. Stopped before training. Paste the lines above.")


def matching_random_set(train, removed, classes, seed):
    rng = random.Random(DRAW_SEED + seed)
    kind = lambda s: tuple(classes[s].count(c) for c in range(len(NAMES)))
    members = defaultdict(list)
    for s in sorted(train):
        members[kind(s)].append(s)
    out = set()
    for k, n in sorted(Counter(kind(s) for s in removed).items()):
        out.update(rng.sample(members[k], n))
    return out


def arm_images(split, linked, classes, seed):
    gone = {"separated": set(linked), "random": matching_random_set(split["train"], linked, classes, seed)}
    return {arm: [s for s in split["train"] if s not in gone[arm]] for arm in ARMS}


def boxes_by_type(stems, classes):
    n = Counter(c for s in stems for c in classes[s])
    return [n[c] for c in range(len(NAMES))]


def check_arms(arms, split, linked, classes, seed):
    outside = set(split["val"]) | set(split["test"])
    boxes = [boxes_by_type(arms[arm], classes) for arm in ARMS]
    good = [check(len(arms["separated"]) == len(arms["random"]) == len(split["train"]) - len(linked), f"seed {seed}: both sets have {len(arms['random'])} train images"),
            check(not set(arms["separated"]) & linked, f"seed {seed}: the separated set has no train image linked to a test image"),
            check(all(not set(a) & outside and len(set(a)) == len(a) for a in arms.values()), f"seed {seed}: no validation or test image in either train set"),
            check(boxes[0] == boxes[1], f"seed {seed}: both sets have the same boxes per damage type {boxes[0]}")]
    if not all(good):
        sys.exit("A train set is wrong. Stopped before training. Paste the lines above.")


def make_dataset(pool, files, stems, name):
    data = TMP / "sets" / name
    shutil.rmtree(data, ignore_errors=True)
    for kind in ("images", "labels"):
        (data / kind / "train").mkdir(parents=True)
    for s in stems:
        for a, b in ((pool / "images" / "train" / files[s], data / "images" / "train" / files[s]), (pool / "labels" / "train" / f"{s}.txt", data / "labels" / "train" / f"{s}.txt")):
            try:
                os.link(a, b)
            except OSError:
                shutil.copyfile(a, b)
    yaml = data / "dataset.yaml"
    yaml.write_text(f"path: {data}\ntrain: images/train\nval: {pool / 'images' / 'val'}\nnc: {len(NAMES)}\nnames: {NAMES}\n")
    return yaml


def check_folder(yaml, stems, forbidden, name):
    found = {Path(n).stem for n in os.listdir(yaml.parent / "images" / "train")}
    if not check(found == set(stems) and not found & forbidden, f"{name}: the training folder holds exactly the planned {len(stems)} images"):
        raise RuntimeError("wrong training folder")


def read_log(path):
    rows = list(csv.reader(open(path)))
    head = [c.strip() for c in rows[0]]
    return [dict(zip(head, map(float, r))) for r in rows[1:]]


def train(yaml, name, seed, out, epochs=None):
    import torch
    from ultralytics import YOLO
    epochs = epochs or EPOCHS
    print(f"\n{'=' * 20} {name}: {epochs} epochs {'=' * 20}", flush=True)
    start = time.time()
    shutil.rmtree(out / name, ignore_errors=True)
    weights = START_WEIGHTS if Path(START_WEIGHTS).is_absolute() else str(TMP / START_WEIGHTS)
    model = YOLO(weights)
    model.train(data=str(yaml), epochs=epochs, device=DEVICE, project=str(out), name=name, exist_ok=True, seed=seed, **SETTINGS)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log = read_log(out / name / "results.csv")
    check(len(log) == epochs, f"{name}: {len(log)} of {epochs} epochs finished")
    check(all(math.isfinite(v) for r in log for k, v in r.items() if "loss" in k), f"{name}: no loss became NaN")
    best = max(log, key=lambda r: r["metrics/mAP50-95(B)"])
    return dict(hours=(time.time() - start) / 3600, best_epoch=int(best["epoch"]), val_map50=best["metrics/mAP50(B)"] * 100)


def score(weights, pool, part, name):
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionValidator
    kept = {}

    class Keep(DetectionValidator):
        def update_metrics(self, preds, batch):
            before = len(self.metrics.stats["conf"])
            super().update_metrics(preds, batch)
            for k in range(len(preds)):
                row = {key: np.asarray(self.metrics.stats[key][before + k]) for key in ("tp", "conf", "pred_cls", "target_cls")}
                kept[Path(batch["im_file"][k]).stem] = dict(hit=row["tp"].reshape(len(row["conf"]), -1)[:, 0].astype(bool) if len(row["conf"]) else np.zeros(0, bool),
                                                            conf=row["conf"].astype(np.float32), cls=row["pred_cls"].astype(np.int8), truth=row["target_cls"].astype(np.int8))

    yaml = pool / "score.yaml"
    yaml.write_text(f"path: {pool}\ntrain: images/val\nval: images/val\ntest: images/test\nnc: {len(NAMES)}\nnames: {NAMES}\n")
    model = YOLO(str(weights))
    check(list(model.names.values()) == NAMES, f"{name}: classes {list(model.names.values())}")
    b = model.val(validator=Keep, data=str(yaml), split=part, imgsz=IMG_SIZE, batch=SCORE_BATCH, conf=SCORE_CONF, device=DEVICE[0] if isinstance(DEVICE, list) else DEVICE,
                  verbose=False, plots=False, project=str(TMP / "val"), name=f"{part}_{name}", exist_ok=True).box
    result = dict(map50=float(b.map50 * 100), map50_95=float(b.map * 100), **{f"ap50_{n}": 0.0 for n in NAMES})
    result.update({f"ap50_{NAMES[int(c)]}": float(b.ap50[k] * 100) for k, c in enumerate(b.ap_class_index)})
    check(len(kept) == EXPECTED_IMAGES[part], f"{name}: {len(kept)} {part} images scored")
    mine = map50(gather(kept, sorted(kept)))
    check(abs(mine - result["map50"]) < 0.05, f"{name}: own mAP@0.5 {mine:.2f}% equals the library's {result['map50']:.2f}%")
    return result, kept


def gather(kept, stems):
    rows = [kept[s] for s in stems]
    conf = np.concatenate([r["conf"] for r in rows]) if rows else np.zeros(0)
    order = np.argsort(-conf, kind="stable")
    image = np.repeat(np.arange(len(rows)), [len(r["conf"]) for r in rows])[order]
    hit = np.concatenate([r["hit"] for r in rows])[order] if rows else np.zeros(0, bool)
    cls = np.concatenate([r["cls"] for r in rows])[order] if rows else np.zeros(0)
    truth = np.array([[np.sum(r["truth"] == c) for c in range(len(NAMES))] for r in rows], dtype=float).reshape(len(rows), len(NAMES))
    return dict(truth=truth, by_class=[(image[cls == c], hit[cls == c]) for c in range(len(NAMES))])


def average_precision(recall, precision):
    r = np.concatenate(([0.0], recall, [1.0]))
    p = np.concatenate(([1.0], precision, [0.0]))
    p = np.maximum.accumulate(p[::-1])[::-1]
    y = np.interp(np.linspace(0, 1, 101), r, p)
    return float((y[1:] + y[:-1]).sum() / 200)


def map50(data, weights=None):
    weights = np.ones(len(data["truth"])) if weights is None else np.asarray(weights, float)
    total, values = weights @ data["truth"], []
    for c, (image, hit) in enumerate(data["by_class"]):
        if total[c] <= 0:
            continue
        w = weights[image]
        use = w > 0
        if not use.any():
            values.append(0.0)
            continue
        hits, seen = np.cumsum(w[use] * hit[use]), np.cumsum(w[use])
        values.append(average_precision(hits / total[c], hits / seen))
    return 100 * float(np.mean(values)) if values else float("nan")


def compare(kept, stems, seeds):
    stems = sorted(stems)
    data = {(arm, s): gather(kept[(arm, s)], stems) for arm in ARMS for s in seeds}
    point = {k: map50(v) for k, v in data.items()}
    gaps = [point[("random", s)] - point[("separated", s)] for s in seeds]
    rng = np.random.default_rng(RESAMPLE_SEED)
    draws = rng.multinomial(len(stems), np.full(len(stems), 1 / len(stems)), size=RESAMPLES)
    spread = np.array([np.mean([map50(data[("random", s)], w) - map50(data[("separated", s)], w) for s in seeds]) for w in draws])
    low, high = np.nanpercentile(spread, [2.5, 97.5])
    return dict(images=len(stems), boxes=int(data[(ARMS[0], seeds[0])]["truth"].sum()), separated=float(np.mean([point[("separated", s)] for s in seeds])),
                random=float(np.mean([point[("random", s)] for s in seeds])), gap=float(np.mean(gaps)), low=float(low), high=float(high), gaps=[float(g) for g in gaps])


def verdict(row):
    if row["low"] > 0 and min(row["gaps"]) > 0:
        return "SEEN ROADS RAISE THE SCORE"
    if row["high"] < 0 and max(row["gaps"]) < 0:
        return "UNEXPECTED: THE SCORE IS HIGHER WITHOUT THE SEEN ROADS"
    return "NO CLEAR EFFECT FOUND"


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save_images(path, kept):
    stems = sorted(kept)
    np.savez_compressed(path, stems=np.array(stems), boxes=np.array([len(kept[s]["conf"]) for s in stems]), truths=np.array([len(kept[s]["truth"]) for s in stems]),
                        **{k: np.concatenate([kept[s][k] for s in stems]) for k in ("hit", "conf", "cls", "truth")})


def pack(out, name):
    target = WORK / name
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file():
                z.write(p, p.name)
    return target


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
    return ultralytics.__version__


def claim_gpus():
    if not isinstance(DEVICE, list):
        return
    import torch
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, DEVICE))
    if torch.cuda.is_available():
        torch.cuda.init()
    if torch.cuda.device_count() != len(DEVICE):
        sys.exit(f'Found {torch.cuda.device_count()} GPU(s). Set the accelerator to "GPU T4 x2" and run again.')


def rehearse(original, pool, files, split):
    print("\nREHEARSAL: the first YOLO11s on the validation images, then two short trainings with scoring in between", flush=True)
    result, kept = score(original, pool, "val", "original")
    for word, got, old in zip(("mAP@0.5", "mAP@0.5:0.95"), (result["map50"], result["map50_95"]), ORIGINAL["val"]):
        check(abs(got - old) <= TOLERANCE, f"original: validation {word} {got:.2f}% (recorded {old:.2f}%)")
    trial = compare({(arm, 0): kept for arm in ARMS}, sorted(kept)[::2], (0,))
    check(trial["gap"] == trial["low"] == trial["high"] == 0, "a model compared with itself has a gap of 0")
    try:
        for name in ("rehearsal_1", "rehearsal_2"):
            stems = split["train"][:REHEARSAL_IMAGES]
            yaml = make_dataset(pool, files, stems, name)
            check_folder(yaml, stems, set(split["val"]) | set(split["test"]), name)
            train(yaml, name, 0, TMP / "rehearsal", epochs=1)
            score(TMP / "rehearsal" / name / "weights" / "best.pt", pool, "val", name)
            shutil.rmtree(yaml.parent, ignore_errors=True)
    except Exception as e:
        traceback.print_exc()
        check(False, f"the rehearsal failed: {type(e).__name__}: {' '.join(str(e).split())[:300]}")
    if problems:
        sys.exit("Stopped after the rehearsal, before the real training. Paste the lines above.")


def main():
    start = time.time()
    problems.clear()
    version = get_library()
    import torch
    claim_gpus()
    out, runs = WORK / "road_effect_72", WORK / "road_effect_72_weights"
    for folder in (out, runs):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
    TMP.mkdir(parents=True, exist_ok=True)
    os.chdir(TMP)
    print("CHECKS")
    xml_dir, original = find_inputs()
    pool, files, split, classes, sid = prepare_pool(xml_dir)
    linked, test50, test20 = names_in(LINKED_TRAIN), names_in(TEST_50), names_in(TEST_20)
    check_lists(split, linked, test50, test20)
    groups = {"all test images": set(split["test"]), f"{SHARED_FROM}+ points (road is in train)": test50,
              f"{REMOVE_FROM} to {SHARED_FROM - 1} points (unsure)": test20 - test50, f"under {REMOVE_FROM} points (no match found)": set(split["test"]) - test20}
    plans, mix = {}, []
    for seed in SEEDS:
        plans[seed] = arm_images(split, linked, classes, seed)
        check_arms(plans[seed], split, linked, classes, seed)
        for arm in ARMS:
            mix.append(dict(seed=seed, train_set=arm, images=len(plans[seed][arm]), linked_images=len(set(plans[seed][arm]) & linked), **dict(zip(NAMES, boxes_by_type(plans[seed][arm], classes)))))
    write_csv(out / "train_sets_72.csv", mix)
    (out / "train_lists_72.json").write_text(json.dumps({f"{arm}_seed{s}": sorted(plans[s][arm]) for s in SEEDS for arm in ARMS}))

    rehearse(original, pool, files, split)
    print(f"\nREHEARSAL PASSED after {(time.time() - start) / 60:.0f} minutes. The real training starts now.", flush=True)

    scores, kept, info, done = [], {}, {}, []
    for seed in SEEDS:
        if done and (time.time() - start) / 3600 + 1.15 * info["hours_per_seed"] > MAX_HOURS:
            check(False, f"seed {seed} was not started: not enough time left")
            break
        t = time.time()
        try:
            for arm in ARMS:
                name = f"{arm}_seed{seed}"
                yaml = make_dataset(pool, files, plans[seed][arm], name)
                check_folder(yaml, plans[seed][arm], (linked if arm == "separated" else set()) | set(split["val"]) | set(split["test"]), name)
                info[name] = train(yaml, name, seed, runs)
                shutil.rmtree(yaml.parent, ignore_errors=True)
                for epoch in ("best", "last"):
                    result, images = score(runs / name / "weights" / f"{epoch}.pt", pool, "test", f"{name}_{epoch}")
                    scores.append(dict(train_set=arm, seed=seed, weights=epoch, **result))
                    if epoch == "best":
                        kept[(arm, seed)] = images
                        save_images(out / f"test_boxes_{name}.npz", images)
                write_csv(out / "scores_72.csv", scores)
                print(f"{name}: test mAP@0.5 {scores[-2]['map50']:.2f}% after {info[name]['hours']:.2f} hours", flush=True)
            done.append(seed)
        except Exception as e:
            traceback.print_exc()
            check(False, f"seed {seed} failed: {type(e).__name__}: {' '.join(str(e).split())[:300]}")
        info["hours_per_seed"] = (time.time() - t) / 3600
        if not done:
            break

    table = []
    try:
        result, images = score(original, pool, "test", "original")
        scores.insert(0, dict(train_set=f"original ({len(split['train'])} images)", seed=0, weights="best", **result))
        save_images(out / "test_boxes_original.npz", images)
        write_csv(out / "scores_72.csv", scores)
        for word, got, old in zip(("mAP@0.5", "mAP@0.5:0.95"), (result["map50"], result["map50_95"]), ORIGINAL["test"]):
            check(abs(got - old) <= TOLERANCE, f"original: test {word} {got:.2f}% (recorded {old:.2f}%)")
        if done:
            print("Comparing the sets on resampled test images, a few minutes", flush=True)
            for text, stems in groups.items():
                table.append(dict(group=text, original=map50(gather(images, sorted(stems))), **compare(kept, stems, done)))
            write_csv(out / "gaps_72.csv", table)
    except Exception as e:
        traceback.print_exc()
        check(False, f"the comparison failed: {type(e).__name__}: {str(e)[:300]}")
    hours = (time.time() - start) / 3600
    (out / "summary_72.json").write_text(json.dumps(dict(script="72", split_sha256=sid, seeds=list(SEEDS), seeds_done=done, remove_from=REMOVE_FROM, train_sets=mix, training=info, scores=scores, gaps=table,
                                                         verdict=verdict(table[0]) if table else None, epochs=EPOCHS, settings=SETTINGS, resamples=RESAMPLES, ultralytics=version, torch=torch.__version__,
                                                         numpy=np.__version__, hours=round(hours, 2), problems=problems, label="Measured, post-hoc"), indent=2))
    target = pack(out, "road_effect_72.zip")
    report(mix, scores, table, done)
    print(f"\nTime {hours:.2f} hours. File to download: {target.name} ({target.stat().st_size / 1e6:.1f} MB)")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


def report(mix, scores, table, done):
    print("\n\nSUMMARY (72)  DOES SEEING THE ROAD IN TRAINING RAISE THE TEST SCORE?  [Measured, post-hoc]")
    print(f"separated = no train image with {REMOVE_FROM} or more matched points to a test image. random = the same number of train images, same mix of damage types, drawn at random.")
    print(f"\n{'train set':<12}{'seed':>5}{'images':>8}{'linked':>8}" + "".join(f"{n:>17}" for n in NAMES))
    for r in mix:
        print(f"{r['train_set']:<12}{r['seed']:>5}{r['images']:>8}{r['linked_images']:>8}" + "".join(f"{r[n]:>17}" for n in NAMES))
    print(f"\nTEST SCORES, all {EXPECTED_IMAGES['test']} test images, %")
    print(f"{'train set':<25}{'seed':>5}{'weights':>9}{'mAP@0.5':>9}{'0.5:0.95':>10}" + "".join(f"{n:>17}" for n in NAMES))
    for r in scores:
        print(f"{r['train_set']:<25}{r['seed']:>5}{r['weights']:>9}{r['map50']:>9.2f}{r['map50_95']:>10.2f}" + "".join(f"{r['ap50_' + n]:>17.2f}" for n in NAMES))
    if not table:
        return
    print(f"\nGAP = random minus separated, mAP@0.5 points, best weights, mean of {len(done)} seed(s), 95% interval from {RESAMPLES} resamples of the test images")
    print(f"{'test images':<38}{'images':>7}{'boxes':>7}{'original':>10}{'random':>8}{'separated':>11}{'gap':>8}{'95% interval':>18}  each seed")
    for r in table:
        print(f"{r['group']:<38}{r['images']:>7}{r['boxes']:>7}{r['original']:>10.2f}{r['random']:>8.2f}{r['separated']:>11.2f}{r['gap']:>+8.2f}{'(' + format(r['low'], '+.2f') + ' to ' + format(r['high'], '+.2f') + ')':>18}  "
              + ", ".join(f"{g:+.2f}" for g in r["gaps"]))
    last = {(r["train_set"], r["seed"]): r["map50"] for r in scores if r["weights"] == "last"}
    print("Same gap with the last epoch instead of the best one: " + ", ".join(f"{last[('random', s)] - last[('separated', s)]:+.2f}" for s in done))
    print("The interval covers the choice of test images, not the luck of training.")
    print(f"\nNUMBER TO LOOK FOR: gap {table[0]['gap']:+.2f} points ({table[0]['low']:+.2f} to {table[0]['high']:+.2f}) on all test images.")
    print("VERDICT: " + verdict(table[0]))


if __name__ == "__main__":
    main()

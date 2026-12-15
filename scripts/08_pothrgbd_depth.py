# ---------------------------------------------------------------------------
# IRAT major project | Tier 1 (Detect) | Phase 3, severity vs depth (RC1)
# 08_pothrgbd_depth.py
#
# What it does: measures pothole depth on PothRGBD (1,000 handheld close-ups,
#   RealSense D415 depth in mm, polygon labels) with THE SAME METHOD that script 07
#   used on CARD, so one depth method covers both datasets.
#
# THE ONE DEPTH METHOD (fixed 15 Dec 2026): the ring plane of script 07.
#   box = bounding box of the label; ring = the box grown by 100% on each side,
#   minus the box and minus the other boxes in the picture; a plane is fitted to
#   the ring points (trimmed least squares, in metres, camera frame); depth = the
#   95th percentile of the distance below that plane over the points in the box.
#   The code is script 07's own (it is loaded from scripts/kaggle/07_card_check.py,
#   not copied), and the script checks every polygon against 07's measure_box.
#   Why this one:
#   (a) script 07's ring plane: runs on both datasets (needs only a box and depth).
#   (b) the CARD paper's wheel-contact plane: needs the car rig and the four wheel
#       paths; PothRGBD is handheld, so it cannot run on both. Not used.
#   (c) arXiv 2611.16061's PothRGBD protocol: the same idea (robust plane on the
#       road around the pothole, tilt corrected, 90th percentile, polygon interior)
#       but ring size and fit are not stated, so it cannot be copied exactly, and
#       CARD has no polygons. Its 90th percentile and polygon interior are
#       recorded here as extra columns, to compare with its median of 23.7 mm.
#   Nothing here is tuned to reach 23.7 mm.
#
# Why the earlier rough fit gave about 37 mm: see the SUMMARY (the gap to 23.7 mm
#   comes from the choice of ring and percentile, which is measured below, and not
#   from a mistake in the plane).
#
# Camera constants [Assumed]: the data has no intrinsics. fx = fy = 462 px is the
#   D415 colour field of view (69.4 degrees across 640 px); centre (319.5, 239.5).
#   The sensitivity table shows what other values do.
#
# No model is trained or tuned here, and no detector test image is read.
#
# How to run (laptop, from D:\irat-major, inside .venv):
#     python scripts/08_pothrgbd_depth.py
#   First run downloads the three zips (about 130 MB) from GitHub, pinned to one
#   commit and checked by SHA-256, into data/processed/pothrgbd/ (not in Git).
#   Or give a folder that already holds the zips or the unpacked folders:
#     python scripts/08_pothrgbd_depth.py --data D:\some\folder
#   Needs numpy, pandas, opencv-python. No GPU. About 8 minutes on a 2-core machine
#   (most of it is the sensitivity table; add --skip-sensitivity for about 1 minute).
#   Limits to remember: depth is missing inside many water-filled holes (the box
#   percentile then uses the points that exist), and a hole that fills the picture
#   leaves a one-sided ring (the grown box is cut by the picture edge).
#
# Expected output in results/phase3_08_pothrgbd/: spots.csv (one row per polygon),
#   summary.json, sensitivity.csv, overlay.jpg (top: picture with polygon red, box
#   and ring yellow; bottom: depth colour map).
#   Expected end of the run: "RESULT: ALL CHECKS PASSED".
# Paste back: the block from SUMMARY to the end.
# Licence: PothRGBD is MIT (github.com/ymyurdakul/PData); cite arXiv 2505.04207.
# ---------------------------------------------------------------------------
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_card():
    """Script 07 as a module (its formulas are the one depth method)."""
    path = ROOT / "scripts" / "kaggle" / "07_card_check.py"
    spec = importlib.util.spec_from_file_location("card_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


card = load_card()

DATA = ROOT / "data" / "processed" / "pothrgbd"
OUT = ROOT / "results" / "phase3_08_pothrgbd"
CARD_DIR = ROOT / "results" / "phase3_07_card_check"

COMMIT = "7596dc1c745e68b90403d7e82f89e7492fa95edc"
GITHUB = f"https://raw.githubusercontent.com/ymyurdakul/PData/{COMMIT}/"
ZIPS = {   # name: (bytes, SHA-256), measured 15 Dec 2026
    "images.zip": (74657506, "9bbc1ea5c76da99182c6faba53beeade0792aede368b1f848be94e7af6f29cc0"),
    "labels.zip": (530504, "84b82be1aacc3292c9596e57ce269330206fcc94b92674fe5620b12907d19085"),
    "-depths.zip": (53237849, "9c0f66496f3ff3032ba4054dfe436f9905018a3fe2bd9c7f5aa1ec931b961a99"),
}

IMAGE_W, IMAGE_H = 640, 480
FX_NOMINAL = 462.0                  # [Assumed] D415 colour: 320 / tan(34.7 degrees)
CX, CY = 319.5, 239.5
PAPER_PCTL = 90                     # arXiv 2611.16061 uses the 90th percentile
PAPER_MEDIAN_MM = 23.7              # arXiv 2611.16061, 910 potholes [Reported]
PAPER_N = 910
GAP_MM = 5                          # ring starts this many pixels from the polygon (band variants)
FX_VARIANTS = (380.0, 600.0, 800.0)
RING_VARIANTS = (0.5, 2.0)
BAND_VARIANTS = (15, 30)            # pixel band round the polygon, with a GAP_MM-pixel gap
MIN_USABLE = 100                    # pass rule, same as script 07
# What the first look found on 15 Dec 2026 (checks only, not results)
EXPECT_EXCLUDED = {"duplicate_timestamp": 4, "other_size": 15, "no_polygon": 4}
# CARD final numbers from script 07 and the kerb review (15 Dec 2026)
CARD_EXPECT = {"spots": 192, "median_depth_mm": 15.4, "median_noise_mm": 6.3, "over_2x_noise": 123}


# --- data -------------------------------------------------------------------
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_by_ext(folder, ext):
    """All files with this extension under folder (os.walk, links followed)."""
    found = []
    for base, _, names in os.walk(folder, followlinks=True):
        found += [os.path.join(base, n) for n in names if n.lower().endswith(ext)]
    return sorted(found)


def ensure_data(folder, allow_download=True):
    """Unpacked folder with images, labels and depths. Zips are read from `folder`
    or downloaded (pinned commit, SHA-256 checked). Returns the folder to search."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if find_by_ext(folder, ".npy") and find_by_ext(folder, ".jpg"):
        return folder
    for name, (size, digest) in ZIPS.items():
        target = folder / name
        if not target.exists():
            if not allow_download:
                raise SystemExit(f"{target} not found and downloading is off")
            print(f"downloading {name} ({size / 1e6:.0f} MB) ...", flush=True)
            urllib.request.urlretrieve(GITHUB + name, str(target) + ".part")
            os.replace(str(target) + ".part", target)
        if target.stat().st_size != size or sha256(target) != digest:
            raise SystemExit(f"{target}: size or SHA-256 differs from the pinned commit {COMMIT[:8]}")
        with zipfile.ZipFile(target) as z:
            z.extractall(folder)
    return folder


def stamp(path):
    """The timestamp at the start of a file name (YYYYMMDD_HHMMSS)."""
    return os.path.basename(path)[:15]


def pair_files(images, depths, labels, size_of):
    """Match picture, depth map and label file. A picture is left out when its
    timestamp is shared (two pictures or two depth maps carry it, so the depth
    map cannot be told), when its size is not 640 x 480 (cropped copy; the
    polygon cannot be mapped to the depth map) or when it has no polygon.
    -> (list of (image, depth, label text), Counter of reasons for leaving out)."""
    img_count = Counter(stamp(p) for p in images)
    depth_by = {}
    for p in depths:
        depth_by.setdefault(stamp(p), []).append(p)
    label_by = {os.path.splitext(os.path.basename(p))[0]: p for p in labels}
    pairs, left = [], Counter()
    for img in images:
        t = stamp(img)
        if img_count[t] != 1 or len(depth_by.get(t, [])) != 1:
            left["duplicate_timestamp" if t in depth_by else "no_depth"] += 1
            continue
        if size_of(img) != (IMAGE_W, IMAGE_H):
            left["other_size"] += 1
            continue
        lp = label_by.get(os.path.splitext(os.path.basename(img))[0])
        text = Path(lp).read_text() if lp else ""
        if not parse_polygons(text):
            left["no_polygon"] += 1
            continue
        pairs.append((img, depth_by[t][0], text))
    return pairs, left


def parse_polygons(text, width=IMAGE_W, height=IMAGE_H):
    """YOLO polygon lines (class x1 y1 x2 y2 ...) -> list of (n, 2) pixel arrays.
    Lines with fewer than 3 points or an odd number of values are skipped."""
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 7 or len(parts) % 2 == 0:
            continue
        out.append(np.array(parts[1:], float).reshape(-1, 2) * [width, height])
    return out


def polygon_box(poly):
    return (float(poly[:, 0].min()), float(poly[:, 1].min()), float(poly[:, 0].max()), float(poly[:, 1].max()))


# --- depth ------------------------------------------------------------------
def backproject(u, v, z_mm, fx, cx=CX, cy=CY):
    """Pixels and depth in mm -> camera-frame points in metres (x right, y down, z ahead)."""
    z = np.asarray(z_mm, float) / 1000.0
    return np.column_stack([(np.asarray(u, float) - cx) * z / fx, (np.asarray(v, float) - cy) * z / fx, z])


def crop_points(depth, window, fx):
    """Valid depth pixels inside a window (x1, y1, x2, y2): u, v, points, (x0, y0)."""
    h, w = depth.shape
    x0, y0 = max(0, int(np.floor(window[0]))), max(0, int(np.floor(window[1])))
    x1, y1 = min(w, int(np.ceil(window[2])) + 1), min(h, int(np.ceil(window[3])) + 1)
    crop = depth[y0:y1, x0:x1]
    vs, us = np.nonzero(crop > 0)
    u, v = us + x0, vs + y0
    return u, v, backproject(u, v, crop[vs, us], fx), (x0, y0, x1, y1)


def polygon_mask(poly, region):
    import cv2
    x0, y0, x1, y1 = region
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round(poly - [x0, y0]).astype(np.int32)], 1)
    return m


def band_mask(mask, band, gap):
    import cv2
    def grow_px(r):
        return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return (grow_px(band) > 0) & ~(grow_px(gap) > 0)


def polygon_depths(depth, polys, k, fx=FX_NOMINAL, ring_frac=card.RING_FRAC, band=None):
    """Depth of polygon k below the plane of the road around it, four ways:
    p95 / p90 over the box and p95 / p90 over the polygon (mm). ring_frac sets the
    ring like script 07 (default: box grown 100%); band (pixels) instead puts the
    ring in a band round the polygon. Also returns what script 07's usable rule needs."""
    box = polygon_box(polys[k])
    others = [polygon_box(p) for j, p in enumerate(polys) if j != k]
    if band is None:
        window = card.grow(box, ring_frac)
    else:
        window = (box[0] - band, box[1] - band, box[2] + band, box[3] + band)
    u, v, pts, region = crop_points(depth, window, fx)
    inside_poly = polygon_mask(polys[k], region)[v - region[1], u - region[0]] > 0
    if band is None:
        in_box = card.inside(u, v, box)
        ring = card.inside(u, v, card.grow(box, ring_frac)) & ~in_box
        for other in others:
            ring &= ~card.inside(u, v, other)
    else:
        m = polygon_mask(polys[k], region)
        ring = band_mask(m, band, GAP_MM)[v - region[1], u - region[0]]
        for other in others:
            ring &= ~card.inside(u, v, other)
        in_box = card.inside(u, v, box)
    row = {"box_pts": int(in_box.sum()), "ring_pts": int(ring.sum()), "poly_pts": int(inside_poly.sum()),
           "range_m": float(np.median(pts[in_box, 2])) if in_box.any() else np.nan,
           "noise_mm": np.nan, "depth_mm": np.nan, "p90_box_mm": np.nan,
           "p95_poly_mm": np.nan, "p90_poly_mm": np.nan, "median_below_mm": np.nan}
    if not in_box.any() or ring.sum() < 3:
        return row
    normal, d, noise = card.fit_road_plane(pts[ring])
    below = card.depth_below(pts[in_box], normal, d) * 1000
    row.update(noise_mm=noise * 1000, depth_mm=float(np.percentile(below, card.DEPTH_PCTL)),
               p90_box_mm=float(np.percentile(below, PAPER_PCTL)), median_below_mm=float(np.median(below)))
    if inside_poly.any():
        below_p = card.depth_below(pts[inside_poly], normal, d) * 1000
        row.update(p95_poly_mm=float(np.percentile(below_p, card.DEPTH_PCTL)),
                   p90_poly_mm=float(np.percentile(below_p, PAPER_PCTL)))
    return row


def is_usable(row):
    """Script 07's rule: within range, enough points in the box and ring, flat road."""
    return bool(row["range_m"] <= card.MAX_RANGE_M and row["box_pts"] >= card.MIN_BOX_PTS
                and row["ring_pts"] >= card.MIN_RING_PTS and row["noise_mm"] <= card.MAX_ROAD_NOISE_MM)


def measure_polygon(depth, polys, k, fx=FX_NOMINAL):
    """The method row: script 07's measure_box on the polygon's box, plus the extra
    columns. `method_gap_mm` is the difference between the two ways of getting the
    same number (must be 0)."""
    box = polygon_box(polys[k])
    others = [polygon_box(p) for j, p in enumerate(polys) if j != k]
    u, v, pts, _ = crop_points(depth, card.grow(box, card.RING_FRAC), fx)
    base = card.measure_box(pts, u, v, box, others)
    extra = polygon_depths(depth, polys, k, fx)
    gap = 0.0 if np.isnan(base["depth_mm"]) and np.isnan(extra["depth_mm"]) else abs(base["depth_mm"] - extra["depth_mm"])
    row = dict(extra)
    row.update(range_m=base["range_m"], noise_mm=base["noise_mm"], depth_mm=base["depth_mm"],
               step_mm=base["step_mm"], usable=base["usable"], method_gap_mm=gap)
    return row


# --- statistics (the same code for both datasets) ---------------------------------
def depth_stats(depth_mm, noise_mm):
    """Counts and medians for a list of spot depths and their road noise (mm)."""
    d, n = np.asarray(depth_mm, float), np.asarray(noise_mm, float)
    if len(d) == 0:
        return {"spots": 0, "median_depth_mm": None, "median_noise_mm": None,
                "over_2x_noise": 0, "over_20_mm": 0, "over_40_mm": 0, "p10_mm": None, "p90_mm": None}
    return {"spots": int(len(d)), "median_depth_mm": round(float(np.median(d)), 1),
            "median_noise_mm": round(float(np.median(n)), 1), "over_2x_noise": int((d > 2 * n).sum()),
            "over_20_mm": int((d > 20).sum()), "over_40_mm": int((d > 40).sum()),
            "p10_mm": round(float(np.percentile(d, 10)), 1), "p90_mm": round(float(np.percentile(d, 90)), 1)}


def card_final(boxes, review):
    """CARD spots after script 07's usable rule, spot merging and the kerb review."""
    spots = card.spot_table(boxes, boxes.usable)
    verdict = review["verdict"].fillna("").astype(str)
    removed = set(review.loc[verdict.str.startswith("remove"), "spot"].astype(int))
    return spots.drop(index=[s for s in removed if s in spots.index]), len(removed)


def ratio_to_paper(median_mm):
    """Median divided by the paper's 23.7 mm (None when there is no median)."""
    return None if median_mm is None or not np.isfinite(median_mm) else round(float(median_mm) / PAPER_MEDIAN_MM, 2)


# --- run --------------------------------------------------------------------
def measure_all(pairs, fx=FX_NOMINAL):
    rows = []
    for img, dep, text in pairs:
        depth = np.load(dep).astype(np.float32)
        polys = parse_polygons(text)
        for k in range(len(polys)):
            row = measure_polygon(depth, polys, k, fx)
            row.update(image=os.path.basename(img), depth_file=os.path.basename(dep), polygon=k,
                       x1=polygon_box(polys[k])[0], y1=polygon_box(polys[k])[1],
                       x2=polygon_box(polys[k])[2], y2=polygon_box(polys[k])[3])
            rows.append(row)
    return pd.DataFrame(rows)


def variant_table(pairs, fx_list, ring_list, band_list):
    """Medians under other camera, ring and band choices (the usable rule is applied each time)."""
    out = []
    def one(label, fx=FX_NOMINAL, ring_frac=card.RING_FRAC, band=None):
        rows = []
        for img, dep, text in pairs:
            depth = np.load(dep).astype(np.float32)
            polys = parse_polygons(text)
            for k in range(len(polys)):
                r = polygon_depths(depth, polys, k, fx, ring_frac, band)
                if is_usable(r):
                    rows.append(r)
        t = pd.DataFrame(rows)
        n = len(t)
        out.append({"variant": label, "usable": n,
                    "median_p95_box_mm": round(float(t.depth_mm.median()), 1) if n else None,
                    "median_p90_box_mm": round(float(t.p90_box_mm.median()), 1) if n else None,
                    "median_p90_polygon_mm": round(float(t.p90_poly_mm.median()), 1) if n else None,
                    "median_noise_mm": round(float(t.noise_mm.median()), 1) if n else None})
    one("method (fx 462, ring 100%)")
    for fx in fx_list:
        one(f"fx {fx:.0f} px", fx=fx)
    for r in ring_list:
        one(f"ring {int(r * 100)}% of the box", ring_frac=r)
    for b in band_list:
        one(f"band {b} px round the polygon", band=b)
    return pd.DataFrame(out)


def overlay(table, out_path, fx=FX_NOMINAL, folder=None):
    """Six picked polygons (spread over the depth range): picture on top, depth map below."""
    import cv2
    usable = table[table.usable].sort_values("depth_mm")
    if len(usable) == 0:
        return
    picks = usable.iloc[np.unique(np.round(np.linspace(0, len(usable) - 1, 12)[1:11:2]).astype(int))]
    tops, bottoms = [], []
    for _, r in picks.iterrows():
        img = cv2.imread(find_path(folder, r.image))
        depth = np.load(find_path(folder, r.depth_file)).astype(np.float32)
        box = (r.x1, r.y1, r.x2, r.y2)
        big = card.grow(box, card.RING_FRAC)
        shade = cv2.applyColorMap(np.clip((depth - 300) / 1200 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        shade[depth == 0] = 0
        for tile, store in ((img, tops), (shade, bottoms)):
            tile = tile.copy()
            cv2.rectangle(tile, tuple(int(x) for x in big[:2]), tuple(int(x) for x in big[2:]), (0, 255, 255), 2)
            cv2.rectangle(tile, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 0, 255), 2)
            cv2.putText(tile, f"{r.depth_mm:.0f} mm (noise {r.noise_mm:.1f})", (8, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            store.append(cv2.resize(tile, (400, 300)))
    cv2.imwrite(str(out_path), np.vstack([np.hstack(tops), np.hstack(bottoms)]))


def find_path(folder, name):
    for base, _, names in os.walk(folder, followlinks=True):
        if name in names:
            return os.path.join(base, name)
    raise FileNotFoundError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA), help="folder with the zips or the unpacked data")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--fx", type=float, default=FX_NOMINAL, help="focal length in pixels [Assumed]")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--skip-sensitivity", action="store_true")
    args = ap.parse_args()
    import cv2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    problems = []

    def check(ok, text):
        print(("ok      " if ok else "PROBLEM ") + text)
        if not ok:
            problems.append(text)

    folder = ensure_data(args.data, allow_download=not args.no_download)
    images, depths, labels = find_by_ext(folder, ".jpg"), find_by_ext(folder, ".npy"), find_by_ext(folder, ".txt")
    print(f"found {len(images)} pictures, {len(depths)} depth maps, {len(labels)} label files")
    check((len(images), len(depths), len(labels)) == (1000, 1000, 1000), "1,000 pictures, depth maps and label files")

    def size_of(path):
        h, w = cv2.imread(path).shape[:2]
        return (w, h)

    pairs, left = pair_files(images, depths, labels, size_of)
    n_poly = sum(len(parse_polygons(t)) for _, _, t in pairs)
    print(f"pictures used {len(pairs)}, polygons {n_poly}, left out {dict(left)}")
    check(dict(left) == EXPECT_EXCLUDED, f"left-out counts equal the first look {EXPECT_EXCLUDED}")

    table = measure_all(pairs, args.fx)
    check(bool((table.method_gap_mm < 1e-6).all()), "depth equals script 07's measure_box on every polygon")
    sample = np.load(depths[0])
    check(sample.dtype == np.uint16 and sample.shape == (IMAGE_H, IMAGE_W), "depth maps are 480 x 640 uint16")
    valid = np.concatenate([np.load(p)[::8, ::8].ravel() for p in depths[::20]])
    valid = valid[valid > 0]
    check(300 < float(np.median(valid)) < 3000, f"median valid depth {np.median(valid):.0f} mm is a believable distance (mm)")
    usable = table[table.usable]
    check(len(usable) >= MIN_USABLE, f"at least {MIN_USABLE} usable polygons ({len(usable)})")
    check(not usable.depth_mm.isna().any(), "no missing depth among usable polygons")

    # CARD reproduction with the same statistics code
    boxes = pd.read_csv(CARD_DIR / "boxes.csv")
    review = pd.read_csv(CARD_DIR / "review.csv")
    spots, n_removed = card_final(boxes, review)
    card_stats = depth_stats(spots.depth_mm, spots.noise_mm)
    print(f"CARD from saved numbers: {card_stats} ({n_removed} spots removed by the kerb review)")
    check(all(abs(card_stats[k] - v) < 0.051 for k, v in CARD_EXPECT.items()),
          f"CARD reproduces {CARD_EXPECT}")

    poth = depth_stats(usable.depth_mm, usable.noise_mm)
    paper = depth_stats(usable.p90_poly_mm.dropna(), usable.noise_mm[usable.p90_poly_mm.notna()])
    table.to_csv(out / "spots.csv", index=False)
    if not args.skip_sensitivity:
        sens = variant_table(pairs, FX_VARIANTS, RING_VARIANTS, BAND_VARIANTS)
        sens.to_csv(out / "sensitivity.csv", index=False)
    else:
        sens = None
    overlay(table, out / "overlay.jpg", args.fx, folder)

    summary = {"label": "Measured (camera focal length Assumed)", "method": "ring plane of script 07, p95 over the box",
               "fx_px": args.fx, "pictures_used": len(pairs), "left_out": dict(left), "polygons": int(n_poly),
               "usable_polygons": int(len(usable)),
               "pothrgbd_method": poth, "pothrgbd_p90_polygon_for_paper_comparison": paper,
               "median_p90_box_mm": round(float(usable.p90_box_mm.median()), 1) if len(usable) else None,
               "paper_median_mm": PAPER_MEDIAN_MM, "paper_polygons": PAPER_N,
               "ratio_method_to_paper": ratio_to_paper(poth["median_depth_mm"]),
               "ratio_p90_polygon_to_paper": ratio_to_paper(paper["median_depth_mm"]),
               "card_final": card_stats, "problems": problems}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\nSUMMARY")
    print(f"method: script 07 ring plane (box grown 100%), depth = p{card.DEPTH_PCTL} below the plane, fx {args.fx:.0f} px [Assumed]")
    print(f"PothRGBD: {poth}")
    print(f"CARD:     {card_stats}")
    print(f"PothRGBD median {poth['median_depth_mm']} mm vs the paper's {PAPER_MEDIAN_MM} mm "
          f"(ratio {summary['ratio_method_to_paper']}); with the paper's p{PAPER_PCTL} over the polygon: "
          f"{paper['median_depth_mm']} mm (ratio {summary['ratio_p90_polygon_to_paper']})")
    if sens is not None:
        print(sens.to_string(index=False))
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("RESULT: " + ("ALL CHECKS PASSED" if not problems else "look at the PROBLEM lines"))


if __name__ == "__main__":
    main()

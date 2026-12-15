# ---------------------------------------------------------------------------
# IRAT major project | Tier 1 (Detect) | Phase 3, severity grades vs depth (RC1)
# 09_severity_grades.py
#
# What it does: grades every CARD spot (192) and PothRGBD polygon (1,027) two ways
#   and checks how far the two agree.
#   1. Depth grade [Measured]: the depth from scripts 07 and 08 with the FHWA
#      cut-offs in irat/config.py (Low <= 25 mm, Medium <= 50 mm, High > 50 mm).
#      Also graded with arXiv 2611.16061's 20/50 mm, for comparison only.
#   2. Size grade (what a picture can show): the real width of the box in mm,
#      graded with the ASTM D6433 diameter bands (<= 200, <= 450, > 450 mm).
#      Width stands in for the ASTM average diameter [Assumed].
#        CARD: box width in pixels -> mm with the camera calibration (distortion
#        removed) and the LiDAR range [Measured].
#        PothRGBD: box width in pixels x range / 462 px [focal length Assumed].
#      A box that touches the picture edge is cut off, so its width is not used.
#   3. The full ASTM grade (depth x width matrix), counted for the record.
#   Agreement: linear weighted Cohen's kappa (depth grade vs size grade) and
#   Spearman's rho (depth vs width), each with a 95% bootstrap interval
#   (1,000 resamples, seed 0). The two datasets are never pooled.
#
# Inputs (all on the laptop):
#   results/phase3_07_card_check/boxes.csv, review.csv, card_cameras.csv (from 09a)
#   results/phase3_08_pothrgbd/spots.csv
# No model is trained and no detector test image is read.
#
# How to run (laptop, from D:\irat-major, inside .venv):
#     python scripts/09_severity_grades.py
#   Needs numpy, pandas, opencv-python. Takes a few seconds.
#
# Expected output in results/phase3_09_severity/: card_grades.csv,
#   pothrgbd_grades.csv, grades_summary.csv, agreement.csv, summary.json.
#   Expected end of the run: "RESULT: ALL CHECKS PASSED".
#   Numbers found on 15 Dec 2026 (checks): FHWA depth grades CARD 133/52/7,
#   PothRGBD 262/469/296.
# Paste back: the block from SUMMARY to the end.
# ---------------------------------------------------------------------------
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config  # noqa: E402

CARD_DIR = ROOT / "results" / "phase3_07_card_check"
POTH_DIR = ROOT / "results" / "phase3_08_pothrgbd"
OUT = ROOT / "results" / "phase3_09_severity"

GRADES = ("Low", "Medium", "High")
POTH_FX = 462.0                    # [Assumed] same as script 08
POTH_W = 640                       # PothRGBD picture width in pixels
EDGE_PX = 1.0                      # a box this close to the picture edge is cut off
N_BOOT = 1000
SEED = 0
# Numbers found on 15 Dec 2026 (checks only, not results)
EXPECT_CARD = {"spots": 192, "median_depth_mm": 15.4}
EXPECT_POTH = {"polygons": 1027, "median_depth_mm": 37.2}
EXPECT_FHWA = {"CARD": (133, 52, 7), "PothRGBD": (262, 469, 296)}


# --- grades -----------------------------------------------------------------
def grade(values, cuts):
    """Low if <= cuts[0], Medium if <= cuts[1], High above; NaN stays NaN."""
    v = np.asarray(values, float)
    out = np.where(v <= cuts[0], "Low", np.where(v <= cuts[1], "Medium", "High")).astype(object)
    out[~np.isfinite(v)] = None
    return out


def astm_grade(depth_mm, width_mm):
    """ASTM D6433 pothole matrix. Rows: depth 13-25, >25-50, >50 mm. Columns: width
    100-200, >200-450, >450-750 mm. Below 13 mm deep or 100 mm wide: None (not graded).
    Wider than 750 mm: Medium if depth <= 25 mm, otherwise High."""
    table = (("Low", "Low", "Medium"), ("Low", "Medium", "High"), ("Medium", "Medium", "High"))
    out = []
    for d, w in zip(np.asarray(depth_mm, float), np.asarray(width_mm, float)):
        if not (np.isfinite(d) and np.isfinite(w)) or d < config.ASTM_MIN_DEPTH_MM or w < config.ASTM_MIN_WIDTH_MM:
            out.append(None)
        elif w > config.ASTM_MAX_WIDTH_MM:
            out.append("Medium" if d <= config.SEVERITY_DEPTH_MM[0] else "High")
        else:
            row = 0 if d <= config.SEVERITY_DEPTH_MM[0] else 1 if d <= config.SEVERITY_DEPTH_MM[1] else 2
            col = 0 if w <= config.SEVERITY_SIZE_MM[0] else 1 if w <= config.SEVERITY_SIZE_MM[1] else 2
            out.append(table[row][col])
    return np.array(out, dtype=object)


def counts(grades):
    g = pd.Series(grades).dropna()
    return tuple(int((g == name).sum()) for name in GRADES)


# --- widths -----------------------------------------------------------------
def touches_edge(x1, x2, width_px, edge=EDGE_PX):
    return (np.asarray(x1, float) <= edge) | (np.asarray(x2, float) >= width_px - edge)


def pinhole_width_mm(x1, x2, range_m, fx):
    """Box width in pixels -> mm at the range (pinhole camera, no distortion)."""
    fx = float(fx)
    if fx <= 0:
        raise ValueError("focal length must be positive")
    r = np.asarray(range_m, float)
    w = (np.asarray(x2, float) - np.asarray(x1, float)) * r * 1000.0 / fx
    return np.where(r > 0, w, np.nan)


def card_width_mm(row, cam):
    """CARD box width in mm: the two side mid-points of the box are undistorted with the
    camera calibration, then scaled by the LiDAR range (x = x_norm * z)."""
    import cv2
    if not (row.range_m > 0) or cam.fx <= 0 or cam.fy <= 0:
        return np.nan
    k = np.array([[cam.fx, 0, cam.cx], [0, cam.fy, cam.cy], [0, 0, 1]], float)
    dist = np.array([cam.k1, cam.k2, cam.p1, cam.p2, cam.k3], float)
    yc = (row.y1 + row.y2) / 2
    pts = np.array([[[row.x1, yc]], [[row.x2, yc]]], np.float64)
    norm = cv2.undistortPoints(pts, k, dist).reshape(-1, 2)
    return float(abs(norm[1, 0] - norm[0, 0]) * row.range_m * 1000.0)


# --- tables -----------------------------------------------------------------
def card_table(boxes, review, cameras):
    """One row per CARD spot (usable boxes, kerb-review removals dropped): median depth
    and noise of its boxes (as script 07) and median width of its boxes that do not
    touch the picture edge."""
    cams = cameras.set_index("sequence")
    missing = sorted(set(boxes.sequence) - set(cams.index))
    if missing:
        raise SystemExit(f"card_cameras.csv has no camera for {missing}")
    b = boxes[boxes.usable & (boxes.spot >= 0)].copy()
    widths, edge = [], []
    for row in b.itertuples():
        cam = cams.loc[row.sequence]
        cut = bool(touches_edge(row.x1, row.x2, cam.image_width))
        edge.append(cut)
        widths.append(np.nan if cut else card_width_mm(row, cam))
    b["width_mm"], b["edge"] = widths, edge
    verdict = review["verdict"].fillna("").astype(str)
    removed = set(review.loc[verdict.str.startswith("remove"), "spot"].astype(int))
    b = b[~b.spot.isin(removed)]
    spots = b.groupby("spot").agg(depth_mm=("depth_mm", "median"), noise_mm=("noise_mm", "median"),
                                  width_mm=("width_mm", "median"), boxes=("depth_mm", "size"),
                                  edge_boxes=("edge", "sum"), sequence=("sequence", "first"))
    return spots.reset_index(), len(removed)


def poth_table(spots, fx=POTH_FX):
    t = spots[spots.usable].copy()
    t["edge"] = touches_edge(t.x1, t.x2, POTH_W)
    t["width_mm"] = np.where(t.edge, np.nan, pinhole_width_mm(t.x1, t.x2, t.range_m, fx))
    keep = ["image", "polygon", "depth_mm", "noise_mm", "range_m", "x1", "y1", "x2", "y2", "edge", "width_mm"]
    return t[keep].reset_index(drop=True)


def add_grades(t):
    t["grade_depth_fhwa"] = grade(t.depth_mm, config.SEVERITY_DEPTH_MM)
    t["grade_depth_arxiv"] = grade(t.depth_mm, config.SEVERITY_DEPTH_MM_ARXIV)
    t["grade_size_astm"] = grade(t.width_mm, config.SEVERITY_SIZE_MM)
    t["grade_astm_matrix"] = astm_grade(t.depth_mm, t.width_mm)
    t["below_astm_min_depth"] = t.depth_mm < config.ASTM_MIN_DEPTH_MM
    return t


# --- agreement --------------------------------------------------------------
def weighted_kappa(a, b, k=3):
    """Linear weighted Cohen's kappa for two lists of grade numbers 0..k-1.
    NaN when there is nothing to compare or the expected disagreement is 0."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    if len(a) == 0:
        return np.nan
    obs = np.zeros((k, k))
    np.add.at(obs, (a, b), 1)
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    i, j = np.indices((k, k))
    w = np.abs(i - j) / (k - 1)
    denom = float((w * exp).sum())
    return np.nan if denom == 0 else 1 - float((w * obs).sum()) / denom


def spearman(x, y):
    """Spearman's rho (average ranks for ties); NaN if either side does not vary."""
    rx = pd.Series(x, dtype=float).rank().to_numpy()
    ry = pd.Series(y, dtype=float).rank().to_numpy()
    if len(rx) < 2 or rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def bootstrap_ci(fn, *cols, n=N_BOOT, seed=SEED):
    """95% percentile interval of fn over resamples of the rows."""
    rng = np.random.default_rng(seed)
    m = len(cols[0])
    if m < 2:
        return (np.nan, np.nan)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, m, m)
        v = fn(*[np.asarray(c)[idx] for c in cols])
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return (np.nan, np.nan)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def agreement(t, name):
    ok = t.width_mm.notna() & t.grade_depth_fhwa.notna()
    s = t[ok]
    code = {g: i for i, g in enumerate(GRADES)}
    a = s.grade_depth_fhwa.map(code).to_numpy()
    b = s.grade_size_astm.map(code).to_numpy()
    kappa = weighted_kappa(a, b)
    rho = spearman(s.depth_mm, s.width_mm)
    return {"dataset": name, "n_compared": int(len(s)), "n_no_width": int((~ok).sum()),
            "kappa_linear": round(kappa, 3), "kappa_ci95": [round(x, 3) for x in bootstrap_ci(weighted_kappa, a, b)],
            "spearman_rho": round(rho, 3), "rho_ci95": [round(x, 3) for x in bootstrap_ci(spearman, s.depth_mm, s.width_mm)],
            "exact_agreement": round(float((a == b).mean()), 3) if len(s) else None,
            "median_width_mm": round(float(s.width_mm.median()), 0) if len(s) else None}


def crosstab(t):
    s = t[t.width_mm.notna()]
    return pd.crosstab(pd.Categorical(s.grade_depth_fhwa, GRADES), pd.Categorical(s.grade_size_astm, GRADES),
                       rownames=["depth"], colnames=["size"], dropna=False)


# --- run --------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    problems = []

    def check(ok, text):
        print(("ok      " if ok else "PROBLEM ") + text)
        if not ok:
            problems.append(text)

    cam_file = CARD_DIR / "card_cameras.csv"
    if not cam_file.exists():
        raise SystemExit(f"{cam_file} not found: run scripts/kaggle/09a_card_cameras.py on Kaggle first")
    card, n_removed = card_table(pd.read_csv(CARD_DIR / "boxes.csv"), pd.read_csv(CARD_DIR / "review.csv"),
                                 pd.read_csv(cam_file))
    poth = poth_table(pd.read_csv(POTH_DIR / "spots.csv"))
    card, poth = add_grades(card), add_grades(poth)

    check(len(card) == EXPECT_CARD["spots"] and round(card.depth_mm.median(), 1) == EXPECT_CARD["median_depth_mm"],
          f"CARD reproduces {EXPECT_CARD} ({len(card)} spots, median {card.depth_mm.median():.1f} mm)")
    check(len(poth) == EXPECT_POTH["polygons"] and round(poth.depth_mm.median(), 1) == EXPECT_POTH["median_depth_mm"],
          f"PothRGBD reproduces {EXPECT_POTH} ({len(poth)}, median {poth.depth_mm.median():.1f} mm)")
    for name, t in (("CARD", card), ("PothRGBD", poth)):
        c = counts(t.grade_depth_fhwa)
        check(sum(c) == len(t), f"{name}: every item has a depth grade ({sum(c)} of {len(t)})")
        check(c == EXPECT_FHWA[name], f"{name}: FHWA depth grades {c} equal the 15 Dec count {EXPECT_FHWA[name]}")
        w = t.width_mm.dropna()
        check(len(w) > 0 and bool(w.between(30, 5000).all()),
              f"{name}: widths between 30 and 5000 mm (min {w.min():.0f}, max {w.max():.0f})")
        check(len(w) >= 0.5 * len(t), f"{name}: at least half the items have a width ({len(w)} of {len(t)})")

    rows, agree = [], []
    for name, t in (("CARD", card), ("PothRGBD", poth)):
        for scheme in ("grade_depth_fhwa", "grade_depth_arxiv", "grade_size_astm", "grade_astm_matrix"):
            lo, me, hi = counts(t[scheme])
            rows.append({"dataset": name, "scheme": scheme, "Low": lo, "Medium": me, "High": hi,
                         "not_graded": int(len(t) - lo - me - hi), "n": len(t)})
        agree.append(agreement(t, name))
    summary_table = pd.DataFrame(rows)
    agree_table = pd.DataFrame(agree)
    for a in agree:
        check(np.isnan(a["kappa_linear"]) or -1 <= a["kappa_linear"] <= 1, f"{a['dataset']}: kappa within -1..1")

    card.to_csv(out / "card_grades.csv", index=False)
    poth.to_csv(out / "pothrgbd_grades.csv", index=False)
    summary_table.to_csv(out / "grades_summary.csv", index=False)
    agree_table.to_csv(out / "agreement.csv", index=False)
    summary = {
        "labels": {"depth": "Measured", "card_width": "Measured", "pothrgbd_width": "Measured (focal length 462 px Assumed)",
                   "width_as_diameter": "Assumed"},
        "cutoffs": {"depth_fhwa_mm": config.SEVERITY_DEPTH_MM, "depth_arxiv_mm": config.SEVERITY_DEPTH_MM_ARXIV,
                    "size_astm_mm": config.SEVERITY_SIZE_MM, "astm_min_depth_mm": config.ASTM_MIN_DEPTH_MM},
        "card_spots_removed_by_kerb_review": n_removed,
        "card_spots_below_astm_min_depth": int(card.below_astm_min_depth.sum()),
        "pothrgbd_below_astm_min_depth": int(poth.below_astm_min_depth.sum()),
        "grades": rows, "agreement": agree, "problems": problems}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\nSUMMARY")
    print(summary_table.to_string(index=False))
    print()
    print(agree_table.to_string(index=False))
    for name, t in (("CARD", card), ("PothRGBD", poth)):
        print(f"\n{name}: depth grade (rows) vs size grade (columns), items with a width")
        print(crosstab(t).to_string())
    print(f"\nbelow ASTM's 13 mm: CARD {summary['card_spots_below_astm_min_depth']}, "
          f"PothRGBD {summary['pothrgbd_below_astm_min_depth']}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("RESULT: " + ("ALL CHECKS PASSED" if not problems else "look at the PROBLEM lines"))


if __name__ == "__main__":
    main()

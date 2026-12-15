# ---------------------------------------------------------------------------
# IRAT major project | Tier 1 (Detect) | Phase 3, severity
# 07_card_check.py
#
# What it does: checks whether the CARD German sequences give usable pothole
#   depth (needed to test severity grades against measured depth).
#   1. Lists the left-camera label files and downloads only the non-empty ones
#      that have a depth file (some labelled frames have none).
#   2. Finds which class id is "negative" (potholes and local depressions)
#      from the LiDAR heights of a few boxes of each class.
#   3. For negative boxes (frames at least 0.5 s apart) downloads that frame's
#      aggregated LiDAR depth, fits a road plane to the points around each box
#      and measures the depth below it. It also records step_mm: how far the
#      cell heights around the box disagree (4 x 4 grid, the rim next to the box
#      left out). This is recorded only, not used to reject boxes: as a filter it
#      rejected most deep holes (runs of 15 Dec).
#   4. Merges boxes within 1 m of each other on the ground into one spot and
#      counts the spots with usable depth.
#   The class also holds depressions, so a "spot" is a pothole or depression.
#
# Pass rule (fixed before the run): at least MIN_USABLE_SPOTS usable spots.
# A box is usable if it is within 20 m, has 30 or more LiDAR points, has 100 or
#   more points around it, and the road around it is flat to 15 mm.
# Kerb check by eye: every spot deeper than REVIEW_DEPTH_MM gets a crop in the
#   review sheets, and review.csv lists them with an empty verdict column.
#
# How to run: Kaggle notebook, CPU, Internet on, no inputs. First accept the
#   terms of CARD-Germany-Batch1, 2 and 3 on huggingface.co/CARD-Data, make a
#   read token and add it as the Kaggle secret HF_TOKEN.
#
# Expected output in /kaggle/working/card_check: boxes.csv, summary.json,
#   overlay.jpg (boxes and depth on a few frames, to check they line up),
#   review_01.jpg, review_02.jpg, ... (12 crops each: box red, ring yellow) and
#   review.csv. Should match the first run of 15 Dec: 202 usable spots, median
#   depth 16.3 mm, 132 deeper than 2x noise, 87 spots for review.
# Paste back: the block from SUMMARY to the end and the review sheets.
# Licence: CARD Germany is CC BY 4.0.
# ---------------------------------------------------------------------------
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

REPOS = {
    "CARD-Data/CARD-Germany-Batch1": "germany_2days",
    "CARD-Data/CARD-Germany-Batch2": "germany_batch2",
    "CARD-Data/CARD-Germany-Batch3": "germany_batch3",
}
OUT = "/kaggle/working/card_check"
TMP = "/kaggle/temp/card"

FRAME_SPACING_S = 0.5      # labelled frames used are at least this far apart
MAX_RANGE_M = 20.0         # box must be this close to the camera
MIN_BOX_PTS = 30           # LiDAR points inside the box
MIN_RING_PTS = 100         # LiDAR points around the box, for the road plane
MAX_ROAD_NOISE_MM = 15.0   # robust spread of the points around the plane
STEP_FLAG_MM = 15.0        # step shown in red on the review crops (not a filter)
STEP_GRID = 4              # cells per side over the box and its ring
MIN_CELL_PTS = 10          # a cell with fewer points is not judged
STEP_MARGIN = 0.25         # ring points this close to the box (share of its size) are not judged
STEP_CHECKS_MM = (10, 15, 20, 30)  # spots that a step limit would keep, for the record only
REVIEW_DEPTH_MM = 20.0     # spots deeper than this are checked for kerbs by eye
REVIEW_PER_SHEET = 12      # crops per review sheet (3 across, 4 down)
RING_FRAC = 1.0            # ring = box grown by this share of its size on each side
DEPTH_PCTL = 95            # box depth = this percentile of depth below the plane
SAME_SPOT_M = 1.0          # boxes closer than this on the ground are one spot
MIN_USABLE_SPOTS = 100     # pass rule
PROBE_BOXES = 15           # boxes per class used to tell the classes apart


# --- formulas ----------------------------------------------------------------
def parse_labels(text, width, height):
    """YOLO lines -> [(class_id, x1, y1, x2, y2)] in pixels."""
    boxes = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"expected class and 4 values, got: {line!r}")
        c, xc, yc, w, h = (float(v) for v in parts)
        boxes.append((int(c), (xc - w / 2) * width, (yc - h / 2) * height,
                      (xc + w / 2) * width, (yc + h / 2) * height))
    return boxes


def project(points, cam):
    """Camera-frame points (N,3) -> raw (distorted) pixel u, v. OpenCV 5-term model.
    Points behind the camera or far outside the view get nan."""
    pts = np.asarray(points, float)
    u = np.full(len(pts), np.nan)
    v = np.full(len(pts), np.nan)
    front = pts[:, 2] > 0.1
    x = pts[front, 0] / pts[front, 2]
    y = pts[front, 1] / pts[front, 2]
    k1, k2, p1, p2, k3 = cam["dist_coeffs"][:5]
    # limit to a little beyond the image, where the distortion model can fold back
    near = (np.abs(x * cam["fx"]) < cam["image_width"]) & (np.abs(y * cam["fy"]) < cam["image_height"])
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    idx = np.where(front)[0][near]
    u[idx] = cam["fx"] * xd[near] + cam["cx"]
    v[idx] = cam["fy"] * yd[near] + cam["cy"]
    return u, v


def inside(u, v, box):
    x1, y1, x2, y2 = box
    return (u >= x1) & (u <= x2) & (v >= y1) & (v <= y2)


def grow(box, frac):
    x1, y1, x2, y2 = box
    dx, dy = frac * (x2 - x1), frac * (y2 - y1)
    return (x1 - dx, y1 - dy, x2 + dx, y2 + dy)


def fit_road_plane(points, rounds=10):
    """Trimmed least squares. Returns (normal, d, noise) with normal.p + d = 0,
    the normal pointing to the camera (origin) and noise = robust spread in m."""
    pts = np.asarray(points, float)
    if len(pts) < 3:
        raise ValueError("need at least 3 points")
    keep = np.ones(len(pts), bool)
    for _ in range(rounds):
        centre = pts[keep].mean(axis=0)
        cov = (pts[keep] - centre).T @ (pts[keep] - centre)
        normal = np.linalg.eigh(cov)[1][:, 0]
        d = -float(normal @ centre)
        if d < 0:
            normal, d = -normal, -d
        res = pts @ normal + d
        noise = 1.4826 * float(np.median(np.abs(res - np.median(res))))
        new = np.abs(res - np.median(res[keep])) <= max(2.5 * noise, 0.01)
        if new.sum() < 3 or np.array_equal(new, keep):
            break
        keep = new
    return normal, d, noise


def depth_below(points, normal, d):
    """Metres below the road plane, positive = hole, negative = raised."""
    return -(np.asarray(points, float) @ normal + d)


def surface_step(u, v, below, box):
    """Metres between the highest and lowest part of the surroundings, measured
    from the fitted plane. The box and its ring are split into a STEP_GRID x
    STEP_GRID grid and each cell's median height is taken (u, v, below: ring
    points only). One flat surface gives nearly the same median everywhere; a
    kerb or a second surface does not, even when the plane tilts to fit both.
    nan if fewer than 2 cells have MIN_CELL_PTS points."""
    x1, y1, x2, y2 = grow(box, RING_FRAC)
    col = np.clip((u - x1) / max(x2 - x1, 1e-9) * STEP_GRID, 0, STEP_GRID - 1).astype(int)
    row = np.clip((v - y1) / max(y2 - y1, 1e-9) * STEP_GRID, 0, STEP_GRID - 1).astype(int)
    heights = [float(np.median(below[cell]))
               for c in range(STEP_GRID) for r in range(STEP_GRID)
               for cell in [(col == c) & (row == r)] if cell.sum() >= MIN_CELL_PTS]
    return max(heights) - min(heights) if len(heights) > 1 else np.nan


def box_masks(u, v, box, other_boxes=()):
    """(points inside the box, points around it that are in no other box)."""
    in_box = inside(u, v, box)
    ring = inside(u, v, grow(box, RING_FRAC)) & ~in_box
    for other in other_boxes:
        ring &= ~inside(u, v, other)
    return in_box, ring


def measure_box(pts, u, v, box, other_boxes=()):
    """One box. Ring points that fall in any other box are left out of the plane."""
    in_box, ring = box_masks(u, v, box, other_boxes)
    row = {"box_pts": int(in_box.sum()), "ring_pts": int(ring.sum()), "range_m": np.nan,
           "noise_mm": np.nan, "depth_mm": np.nan, "median_below_mm": np.nan,
           "step_mm": np.nan, "usable": False}
    if row["box_pts"] == 0:
        return row
    row["range_m"] = float(np.median(pts[in_box, 2]))
    if row["ring_pts"] < 3:
        return row
    normal, d, noise = fit_road_plane(pts[ring])
    below = depth_below(pts[in_box], normal, d)
    row["noise_mm"] = noise * 1000
    row["depth_mm"] = float(np.percentile(below, DEPTH_PCTL)) * 1000
    row["median_below_mm"] = float(np.median(below)) * 1000
    ring_u, ring_v, around = u[ring], v[ring], depth_below(pts[ring], normal, d)
    clear = ~inside(ring_u, ring_v, grow(box, STEP_MARGIN))
    row["step_mm"] = surface_step(ring_u[clear], ring_v[clear], around[clear], box) * 1000
    row["usable"] = bool(row["range_m"] <= MAX_RANGE_M and row["box_pts"] >= MIN_BOX_PTS
                         and row["ring_pts"] >= MIN_RING_PTS and row["noise_mm"] <= MAX_ROAD_NOISE_MM)
    return row


def spaced(timestamps_us, spacing_s):
    """Sorted timestamps at least spacing_s apart, keeping the first of each group."""
    out = []
    for t in sorted(timestamps_us):
        if not out or t - out[-1] >= spacing_s * 1e6:
            out.append(t)
    return out


def quat_matrix(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_matrix(pose):
    m = np.eye(4)
    m[:3, :3] = quat_matrix(pose[3:])
    m[:3, 3] = pose[:3]
    return m


def pose_at(times, poses, t):
    """Pose [x,y,z,qw,qx,qy,qz] at time t, linear between the two nearest."""
    i = int(np.searchsorted(times, t))
    if i <= 0:
        return poses[0]
    if i >= len(times):
        return poses[-1]
    a, b = poses[i - 1], poses[i].copy()
    span = times[i] - times[i - 1]
    f = 0.0 if span == 0 else (t - times[i - 1]) / span
    if np.dot(a[3:], b[3:]) < 0:
        b[3:] = -b[3:]
    out = a + f * (b - a)
    out[3:] /= np.linalg.norm(out[3:])
    return out


def assign_spots(xy, radius):
    """Greedy grouping of ground positions; returns a spot number per row."""
    centres, ids = [], []
    for p in np.asarray(xy, float):
        for k, c in enumerate(centres):
            if np.hypot(*(p - c)) <= radius:
                ids.append(k)
                break
        else:
            centres.append(p)
            ids.append(len(centres) - 1)
    return ids


def spot_table(table, mask):
    """One row per spot: median depth and road noise of its boxes picked by mask."""
    picked = table[mask & (table.spot >= 0)]
    return picked.groupby("spot").agg(depth_mm=("depth_mm", "median"), noise_mm=("noise_mm", "median"))


def review_rows(table):
    """One usable box per spot deeper than REVIEW_DEPTH_MM (the box whose depth is
    nearest the spot's median), deepest spot first."""
    picked = table[table.usable & (table.spot >= 0)].copy()
    picked["spot_depth_mm"] = picked.groupby("spot").depth_mm.transform("median")
    picked = picked[picked.spot_depth_mm > REVIEW_DEPTH_MM]
    picked["off"] = (picked.depth_mm - picked.spot_depth_mm).abs()
    picked = picked.sort_values(["spot", "off", "timestamp_us"]).drop_duplicates("spot")
    return picked.sort_values(["spot_depth_mm", "spot"], ascending=[False, True]).drop(columns="off")


def crop_window(box, width, height):
    """3:2 window of whole pixels around the box and its ring, inside the image."""
    x1, y1, x2, y2 = box
    w = max((1 + 2 * RING_FRAC) * (x2 - x1), 1.5 * (1 + 2 * RING_FRAC) * (y2 - y1), 240.0)
    w = min(w, width, 1.5 * height)
    h = w / 1.5
    left = min(max((x1 + x2) / 2 - w / 2, 0.0), width - w)
    top = min(max((y1 + y2) / 2 - h / 2, 0.0), height - h)
    return int(left), int(top), int(left + w), int(top + h)


def probe_heights(rows, cls):
    """Median heights of the usable boxes of one class, used to tell the classes apart."""
    return [r["median_below_mm"] for r in rows if r["cls"] == cls and r["usable"]]


# --- Hugging Face --------------------------------------------------------------
def get_token():
    token = os.environ.get("HF_TOKEN")
    if not token:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
    assert token, "no HF_TOKEN"
    return token


def missing(err):
    """True when Hugging Face says the file or folder is not there."""
    return "EntryNotFound" in type(err).__name__


def fetch(repo, path, token, tries=6):
    from huggingface_hub import hf_hub_download
    for attempt in range(tries):
        try:
            return hf_hub_download(repo, path, repo_type="dataset", token=token,
                                   local_dir=os.path.join(TMP, repo.split("/")[-1]))
        except Exception as err:          # rate limit or dropped connection
            if attempt == tries - 1 or missing(err) or "403" in str(err) or "401" in str(err):
                raise
            time.sleep(20 * (attempt + 1))


def split_by_depth(label_sizes, depth_names):
    """label_sizes {file name: bytes}, depth_names = file names in agg_depth.
    -> (timestamps of non-empty left labels with depth, count of those without)."""
    boxed = [name[6:-4] for name, size in label_sizes.items()
             if name.startswith("cam_1_") and name.endswith(".txt") and size > 0]
    found = sorted(int(t) for t in boxed if f"cam_1_{t}.npz" in depth_names)
    return found, len(boxed) - len(found)


def listing(api, repo, path):
    """{file name: bytes} of one folder, empty if the folder is not there."""
    try:
        return {os.path.basename(f.path): getattr(f, "size", 0)
                for f in api.list_repo_tree(repo, path_in_repo=path, repo_type="dataset")}
    except Exception as err:
        if not missing(err):
            raise
        return {}


def list_labels(token):
    """[(repo, sequence folder, timestamp)] for boxed frames that have depth,
    and the number of boxed frames that have none."""
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    found, n_files, no_depth = [], 0, 0
    for repo, root in REPOS.items():
        for seq in api.list_repo_tree(repo, path_in_repo=root, repo_type="dataset"):
            if hasattr(seq, "size"):
                continue
            labels = listing(api, repo, f"{seq.path}/labels")
            depth = listing(api, repo, f"{seq.path}/agg_depth/cam_1") if labels else {}
            export = listing(api, repo, f"{seq.path}/export") if labels else {}
            if "output.laz.trajectory.json" not in export:
                print(f"SKIPPED {seq.path!r}: no labels or no trajectory file")
                continue
            times, without = split_by_depth(labels, depth)
            n_files += sum(n.startswith("cam_1_") and n.endswith(".txt") for n in labels)
            no_depth += without
            found += [(repo, seq.path, t) for t in times]
    print(f"left-camera label files: {n_files}, with boxes and depth: {len(found)}, "
          f"with boxes but no depth file: {no_depth}")
    return found, no_depth


class Sequences:
    """Camera calibration and trajectory of each sequence, loaded once."""

    def __init__(self, token):
        self.token, self.cache = token, {}

    def get(self, repo, seq):
        if seq not in self.cache:
            path = fetch(repo, f"{seq}/export/output.laz.trajectory.json", self.token)
            with open(path) as fh:
                tr = json.load(fh)
            os.remove(path)
            self.cache[seq] = {
                "cam": tr["camera_infos"]["cam_1"],
                "cam_to_rig": pose_matrix(tr["sensor_to_trajectory_poses"]["cam_1"]),
                "times": np.array([p[0] for p in tr["trajectory_poses"]], float),
                "poses": np.array([p[1] for p in tr["trajectory_poses"]], float),
            }
        return self.cache[seq]


def measure_frame(repo, seq, ts, boxes, info, token):
    """Depth rows for every box of one frame, with its ground position."""
    path = fetch(repo, f"{seq}/agg_depth/cam_1/cam_1_{ts}.npz", token)
    with np.load(path, allow_pickle=False) as archive:
        pts = archive["pts_cam"].astype(float)
    os.remove(path)
    cam = info["cam"]
    u, v = project(pts, cam)
    t = ts + cam.get("timestamp_offset", 0)
    cam_to_world = pose_matrix(pose_at(info["times"], info["poses"], t)) @ info["cam_to_rig"]
    rows = []
    for i, (cls, *box) in enumerate(boxes):
        others = [b[1:] for j, b in enumerate(boxes) if j != i]
        row = measure_box(pts, u, v, box, others)
        row.update(sequence=seq.split("/")[-1], timestamp_us=ts, cls=cls,
                   x1=box[0], y1=box[1], x2=box[2], y2=box[3], world_x=np.nan, world_y=np.nan)
        m = inside(u, v, box)
        if m.any():
            centre = cam_to_world @ np.append(np.median(pts[m], axis=0), 1.0)
            row["world_x"], row["world_y"] = float(centre[0]), float(centre[1])
        rows.append(row)
    return rows, pts, u, v


def draw_overlay(samples, token):
    """Boxes (red) and projected points (green = road level, red = below) on a few frames."""
    import cv2
    tiles = []
    for repo, seq, ts, boxes, u, v, below in samples:
        try:
            path = fetch(repo, f"{seq}/img/cam_1/cam_1_{ts}.jpg", token)
        except Exception as err:
            print(f"FAILED overlay image {seq} {ts}: {type(err).__name__}")
            continue
        img = cv2.imread(path)
        os.remove(path)
        for (cls, x1, y1, x2, y2), (bu, bv, bd) in zip(boxes, below):
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            for a, b, depth in zip(bu[::3], bv[::3], bd[::3]):
                colour = (0, 0, 255) if depth > 0.02 else (0, 255, 0)
                cv2.circle(img, (int(a), int(b)), 1, colour, -1)
        tiles.append(cv2.resize(img, (960, 600)))
    if tiles:
        tiles += [np.zeros_like(tiles[0])] * (len(tiles) % 2)
        cv2.imwrite(f"{OUT}/overlay.jpg",
                    np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))


def draw_review(table, where, token):
    """Crops of every spot deeper than REVIEW_DEPTH_MM, for a kerb check by eye.
    Writes review_NN.jpg and review.csv. where: (sequence, timestamp) -> (repo, folder)."""
    import cv2
    picked = review_rows(table)
    tiles, listed = [], []
    for n, row in enumerate(picked.itertuples()):
        repo, seq = where[(row.sequence, row.timestamp_us)]
        sheet, place = n // REVIEW_PER_SHEET + 1, n % REVIEW_PER_SHEET + 1
        listed.append({"sheet": sheet, "place": place, "spot": int(row.spot),
                       "spot_depth_mm": round(float(row.spot_depth_mm), 1),
                       "box_depth_mm": round(float(row.depth_mm), 1), "step_mm": round(float(row.step_mm), 1),
                       "sequence": row.sequence, "timestamp_us": int(row.timestamp_us), "verdict": ""})
        tile = np.zeros((400, 600, 3), np.uint8)
        try:
            path = fetch(repo, f"{seq}/img/cam_1/cam_1_{row.timestamp_us}.jpg", token)
            img = cv2.imread(path)
            os.remove(path)
            box = (row.x1, row.y1, row.x2, row.y2)
            gx1, gy1, gx2, gy2 = (int(c) for c in grow(box, RING_FRAC))
            cv2.rectangle(img, (gx1, gy1), (gx2, gy2), (0, 255, 255), 2)
            cv2.rectangle(img, (int(row.x1), int(row.y1)), (int(row.x2), int(row.y2)), (0, 0, 255), 2)
            left, top, right, bottom = crop_window(box, img.shape[1], img.shape[0])
            tile = cv2.resize(img[top:bottom, left:right], (600, 400))
        except Exception as err:
            print(f"FAILED review image {seq} {row.timestamp_us}: {type(err).__name__}")
            listed[-1]["verdict"] = "no image"
        flag = (0, 0, 255) if row.step_mm > STEP_FLAG_MM else (255, 255, 255)
        cv2.rectangle(tile, (0, 0), (600, 32), (0, 0, 0), -1)
        cv2.putText(tile, f"{place}  spot {row.spot}  {row.spot_depth_mm:.0f} mm", (8, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(tile, f"step {row.step_mm:.0f}", (470, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.7, flag, 2)
        tiles.append(tile)
    for sheet in range(0, len(tiles), REVIEW_PER_SHEET):
        part = tiles[sheet:sheet + REVIEW_PER_SHEET]
        part += [np.zeros((400, 600, 3), np.uint8)] * (REVIEW_PER_SHEET - len(part))
        cv2.imwrite(f"{OUT}/review_{sheet // REVIEW_PER_SHEET + 1:02d}.jpg",
                    np.vstack([np.hstack(part[i:i + 3]) for i in range(0, REVIEW_PER_SHEET, 3)]))
    import pandas as pd
    pd.DataFrame(listed, columns=["sheet", "place", "spot", "spot_depth_mm", "box_depth_mm", "step_mm",
                                  "sequence", "timestamp_us", "verdict"]).to_csv(f"{OUT}/review.csv", index=False)
    return len(listed)


def main():
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    token = get_token()
    frames, no_depth = list_labels(token)
    assert frames, "no labelled frames with depth found"

    with ThreadPoolExecutor(8) as pool:
        paths = list(pool.map(lambda f: fetch(f[0], f"{f[1]}/labels/cam_1_{f[2]}.txt", token), frames))
    seqs = Sequences(token)
    labels = {}                      # (repo, seq, ts) -> boxes in pixels
    for (repo, seq, ts), path in zip(frames, paths):
        cam = seqs.get(repo, seq)["cam"]
        with open(path) as fh:
            boxes = parse_labels(fh.read(), cam["image_width"], cam["image_height"])
        if boxes:
            labels[(repo, seq, ts)] = boxes
    classes = sorted({b[0] for bs in labels.values() for b in bs})
    counts = {c: sum(b[0] == c for bs in labels.values() for b in bs) for c in classes}
    print(f"boxes per class id: {counts}")
    assert len(classes) == 2, f"expected 2 classes, found {classes}"

    # which id is the hole class: the one whose boxes sit lower than the road around them
    medians = {}
    for c in classes:
        keys = [k for k, bs in labels.items() if any(b[0] == c for b in bs)]
        values = []
        for key in keys[::max(1, len(keys) // PROBE_BOXES)][:PROBE_BOXES]:
            try:
                rows, *_ = measure_frame(*key, labels[key], seqs.get(*key[:2]), token)
            except Exception as err:
                print(f"FAILED probe {key[1]} {key[2]}: {type(err).__name__}")
                continue
            values += probe_heights(rows, c)
        assert values, f"no usable probe box for class {c}"
        medians[c] = float(np.median(values))
    negative = max(medians, key=medians.get)
    positive = min(medians, key=medians.get)
    print(f"median height below road by class (mm, positive = hole): {medians}")
    assert medians[negative] > 0 > medians[positive], "classes not told apart: check overlay and projection"

    chosen = []
    by_seq = {}
    for (repo, seq, ts), bs in labels.items():
        if any(b[0] == negative for b in bs):
            by_seq.setdefault((repo, seq), []).append(ts)
    for (repo, seq), times in sorted(by_seq.items()):
        chosen += [(repo, seq, t) for t in spaced(times, FRAME_SPACING_S)]
    print(f"frames to measure: {len(chosen)} (about {len(chosen) * 7 / 1000:.1f} GB, deleted after use)")

    rows, samples, failed = [], [], 0
    step = max(1, len(chosen) // 6)
    for n, key in enumerate(chosen):
        boxes = [b for b in labels[key] if b[0] == negative]
        try:
            got, pts, u, v = measure_frame(*key, boxes, seqs.get(*key[:2]), token)
        except Exception as err:
            failed += 1
            print(f"FAILED {key[1]} {key[2]}: {type(err).__name__} {err}")
            continue
        rows += got
        if n % step == 0 and len(samples) < 6:
            below = []
            for _, *box in boxes:
                wide = inside(u, v, grow(box, RING_FRAC))
                if wide.sum() >= 3:
                    normal, d, _ = fit_road_plane(pts[wide & ~inside(u, v, box)]
                                                  if (wide & ~inside(u, v, box)).sum() >= 3 else pts[wide])
                    below.append((u[wide], v[wide], depth_below(pts[wide], normal, d)))
                else:
                    below.append(([], [], []))
            samples.append((*key, boxes, u, v, below))
        if (n + 1) % 100 == 0:
            print(f"  {n + 1}/{len(chosen)} frames")

    table = pd.DataFrame(rows)
    assert len(table), "no boxes were measured"
    has_pos = table.world_x.notna()
    table["spot"] = -1
    table.loc[has_pos, "spot"] = assign_spots(table.loc[has_pos, ["world_x", "world_y"]].values, SAME_SPOT_M)
    table.to_csv(f"{OUT}/boxes.csv", index=False)
    draw_overlay(samples, token)
    n_review = draw_review(table, {(seq.split("/")[-1], ts): (repo, seq) for repo, seq, ts in chosen}, token)

    spots = spot_table(table, table.usable)
    by_limit = {mm: int(len(spot_table(table, table.usable & (table.step_mm <= mm)))) for mm in STEP_CHECKS_MM}
    n_spots_all = int(table.loc[has_pos, "spot"].nunique())
    summary = {
        "label": "Measured",
        "boxes_per_class_id": counts,
        "negative_class_id": int(negative),
        "boxed_frames_without_depth": no_depth,
        "frames_measured": len(chosen) - failed,
        "frames_failed": failed,
        "negative_boxes_measured": int(len(table)),
        "usable_boxes": int(table.usable.sum()),
        "spots_a_step_limit_would_keep_record_only": by_limit,
        "spots_for_kerb_review": n_review,
        "review_depth_mm": REVIEW_DEPTH_MM,
        "share_of_boxes_with_30_points": round(float((table.box_pts >= MIN_BOX_PTS).mean()), 3),
        "spots_all": n_spots_all,
        "usable_spots": int(len(spots)),
        "median_depth_mm": round(float(spots.depth_mm.median()), 1) if len(spots) else None,
        "median_road_noise_mm": round(float(spots.noise_mm.median()), 1) if len(spots) else None,
        "spots_deeper_than_2x_noise": int((spots.depth_mm > 2 * spots.noise_mm).sum()),
        "pass_rule_usable_spots": MIN_USABLE_SPOTS,
        "result": "PASS" if len(spots) >= MIN_USABLE_SPOTS else "FAIL",
    }
    with open(f"{OUT}/summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print("\nSUMMARY")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print("Now open overlay.jpg: the red boxes must sit on holes and the points must follow the road.")
    print("Then send the review sheets: each crop is checked for a kerb or second surface beside the box.")


if __name__ == "__main__":
    main()

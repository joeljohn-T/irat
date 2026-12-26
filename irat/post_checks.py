import importlib.util
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
FOV_WIDE_DEG = 69.4
SENSOR_W, SENSOR_H = 1920, 1080
FX_OLD, FX_NEW = 462.0, 616.0
NOISE_CUT = 2.0
FIXED_CUT_MM = 20.0
RUNS = 2000
SEED = 68
CLEAR_TRIES = 40
CLEAR_BINS = 8
BURST_S = 10.0
MIN_NOISE_MM = 0.001


def load(name, *parts):
    spec = importlib.util.spec_from_file_location(name, ROOT.joinpath("scripts", *parts))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def focal_px(fov_deg, across_px, out_scale):
    if not 0 < fov_deg < 180 or across_px <= 0 or out_scale <= 0:
        raise ValueError("the view angle must be between 0 and 180 degrees and the sizes positive")
    return across_px / 2 / math.tan(math.radians(fov_deg) / 2) * out_scale


def view_deg(size_px, focal):
    if focal <= 0:
        raise ValueError("the focal length must be positive")
    return 2 * math.degrees(math.atan(size_px / 2 / focal))


def flat_level(noise_mm, percentile=95):
    return norm.ppf(percentile / 100) * np.asarray(noise_mm, float)


def interval(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return (float("nan"), float("nan")) if len(v) == 0 else tuple(float(x) for x in np.percentile(v, [2.5, 97.5]))


def group_interval(groups, fn, runs=RUNS, seed=SEED):
    groups = np.asarray(groups)
    members = [np.flatnonzero(groups == g) for g in pd.unique(groups)]
    if len(members) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    return interval([fn(np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])) for _ in range(runs)])


def shuffled_interval(depth, noise, width, cut, rank_corr, keep_noise_link, runs=RUNS, seed=SEED):
    depth, noise, width = (np.asarray(x, float) for x in (depth, noise, width))
    if not (noise > 0).all():
        raise ValueError("noise must be positive")
    rng, out = np.random.default_rng(seed), []
    for _ in range(runs):
        order = rng.permutation(len(depth))
        mixed = (depth / noise)[order] * noise if keep_noise_link else depth[order]
        deep = mixed > cut * noise
        out.append(rank_corr(mixed[deep], width[deep]))
    return interval(out)


def spots_per_drive(boxes, assign, radius):
    out, used = pd.Series(-1, index=boxes.index), 0
    placed = boxes[boxes["world_x"].notna()]
    for _, g in placed.groupby("sequence", sort=False):
        ids = np.asarray(assign(g[["world_x", "world_y"]].to_numpy(), radius))
        out[g.index] = ids + used
        used += ids.max() + 1
    return out


def mixed_spots(boxes):
    b = boxes[boxes["usable"] & (boxes["spot"] >= 0)]
    return int((b.groupby("spot")["sequence"].nunique() > 1).sum())


def f1(call, label):
    call, label = np.asarray(call, bool), np.asarray(label, bool)
    total = int(call.sum()) + int(label.sum())
    return float("nan") if total == 0 else 2 * int((call & label).sum()) / total


def f1_gap(call, label):
    return f1(call, label) - f1(np.ones(len(label), bool), label)


def auroc_inside(score, label, group):
    d = pd.DataFrame(dict(score=np.asarray(score, float), label=np.asarray(label, bool), group=np.asarray(group)))
    top = bottom = 0.0
    for _, g in d.groupby("group"):
        yes, no = int(g["label"].sum()), int((~g["label"]).sum())
        if yes and no:
            top += g["score"].rank()[g["label"]].sum() - yes * (yes + 1) / 2
            bottom += yes * no
    return float("nan") if bottom == 0 else top / bottom


def overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def clear_boxes(rng, sizes, taken, tries, width, height):
    out = []
    for _ in range(tries):
        w, h = sizes[rng.integers(len(sizes))]
        x, y = rng.uniform(0, max(width - w, 0)), rng.uniform(0, max(height - h, 0))
        box = (x, y, x + w, y + h)
        if not any(overlaps(box, t) for t in taken):
            out.append(box)
    return out


def flat_by_width(clear_width, clear_depth, width, bins=CLEAR_BINS):
    w, d = pd.Series(np.asarray(clear_width, float)), pd.Series(np.asarray(clear_depth, float))
    part = pd.qcut(w, bins, labels=False, duplicates="drop")
    return np.interp(width, w.groupby(part).median(), d.groupby(part).median())


def bursts(names, gap_s=BURST_S):
    when = {n: datetime.strptime(n[:15], "%Y%m%d_%H%M%S") for n in set(names)}
    number, last, out = 0, None, {}
    for n in sorted(when, key=lambda k: (when[k], k)):
        if last is not None and (when[n] - last).total_seconds() > gap_s:
            number += 1
        out[n], last = number, when[n]
    return np.array([out[n] for n in names])

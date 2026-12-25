import math
import random
from collections import Counter

import numpy as np

OBJECTS = {
    "manhole": "fixed", "patch": "fixed", "bricks": "fixed", "stain": "fixed", "crack": "fixed", "road edge": "fixed", "speed bump": "fixed",
    "paint": "fixed", "dirt or gravel": "fixed", "other fixed": "fixed",
    "vehicle": "passing", "person": "passing", "animal": "passing", "vehicle shadow": "passing", "litter": "passing", "other passing": "passing",
    "puddle": "cannot tell", "fixed shadow": "cannot tell", "pothole": "cannot tell", "unclear": "cannot tell",
}
LABEL_FIELDS = ["item", "object", "same_as", "note"]


def slot_starts(lo, hi, step):
    if step <= 0 or hi <= lo:
        raise ValueError("bad stretch or step")
    return [round(lo + i * step, 3) for i in range(int(math.ceil((hi - lo) / step - 1e-9)))]


def tile_frames(frames, lo, hi, step):
    out, i = [], 0
    for k, start in enumerate(slot_starts(lo, hi, step)):
        while i < len(frames) and frames[i][1] < start - 1e-9:
            i += 1
        if i == len(frames) or frames[i][1] >= start + step - 1e-9:
            raise ValueError(f"no frame for the tile at {start} s")
        out.append((k, frames[i][0], frames[i][1]))
    return out


def frame_differences(sheet, boxes, tol):
    one, two = dict(sheet), dict(boxes)
    shared = set(one) & set(two)
    if not shared:
        raise ValueError("no frame in common")
    alone = set(one) ^ set(two)
    first, last = min(shared), max(shared)
    return dict(times=sum(abs(one[f] - two[f]) > tol for f in shared), inside=sum(first < f < last for f in alone), edge=sum(not first < f < last for f in alone))


def tile_place(k, columns, rows, tile_w, tile_h, head, gap):
    if k < 0 or min(columns, rows, tile_w, tile_h) < 1:
        raise ValueError("bad tile number or sheet shape")
    sheet, spot = divmod(k, columns * rows)
    row, column = divmod(spot, columns)
    return sheet + 1, column * tile_w, head + row * (tile_h + gap)


def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def best_tile(tiles, boxed):
    if not tiles or not boxed:
        raise ValueError("tiles and boxed frames are both needed")
    by_frame = {f: (t, box) for f, t, box in boxed}
    exact = [(k, by_frame[f][1]) for k, f, _ in tiles if f in by_frame]
    if exact:
        k, box = max(exact, key=lambda x: (box_area(x[1]), x[0]))
        return k, box, 0.0
    _, k, box, gap = min(((abs(t - tt), k, box, t - tt) for k, _, tt in tiles for _, t, box in boxed), key=lambda x: (x[0], x[1]))
    return k, box, round(gap, 3)


def shuffled_names(keys, seed, letter="A"):
    keys = sorted(keys)
    if len(set(keys)) != len(keys):
        raise ValueError("the same alarm is listed twice")
    random.Random(seed).shuffle(keys)
    return [(f"{letter}{i:02d}", k) for i, k in enumerate(keys, 1)]


def square_round(box, width, height, grow, smallest):
    side = min(max(grow * max(box[2] - box[0], box[3] - box[1]), smallest), width, height)
    x = min(max((box[0] + box[2]) / 2 - side / 2, 0), width - side)
    y = min(max((box[1] + box[3]) / 2 - side / 2, 0), height - side)
    return int(x), int(y), int(side)


def read_labels(rows, items, name="labels"):
    out, bad = {}, []
    for r in rows:
        where = f"{name} line {r.get('line', '?')}"
        item, thing, same = r["item"].upper(), " ".join(r["object"].lower().split()), r["same_as"].upper()
        if item not in items:
            bad.append(f"{where}: {r['item']!r} is not in the list")
            continue
        if item in out:
            bad.append(f"{where}: {item} is listed twice")
            continue
        if thing not in OBJECTS:
            bad.append(f"{where}: {item} has object {r['object']!r}, which is not in the list of words")
        if same and (same not in items or same == item):
            bad.append(f"{where}: same_as {r['same_as']!r} must be another item")
        out[item] = dict(object=thing, kind=OBJECTS.get(thing), same_as=same, note=r["note"])
    bad += [f"{name}: {i} has no row" for i in items if i not in out]
    return out, bad


def upper_limit(k, n, level=0.95):
    from scipy.stats import beta
    if not 0 <= k <= n or n < 1:
        raise ValueError("k must be between 0 and n, and n at least 1")
    return 1.0 if k == n else float(beta.ppf(level, k + 1, n - k))


def lower_limit(k, n, level=0.95):
    from scipy.stats import beta
    if not 0 <= k <= n or n < 1:
        raise ValueError("k must be between 0 and n, and n at least 1")
    return 0.0 if k == 0 else float(beta.ppf(1 - level, k, n - k + 1))


def zero_returns_needed(rate, level=0.95):
    if not 0 < rate < 1:
        raise ValueError("the rate must be between 0 and 1")
    return math.floor(math.log(1 - level) / math.log(1 - rate)) + 1


def kappa(pairs):
    n = len(pairs)
    if not n:
        raise ValueError("no pairs")
    same = sum(a == b for a, b in pairs) / n
    one, two = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    chance = sum(one[k] * two[k] for k in one) / n ** 2
    return None if math.isclose(chance, 1.0) else (same - chance) / (1 - chance)


def join_labels(one, two):
    if set(one) != set(two):
        raise ValueError("the two labellers have different items")
    return {i: one[i]["kind"] if one[i]["kind"] == two[i]["kind"] else "cannot tell" for i in one}


def share_of(rate, chance):
    if not 0 < chance <= 1 or rate < 0:
        raise ValueError("bad rate or chance")
    return min(1.0, rate / chance)


def to_metres(lat, lon, lat0, lon0):
    return np.column_stack([(np.asarray(lon, float) - lon0) * 111320.0 * math.cos(math.radians(lat0)), (np.asarray(lat, float) - lat0) * 110574.0])


def along(points, line):
    line = np.asarray(line, float)
    step = np.hypot(*np.diff(line, axis=0).T)
    line = line[np.r_[True, step > 0.5]]
    seg = np.diff(line, axis=0)
    length = np.hypot(*seg.T)
    start = np.r_[0.0, np.cumsum(length)]
    out = []
    for p in np.atleast_2d(points):
        t = np.clip(((p - line[:-1]) * seg).sum(1) / length ** 2, 0, 1)
        i = int(np.hypot(*(line[:-1] + t[:, None] * seg - p).T).argmin())
        out.append(start[i] + t[i] * length[i])
    return np.array(out), float(start[-1])


def matches(a, b, limit, move=0.0, length=math.inf):
    b = np.asarray(b, float) + move
    if math.isfinite(length):
        b = b % length
    return int(sum(np.abs(b - x).min() <= limit for x in a)) if len(b) else 0


def by_luck(a, b, limit, length, near=60, far=400, step=10):
    moves = [s * m for s in (-1, 1) for m in range(near, far + 1, step)]
    return float(np.mean([matches(a, b, limit, m, length) for m in moves]))

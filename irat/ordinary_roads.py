import math

import numpy as np

from irat import tracking as tk
from irat.label_files import FileProblem, number

LABEL_FIELDS = ["clip", "session", "pothole_id", "first_s", "last_s", "place", "water", "sure", "note"]
WINDOW_FIELDS = ["clip", "session", "use", "start_s", "end_s", "context_start_s", "context_end_s"]
NONE = "none"
SUMS = ["sure", "hits", "duplicates", "real", "hits_real", "false_alarms", "km", "km_script_16", "seconds"]
SEEN = ["no_box", "no_box_in_third"]
RATES = {"hit rate, sure": ("hits", "sure"), "hit rate, unsure counted as real": ("hits_real", "real"), "false alarms per km": ("false_alarms", "km"), "false alarms per km, script 16 distance": ("false_alarms", "km_script_16"),
         "sure potholes with no box at all": ("no_box", "sure"), "sure potholes with no box in their third": ("no_box_in_third", "sure")}


def read_windows(rows):
    out = {}
    for r in rows:
        w = dict(session=int(r["session"]), a=float(r["start_s"]), b=float(r["end_s"]), lo=float(r["context_start_s"]), hi=float(r["context_end_s"]))
        if not 0 <= w["lo"] <= w["a"] < w["b"] <= w["hi"]:
            raise ValueError(f"window {r['clip']}: bad times")
        if r["clip"] in out:
            raise ValueError(f"window {r['clip']} is listed twice")
        out[r["clip"]] = w
    return out


def read_labels(rows, windows, name="labels"):
    holes, empty, bad, seen = {w: [] for w in windows}, set(), [], set()
    for r in rows:
        where = f"{name} line {r.get('line', '?')}"
        w = r["clip"]
        if w not in windows:
            bad.append(f"{where}: window {w!r} is not in the list")
            continue
        win = windows[w]
        if r["session"] != str(win["session"]):
            bad.append(f"{where}: {w} is session {win['session']}, not {r['session']!r}")
        if r["pothole_id"].lower() == NONE:
            empty.add(w)
            continue
        pid = r["pothole_id"]
        if not pid.startswith(w + "-") or pid in seen:
            bad.append(f"{where}: pothole_id {pid!r} must start with {w}- and be used once")
        seen.add(pid)
        try:
            first, last = number(r["first_s"], "first_s", where), number(r["last_s"], "last_s", where)
        except FileProblem as e:
            bad.append(str(e))
            continue
        if not win["lo"] - 0.05 <= first <= last <= win["hi"] + 0.05:
            bad.append(f"{where}: {first}-{last} s must lie in {win['lo']}-{win['hi']} s and not end before it starts")
        place, water, sure = r["place"].lower(), r["water"].lower(), r["sure"].lower()
        if place not in tk.PLACES:
            bad.append(f"{where}: place must be left, centre or right, found {r['place']!r}")
        if water not in ("yes", "no") or sure not in ("yes", "no"):
            bad.append(f"{where}: water and sure must be yes or no")
        holes[w].append(dict(pothole_id=pid, first_s=first, last_s=last, place=place, water=water == "yes", sure=sure == "yes", note=r["note"]))
    for w in windows:
        if w in empty and holes[w]:
            bad.append(f"{name}: {w} is marked none but also has potholes")
        if w not in empty and not holes[w]:
            bad.append(f"{name}: {w} has no row. Add its potholes, or one row with pothole_id none")
    return holes, bad


def owns(hole, a, b):
    return a <= hole["last_s"] < b


def frames_of(track, frames):
    out, i = [], 0
    for box in track["boxes"]:
        while i < len(frames) and (frames[i][1] < track["t0"] or box not in [d[0] for d in frames[i][2]]):
            i += 1
        if i == len(frames):
            raise ValueError(f"track {track['id']}: a box is on no frame")
        out.append(frames[i][0])
        i += 1
    return out


def overlap_of_smaller(a, b):
    wide = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    high = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return wide * high / small if small > 0 else 0.0


def same_hole(one, two, box_share, frame_share):
    first, second = dict(zip(one["at"], one["boxes"])), dict(zip(two["at"], two["boxes"]))
    both = sorted(set(first) & set(second))
    if not both:
        return False
    return sum(overlap_of_smaller(first[f], second[f]) >= box_share for f in both) / len(both) >= frame_share


def merge_tracks(tracks, box_share, frame_share, min_boxes):
    group = list(range(len(tracks)))
    for i in range(len(tracks)):
        for j in range(i):
            if group[i] != group[j] and same_hole(tracks[i], tracks[j], box_share, frame_share):
                keep, drop = min(group[i], group[j]), max(group[i], group[j])
                group = [keep if g == drop else g for g in group]
    out = []
    for g in sorted(set(group)):
        parts = [t for t, x in zip(tracks, group) if x == g]
        at = sorted({f for t in parts for f in t["at"]})
        if len(at) >= min_boxes:
            out.append(dict(id=parts[0]["id"], t0=min(t["t0"] for t in parts), t1=max(t["t1"] for t in parts), frames=len(at), at=at, places=set().union(*(t["places"] for t in parts))))
    return out


def score_window(tracks, holes, assigned, a, b):
    mine = {h["pothole_id"]: h["sure"] for h in holes if owns(h, a, b)}
    on = {}
    for t in tracks:
        on.setdefault(assigned[t["id"]], []).append(t)
    hit = [p for p in mine if p in on]
    return dict(sure=sum(mine.values()), hits=sum(mine[p] for p in hit), duplicates=sum(len(on[p]) - 1 for p in hit if mine[p]), real=len(mine), hits_real=len(hit),
                false_alarms=sum(a <= t["t1"] < b for t in on.get(None, [])))


def never_seen(frames, holes, a, b, width, low):
    out = {}
    for h in holes:
        if h["sure"] and owns(h, a, b):
            boxes = [box for _, t, found in frames if h["first_s"] - 1e-9 <= t <= h["last_s"] + 1e-9 for box, conf in found if conf >= low]
            out[h["pothole_id"]] = (not boxes, not any(tk.place_of((x[0] + x[2]) / 2, width) == h["place"] for x in boxes))
    return out


def edge_fixes(rows, a, b, step=1.0, miss=1.0):
    rows = sorted(set(rows))
    if b <= a or step <= 0:
        raise ValueError("bad window or step")
    if not rows or rows[0][0] > a + miss or rows[-1][0] < b - miss:
        raise FileProblem(f"the GPS file does not reach across {a}-{b} s")
    a, b = max(a, rows[0][0]), min(b, rows[-1][0])
    times = [a + i * step for i in range(int(math.ceil((b - a) / step - 1e-9)))] + [b]
    t = [r[0] for r in rows]
    return list(zip(times, np.interp(times, t, [r[1] for r in rows]).tolist(), np.interp(times, t, [r[2] for r in rows]).tolist()))


def driven_km(rows, a, b, distance):
    fixes = edge_fixes(rows, a, b)
    km, dropped = distance(fixes)
    return km * (b - a) / (fixes[-1][0] - fixes[0][0]), dropped


def add_rows(rows):
    rows = list(rows)
    return {k: sum(r[k] for r in rows) for k in SUMS + [k for k in SEEN if all(k in r for r in rows)]}


def by_drive(rows):
    out = {}
    for r in rows:
        out.setdefault(r["session"], []).append(r)
    return {s: add_rows(v) for s, v in sorted(out.items())}


def whole_drives(windows, clips, lengths):
    if set(windows) != set(lengths) or not set(clips) <= set(windows):
        raise ValueError("every drive needs windows and a length")
    out = {}
    for s, w in windows.items():
        clip = clips.get(s, dict.fromkeys(SUMS, 0))
        rest = lengths[s] - clip["seconds"]
        if rest <= 0 or w["seconds"] <= 0:
            raise ValueError(f"session {s}: no time left outside the clip")
        out[s] = {k: clip[k] + w[k] * rest / w["seconds"] for k in SUMS}
    return out


def interval(drives, top, bottom, runs, seed, conf):
    values = np.array([[d[top], d[bottom]] for d in drives.values()], float)
    pick = np.random.default_rng(seed).integers(0, len(values), size=(runs, len(values)))
    sums = values[pick].sum(axis=1)
    good = sums[:, 1] > 0
    if not good.any():
        return None, None, runs
    lo, hi = np.quantile(sums[good, 0] / sums[good, 1], [(1 - conf) / 2, (1 + conf) / 2])
    return float(lo), float(hi), int(runs - good.sum())


def rate_table(drives, runs, seed, conf, setting, table):
    total = add_rows(drives.values())
    out = []
    for name, (top, bottom) in RATES.items():
        if top not in total:
            continue
        lo, hi, skipped = interval(drives, top, bottom, runs, seed, conf)
        out.append(dict(table=table, setting=setting, rate=name, top=round(total[top], 3), bottom=round(total[bottom], 3), value=tk.ratio(total[top], total[bottom]), low=lo, high=hi, drives=len(drives), draws_without_value=skipped))
    return out


def match_labels(one, two):
    from scipy.optimize import linear_sum_assignment
    if not one or not two:
        return []
    gain = np.zeros((len(one), len(two)))
    for i, p in enumerate(one):
        for j, q in enumerate(two):
            shared = tk.overlap_s(p["first_s"], p["last_s"], q["first_s"], q["last_s"])
            apart = abs(tk.PLACES.index(p["place"]) - tk.PLACES.index(q["place"]))
            if shared is not None and apart <= 1:
                gain[i, j] = 1000.0 + shared + (0.001 if apart == 0 else 0.0)
    rows, cols = linear_sum_assignment(-gain)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if gain[i, j] > 0]


def kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    same = sum(a == b for a, b in pairs) / n
    p, q = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    chance = p * q + (1 - p) * (1 - q)
    return None if math.isclose(chance, 1.0) else (same - chance) / (1 - chance)


def compare_labels(one, two, windows):
    rows, sure_pairs = [], []
    n = dict(matched=0, only_1=0, only_2=0, sure_unsure=0, edge=0)
    n_in = dict(matched=0, only_1=0, only_2=0)

    def line(w, kind, p, q):
        rows.append(dict(clip=w, session=windows[w]["session"], kind=kind, in_window="yes" if any(h and owns(h, windows[w]["a"], windows[w]["b"]) for h in (p, q)) else "context",
                         **{f"{k}_{i}": ("" if not h else ("yes" if h[k] else "no") if k == "sure" else h[k]) for i, h in ((1, p), (2, q)) for k in ("pothole_id", "first_s", "last_s", "place", "sure", "note")}, decision=""))

    for w, win in windows.items():
        pairs = match_labels(one[w], two[w])
        left, right = {i for i, _ in pairs}, {j for _, j in pairs}
        for i, j in pairs:
            p, q = one[w][i], two[w][j]
            inside = (owns(p, win["a"], win["b"]), owns(q, win["a"], win["b"]))
            n["matched"] += 1
            n_in["matched"] += any(inside)
            sure_pairs.append((p["sure"], q["sure"]))
            if p["sure"] != q["sure"]:
                n["sure_unsure"] += 1
                line(w, "sure against unsure", p, q)
            if inside[0] != inside[1]:
                n["edge"] += 1
                line(w, "one says in the window, one says context", p, q)
        for i, p in enumerate(one[w]):
            if i not in left:
                n["only_1"] += 1
                n_in["only_1"] += owns(p, win["a"], win["b"])
                line(w, "only labeller 1", p, None)
        for j, q in enumerate(two[w]):
            if j not in right:
                n["only_2"] += 1
                n_in["only_2"] += owns(q, win["a"], win["b"])
                line(w, "only labeller 2", None, q)

    def agreement(c):
        return tk.ratio(2 * c["matched"], 2 * c["matched"] + c["only_1"] + c["only_2"])
    figures = dict(all_labels=n, in_window=n_in, agreement_all=agreement(n), agreement_in_window=agreement(n_in),
                   same_sure=tk.ratio(sum(a == b for a, b in sure_pairs), len(sure_pairs)), kappa_sure=kappa(sure_pairs),
                   windows_both_empty=sum(not one[w] and not two[w] for w in windows))
    return rows, figures

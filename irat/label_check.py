import csv
import random

CLASSES = ["linear_crack", "alligator_crack", "pothole"]
SOURCES = ["both", "model_only", "label_only"]
VERDICTS = ("ok", "loose", "class", "none", "unsure")
MISSING = ["missing_linear", "missing_alligator", "missing_pothole"]
FEW = 0.10
MANY = 0.20
RESAMPLES = 2000
SEED = 73
VAL_IMAGES = 770


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def share(part, whole):
    return part / whole if whole else float("nan")


def word(value):
    if value != value:
        return "UNKNOWN"
    return "FEW" if value < FEW else "MANY" if value >= MANY else "SOME"


def join_verdicts(key, verdicts, column):
    given = {}
    for r in verdicts:
        if r[column] in given:
            raise ValueError(f"{column} {r[column]} is judged twice")
        given[r[column]] = r
    wanted = [r[column] for r in key]
    if len(set(wanted)) != len(wanted):
        raise ValueError(f"the key has the same {column} twice")
    if set(wanted) != set(given):
        raise ValueError(f"{len(set(wanted) ^ set(given))} {column} rows are in only one of the two files")
    return [dict(r, **{k: v.strip() for k, v in given[r[column]].items() if k != column}) for r in key]


def check_words(rows):
    bad = [r for r in rows if r["verdict"] not in VERDICTS]
    if bad:
        raise ValueError(f"{len(bad)} verdicts are empty or not one of {', '.join(VERDICTS)}")
    return rows


def photo_table(photos, labels):
    table = {}
    for r in photos:
        missing = [int(r[c]) for c in MISSING]
        if min(missing) < 0 or int(r["unsure_missing"]) < 0:
            raise ValueError(f"photo {r['photo']} has a count below 0")
        table[r["photo"]] = dict(missing=missing, unsure_missing=int(r["unsure_missing"]), labels=[])
    for r in labels:
        table[r["photo"]]["labels"].append((CLASSES.index(r["class"]), r["verdict"]))
    return table


def rates(rows, only=None):
    found = [v for r in rows for c, v in r["labels"] if only is None or c == only]
    missing = sum(sum(r["missing"]) if only is None else r["missing"][only] for r in rows)
    n = len(found)
    wrong = sum(v in ("class", "none") for v in found)
    unsure = found.count("unsure")
    real = n - found.count("none")
    extra = sum(r["unsure_missing"] for r in rows) if only is None else 0
    return dict(labels=n, wrong=wrong, wrong_class=found.count("class"), nothing=found.count("none"), loose=found.count("loose"), unsure=unsure, missing=missing, unsure_missing=extra,
                wrong_share=share(wrong, n), wrong_share_high=share(wrong + unsure, n), loose_share=share(found.count("loose"), n),
                missing_share=share(missing, missing + real), missing_share_high=share(missing + extra, missing + extra + real), missing_per_photo=share(missing, len(rows)))


def interval(values):
    values = sorted(v for v in values if v == v)
    if not values:
        return [float("nan")] * 2
    return [values[int(0.025 * (len(values) - 1))], values[round(0.975 * (len(values) - 1))]]


def intervals(rows, names, only=None):
    rng = random.Random(SEED)
    draws = [rates(rng.choices(rows, k=len(rows)), only) for _ in range(RESAMPLES)]
    return {n: interval([d[n] for d in draws]) for n in names}


def answer(all_rates):
    wrong, missing = word(all_rates["wrong_share"]), word(all_rates["missing_share"])
    order = ["UNKNOWN", "FEW", "SOME", "MANY"]
    return dict(wrong=wrong, missing=missing, overall="UNKNOWN" if "UNKNOWN" in (wrong, missing) else max(wrong, missing, key=order.index))


def weighted(boxes, counts, source, words):
    total = part = 0.0
    for c in CLASSES:
        judged = [b["verdict"] for b in boxes if b["source"] == source and b["class"] == c]
        size = counts[source, c]
        if size and not judged:
            raise ValueError(f"no {source} {c} box was judged, but there are {size}")
        if size:
            total += size
            part += size * sum(v in words for v in judged) / len(judged)
    return share(part, total)


def blind_wrong(boxes, counts):
    size = {s: sum(counts[s, c] for c in CLASSES) for s in ("both", "label_only")}
    return share(sum(n * weighted(boxes, counts, s, ("class", "none")) for s, n in size.items()), sum(size.values()))


def blind_interval(boxes, counts):
    rng, groups = random.Random(SEED), {}
    for b in boxes:
        groups.setdefault((b["source"], b["class"]), []).append(b)
    return interval([blind_wrong([b for k in sorted(groups) for b in rng.choices(groups[k], k=len(groups[k]))], counts) for _ in range(RESAMPLES)])


def rough_scores(boxes, counts, found, val_labels):
    size = {s: sum(counts[s, c] for c in CLASSES) for s in SOURCES}
    if size["both"] + size["label_only"] != val_labels:
        raise ValueError("found and missed labels do not add up to all labels")
    right = [sum(size[s] * weighted(boxes, counts, s, words) for s in ("both", "model_only")) for words in (("ok",), ("ok", "unsure"))]
    model = size["both"] + size["model_only"]
    nothing = share(found["nothing"], found["labels"])
    real = val_labels * (1 - nothing) + VAL_IMAGES * found["missing_per_photo"]
    return dict(precision=share(size["both"], model), recall=share(size["both"], val_labels), precision_fixed=[share(r, model) for r in right], recall_fixed=[share(r, real) for r in right], real_damage=real)

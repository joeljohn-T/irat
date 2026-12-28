SPLIT_ID = "ce7bd7818deff77b"
REMOVE_FROM = 20
SHARED_FROM = 50
SEEDS = (0, 1)
RESAMPLES = 2000
MAJORITY = 0.50


def removal_limit(rows, edges, share=MAJORITY):
    best = None
    for edge in sorted(edges, reverse=True):
        marks = [v for matches, v in rows if max(e for e in edges if e <= matches) == edge]
        if not marks or sum(v != "different" for v in marks) / len(marks) <= share:
            break
        best = edge
    return best


def linked_train_images(pairs, limit=REMOVE_FROM):
    return {r["other_image"] for r in pairs if r["part"] == "test" and r["other_part"] == "train" and int(r["matches"]) >= limit}


def test_images_with_a_match(pairs, limit):
    return {r["image"] for r in pairs if r["part"] == "test" and r["other_part"] == "train" and int(r["matches"]) >= limit}


def as_bits(names):
    bits = 0
    for name in names:
        bits |= 1 << int(name.rsplit("_", 1)[1])
    return f"{bits:x}"

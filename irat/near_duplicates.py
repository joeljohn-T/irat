SPLIT_ID = "ce7bd7818deff77b"
SEED = 42
GREY_SIZE = 64
BLUR = 9
HASH_SIZE = 16
HASH_LIMIT = 80
CUTOFF = None
LOOSE_CUTOFF = None
BIN_EDGES = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
PAIRS_PER_BIN = 12
MAIN_SHARE = 0.90
LOOSE_SHARE = 0.50
VERDICTS = ("same", "different")


def lowest_passing_edge(verdicts, share, edges=BIN_EDGES):
    best = None
    for edge in sorted(edges, reverse=True):
        marks = [v for e, v in verdicts if e == edge]
        if not marks:
            continue
        if marks.count("same") / len(marks) < share:
            break
        best = edge
    return best


def choose_cutoffs(verdicts, edges=BIN_EDGES):
    bad = [v for v in verdicts if v[0] not in edges or v[1] not in VERDICTS]
    if bad:
        raise ValueError(f"unknown bin or verdict: {bad[:3]}")
    return lowest_passing_edge(verdicts, MAIN_SHARE, edges), lowest_passing_edge(verdicts, LOOSE_SHARE, edges)

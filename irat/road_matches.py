SPLIT_ID = "ce7bd7818deff77b"
SEED = 42
WIDTH = 720
ROAD_TOP, ROAD_BOTTOM = 0.50, 0.85
MAX_POINTS = 800
RATIO = 0.80
EPIPOLAR_PX = 3.0
FLOOR = 8
VOTE_POINTS = 200
VOTE_SIZE = 32
SHORTLIST = 40
QUERIES = 800
MATCH_EDGES = [8, 10, 12, 15, 20, 30, 50, 100]
MOVE_EDGES = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
PAIRS_PER_BIN = 12
MIN_MATCHES = 50
MAX_MOVE = None
CANDIDATE_MOVE = 6.0
PASS_SHARE = 0.90
VERDICTS = ("same", "nearby", "different")


def band_of(value, edges):
    if value < edges[0]:
        raise ValueError(f"{value} is below the first band")
    return max(e for e in edges if e <= value)


def choose_min_matches(rows, edges=MATCH_EDGES, share=PASS_SHARE):
    best = None
    for edge in sorted(edges, reverse=True):
        marks = [v for matches, _, v in rows if band_of(matches, edges) == edge]
        if not marks:
            continue
        if sum(v != "different" for v in marks) / len(marks) < share:
            break
        best = edge
    return best


def choose_max_move(rows, min_matches, edges=MOVE_EDGES, share=PASS_SHARE):
    best = None
    for k, edge in enumerate(sorted(edges)[:-1]):
        marks = [v for matches, move, v in rows if matches >= min_matches and band_of(move, edges) == edge]
        if not marks:
            continue
        if marks.count("same") / len(marks) < share:
            break
        best = sorted(edges)[k + 1]
    return best


def choose_limits(by_matches, by_move):
    bad = [r for r in by_matches + by_move if r[2] not in VERDICTS]
    if bad:
        raise ValueError(f"unknown verdict: {bad[:3]}")
    matches = choose_min_matches(by_matches)
    return matches, None if matches is None else choose_max_move(by_move, matches)


def near_identical_images(key, verdicts):
    marks = {str(r["pair"]): r["verdict"] for r in verdicts}
    wrong = [r["pair"] for r in key if marks.get(str(r["pair"])) not in VERDICTS]
    if wrong or len(marks) != len(key):
        raise ValueError(f"every pair needs one verdict: {wrong[:3]}")
    found = {}
    for r in key:
        if marks[str(r["pair"])] == "same" or int(r["byte_identical"]):
            found.setdefault(r["part"], set()).add(r["image"])
    return found

"""
IRAT major project | Tier 1 (Detect) | tracking and scoring, used by scripts/06_tracking.py.

ByteTrack-style tracker on stored detector boxes (two-stage association: boxes at or above the
start threshold first, then lower boxes only to keep existing tracks alive), plus the rules that
match tracks to the hand labels and score them. Pure Python + numpy + scipy, no video needed.
Every function is tested in tests/test_tracking.py.

Box format everywhere: (x1, y1, x2, y2) in road-band pixels.
"""
import numpy as np

PLACES = ("left", "centre", "right")


# ---------------------------------------------------------------- geometry
def iou_matrix(a, b):
    """IoU between every box in a (n x 4) and every box in b (m x 4). Empty input -> n x m zeros."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    out = np.zeros_like(inter)
    np.divide(inter, union, out=out, where=union > 0)          # zero-area boxes give 0, not a division error
    return out


def buffered(boxes, frac):
    """Each box grown by frac of its width on the left and right and frac of its height above and below.
    Used to match a new track: a pothole close to the car jumps so far between frames that the boxes
    themselves overlap too little."""
    if frac < 0:
        raise ValueError("frac must not be negative")
    out = []
    for x1, y1, x2, y2 in boxes:
        dx, dy = frac * (x2 - x1), frac * (y2 - y1)
        out.append((x1 - dx, y1 - dy, x2 + dx, y2 + dy))
    return out


def drop_inside(dets, frac=0.7):
    """Drop a box when more than `frac` of its area lies inside a box with a higher score (the detector's
    IoU filter keeps a small box inside a big one, which then becomes a second track on one pothole).
    dets: [(box, score)]. Order of the boxes kept is unchanged."""
    if not 0 < frac <= 1:
        raise ValueError("frac must be in (0, 1]")
    keep = []
    for i, (b, s) in enumerate(dets):
        area = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        inside = False
        for j, (c, r) in enumerate(dets):
            if j == i or (r, -j) <= (s, -i):              # only a stronger box (ties: earlier box wins)
                continue
            ix = max(0.0, min(b[2], c[2]) - max(b[0], c[0]))
            iy = max(0.0, min(b[3], c[3]) - max(b[1], c[1]))
            if area > 0 and ix * iy / area > frac:
                inside = True
                break
        if not inside:
            keep.append((b, s))
    return keep


def place_of(cx, width):
    """left / centre / right third of the frame width for a box centre x (thirds as on the 06d sheets)."""
    if width <= 0:
        raise ValueError("frame width must be positive")
    k = int(cx * 3 // width)
    return PLACES[min(2, max(0, k))]


def match(cost, thresh):
    """Lowest-cost one-to-one pairs with cost <= thresh (Hungarian). Returns (pairs, free rows, free cols)."""
    from scipy.optimize import linear_sum_assignment
    n, m = cost.shape
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    big = thresh + 1e6
    c = np.where(cost <= thresh, cost, big)
    rows, cols = linear_sum_assignment(c)
    pairs = [(r, k) for r, k in zip(rows, cols) if c[r, k] <= thresh]
    used_r = {r for r, _ in pairs}
    used_c = {k for _, k in pairs}
    return pairs, [r for r in range(n) if r not in used_r], [k for k in range(m) if k not in used_c]


# ---------------------------------------------------------------- Kalman filter (x, y, aspect, height)
class Kalman:
    """Constant-velocity Kalman filter on (centre x, centre y, width/height, height), as in ByteTrack."""
    W_POS, W_VEL = 1 / 20, 1 / 160

    def __init__(self):
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, 4 + i] = 1.0
        self.H = np.eye(4, 8)

    @staticmethod
    def to_xyah(box):
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        if h <= 0:
            raise ValueError("box height must be positive")
        return np.array([x1 + w / 2, y1 + h / 2, w / h, h], float)

    @staticmethod
    def to_box(xyah):
        cx, cy, a, h = xyah[:4]
        w = a * h
        return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    def start(self, box):
        m = np.r_[self.to_xyah(box), np.zeros(4)]
        h = m[3]
        std = [2 * self.W_POS * h, 2 * self.W_POS * h, 1e-2, 2 * self.W_POS * h,
               10 * self.W_VEL * h, 10 * self.W_VEL * h, 1e-5, 10 * self.W_VEL * h]
        return m, np.diag(np.square(std))

    def predict(self, m, p):
        h = m[3]
        std = [self.W_POS * h, self.W_POS * h, 1e-2, self.W_POS * h,
               self.W_VEL * h, self.W_VEL * h, 1e-5, self.W_VEL * h]
        return self.F @ m, self.F @ p @ self.F.T + np.diag(np.square(std))

    def update(self, m, p, box):
        z = self.to_xyah(box)
        h = m[3]
        r = np.diag(np.square([self.W_POS * h, self.W_POS * h, 1e-1, self.W_POS * h]))
        s = self.H @ p @ self.H.T + r
        k = np.linalg.solve(s, (p @ self.H.T).T).T
        return m + k @ (z - self.H @ m), p - k @ s @ k.T


# ---------------------------------------------------------------- ByteTrack
class Track:
    def __init__(self, tid, box, score, frame, t, kf):
        self.id, self.kf = tid, kf
        self.mean, self.cov = kf.start(box)
        self.confirmed = False
        self.lost_since = None                      # frame number when it was last matched, if lost
        self.last_frame = frame
        self.hits = [(frame, t, tuple(box), score)]

    def box(self):
        return Kalman.to_box(self.mean)

    def predict(self):
        self.mean, self.cov = self.kf.predict(self.mean, self.cov)
        if self.mean[3] <= 1e-6:                    # keep height positive for the next update
            self.mean[3] = 1e-6

    def add(self, box, score, frame, t):
        self.mean, self.cov = self.kf.update(self.mean, self.cov, box)
        self.last_frame = frame
        self.lost_since = None
        self.hits.append((frame, t, tuple(box), score))


def bytetrack(frames, high=0.30, low=0.10, max_lost=30, match_high=0.8, match_low=0.5, match_new=0.7,
              confirm_within=1, new_buffer=0.0):
    """Run the tracker over one clip.

    frames: list of (frame_no, t, [(box, score), ...]) for EVERY frame of the clip in order (frames with
    no box included, so a track ages correctly). high: a box this strong can start or extend a track.
    low: weaker boxes down to this score can only extend an existing track (second association).
    max_lost: frames a track may go unmatched before it ends. match_*: largest 1 - IoU accepted in the
    first association, the second one, and for unconfirmed tracks. A track is kept only once it is
    matched again within confirm_within frames of its last box (confirmed); confirm_within=1 means the
    very next frame (ByteTrack default). new_buffer: how much both boxes are grown before the overlap of an
    unconfirmed track is measured (0 = plain IoU). Returns the confirmed tracks as dicts.
    """
    if not 0 <= low <= high <= 1:
        raise ValueError("need 0 <= low <= high <= 1")
    if max_lost < 0:
        raise ValueError("max_lost must not be negative")
    if confirm_within < 1:
        raise ValueError("confirm_within must be at least 1")
    kf = Kalman()
    active, lost, done, pending = [], [], [], []
    next_id = 1
    prev = None
    for k, (fno, t, dets) in enumerate(frames):
        if prev is not None and fno <= prev:
            raise ValueError(f"frame numbers must increase ({prev} then {fno})")
        prev = fno
        dets = [(tuple(map(float, b)), float(s)) for b, s in dets if s >= low and b[3] > b[1] and b[2] > b[0]]
        hi = [d for d in dets if d[1] >= high]
        lo = [d for d in dets if d[1] < high]
        confirmed = [x for x in active if x.confirmed]
        unconfirmed = [x for x in active if not x.confirmed] + pending
        pool = confirmed + lost
        for x in pool + unconfirmed:
            x.predict()

        # 1) confirmed and lost tracks against strong boxes
        cost = 1 - iou_matrix([x.box() for x in pool], [b for b, _ in hi])
        pairs, free_t, free_h = match(cost, match_high)
        for i, j in pairs:
            pool[i].add(hi[j][0], hi[j][1], fno, t)
        # 2) tracks still active (not lost) against weak boxes
        rest = [pool[i] for i in free_t if pool[i].lost_since is None]
        cost = 1 - iou_matrix([x.box() for x in rest], [b for b, _ in lo])
        pairs2, free_r, _ = match(cost, match_low)
        for i, j in pairs2:
            rest[i].add(lo[j][0], lo[j][1], fno, t)
        for i in free_r:
            rest[i].lost_since = rest[i].last_frame
        # 3) unconfirmed tracks against the strong boxes left over
        hi_left = [hi[j] for j in free_h]
        cost = 1 - iou_matrix(buffered([x.box() for x in unconfirmed], new_buffer),
                              buffered([b for b, _ in hi_left], new_buffer))
        pairs3, _, free_h2 = match(cost, match_new)
        for i, j in pairs3:
            unconfirmed[i].add(hi_left[j][0], hi_left[j][1], fno, t)
            unconfirmed[i].confirmed = True
        keep_unconf = {id(unconfirmed[i]) for i, _ in pairs3}
        # unmatched unconfirmed tracks wait up to confirm_within frames for a second box, then are dropped
        pending = [x for x in unconfirmed if id(x) not in keep_unconf and fno - x.last_frame < confirm_within]
        # 4) new tracks from strong boxes nobody took
        new = []
        for j in free_h2:
            b, s = hi_left[j]
            tr = Track(next_id, b, s, fno, t, kf)
            next_id += 1
            if k == 0:                                     # first frame of the clip: confirmed at once
                tr.confirmed = True
            new.append(tr)
        # 5) book-keeping: lost tracks that waited too long end
        everyone = confirmed + lost + [x for x in unconfirmed if id(x) in keep_unconf] + new
        active, lost = [], []
        for x in everyone:
            if x.last_frame == fno:
                active.append(x)
            elif fno - x.last_frame > max_lost:
                done.append(x)
            else:
                if x.lost_since is None:
                    x.lost_since = x.last_frame
                lost.append(x)
    done += active + lost
    out = []
    for x in sorted((x for x in done if x.confirmed), key=lambda x: x.id):
        out.append(track_row(x.id, x.hits))
    return out


def track_row(tid, hits):
    """Summary of one track from its matched boxes [(frame, t, box, score)]."""
    return dict(id=tid, t0=hits[0][1], t1=hits[-1][1], frames=len(hits),
                max_score=max(h[3] for h in hits), boxes=[h[2] for h in hits], scores=[h[3] for h in hits])


def track_places(boxes, width):
    """Every third of the frame that any of a track's boxes is centred in."""
    if not boxes:
        raise ValueError("track has no boxes")
    return {place_of((b[0] + b[2]) / 2, width) for b in boxes}


def track_place(boxes, width):
    """Most common third of the frame over a track's boxes (box centres); a tie goes to the box
    nearest the car (the lowest box edge, largest y2)."""
    if not boxes:
        raise ValueError("track has no boxes")
    votes = {}
    for b in boxes:
        p = place_of((b[0] + b[2]) / 2, width)
        votes[p] = votes.get(p, 0) + 1
    best = max(votes.values())
    tied = [p for p, v in votes.items() if v == best]
    if len(tied) == 1:
        return tied[0]
    nearest = max((b for b in boxes if place_of((b[0] + b[2]) / 2, width) in tied), key=lambda b: b[3])
    return place_of((nearest[0] + nearest[2]) / 2, width)


# ---------------------------------------------------------------- matching tracks to labels
def overlap_s(a0, a1, b0, b1, tol=0.0):
    """Seconds [a0, a1] shares with [b0 - tol, b1 + tol]; None when they do not touch at all.
    0.0 means they touch at one instant (a one-frame track inside a label still counts)."""
    if a1 < a0 or b1 < b0 or tol < 0:
        raise ValueError("bad interval or tolerance")
    lo, hi = max(a0, b0 - tol), min(a1, b1 + tol)
    return None if hi < lo else hi - lo


def assign(tracks, potholes, tol=0.25, use_place=True, place_rule="majority"):
    """Each track -> the labelled pothole it belongs to, or None.

    tracks: dicts with id, t0, t1, place. potholes: dicts with pothole_id, first_s, last_s, place, sure
    (bool). A track can belong to a pothole when its time span overlaps the label's span (widened by
    tol) and, if use_place, the place agrees: place_rule "majority" compares the track's majority third
    (tr["place"]); "any" accepts any third one of its boxes was in (tr["places"]). Several candidates: the longest overlap wins, then a sure
    pothole, then the earlier label."""
    out = {}
    for tr in tracks:
        best = None
        for p in potholes:
            if use_place:
                if place_rule == "majority" and tr["place"] != p["place"]:
                    continue
                if place_rule == "any" and p["place"] not in tr["places"]:
                    continue
                if place_rule not in ("majority", "any"):
                    raise ValueError(f"unknown place_rule {place_rule!r}")
            o = overlap_s(tr["t0"], tr["t1"], p["first_s"], p["last_s"], tol)
            if o is None:
                continue
            key = (o, 1 if p["sure"] else 0, -p["first_s"])
            if best is None or key > best[0]:
                best = (key, p["pothole_id"])
        out[tr["id"]] = None if best is None else best[1]
    return out


def ratio(a, b):
    """a / b, or None when b is 0 (never divide by zero)."""
    return None if b == 0 else a / b


def score_clip(tracks, potholes, assigned):
    """Counts for one clip. A track on an unsure pothole is neither a hit nor a false track."""
    sure = {p["pothole_id"] for p in potholes if p["sure"]}
    unsure = {p["pothole_id"] for p in potholes if not p["sure"]}
    if sure & unsure:
        raise ValueError("a pothole id is both sure and unsure")
    on = {}
    for tr in tracks:
        pid = assigned.get(tr["id"])
        if pid is not None and pid not in sure | unsure:
            raise ValueError(f"track {tr['id']} assigned to unknown pothole {pid}")
        on.setdefault(pid, []).append(tr["id"])
    caught = sorted(p for p in sure if p in on)
    tracks_on_sure = sum(len(on[p]) for p in caught)
    tracks_on_unsure = sum(len(v) for p, v in on.items() if p in unsure)
    false = len(on.get(None, []))
    n = len(tracks)
    dup = tracks_on_sure - len(caught)
    lo, hi = len(sure), len(sure) + len(unsure)
    return dict(sure=len(sure), unsure=len(unsure), tracks=n, caught_sure=len(caught),
                missed_sure=len(sure) - len(caught), recall=ratio(len(caught), len(sure)),
                false_tracks=false, tracks_on_sure=tracks_on_sure, tracks_on_unsure=tracks_on_unsure,
                duplicate_tracks=dup, duplicates_per_caught=ratio(dup, len(caught)),
                count_error=n - lo, count_error_rel=ratio(n - lo, lo),
                outside_range=0 if lo <= n <= hi else (lo - n if n < lo else n - hi))


def add_up(rows):
    """Sum the count fields of several score_clip results and recompute the ratios."""
    keys = ["sure", "unsure", "tracks", "caught_sure", "missed_sure", "false_tracks", "tracks_on_sure",
            "tracks_on_unsure", "duplicate_tracks", "count_error", "outside_range"]
    s = {k: sum(r[k] for r in rows) for k in keys}
    s["recall"] = ratio(s["caught_sure"], s["sure"])
    s["duplicates_per_caught"] = ratio(s["duplicate_tracks"], s["caught_sure"])
    s["count_error_rel"] = ratio(s["count_error"], s["sure"])
    return s


def tuning_cost(total):
    """What the low threshold is tuned to make small on T1 + T2: missed sure potholes + false tracks +
    duplicate tracks, each counted once (equal weight, [Assumed])."""
    return total["missed_sure"] + total["false_tracks"] + total["duplicate_tracks"]


def choose_low(results, uses):
    """results: {low: {clip: score_clip result}}; uses: {clip: 'tuning' | 'test' | ...}.
    Only tuning clips may be given (raises otherwise). Lowest tuning_cost wins; a tie goes to the
    higher threshold (fewer weak boxes used)."""
    if not results:
        raise ValueError("no thresholds tried")
    for low, by_clip in results.items():
        bad = [c for c in by_clip if uses.get(c) != "tuning"]
        if bad:
            raise ValueError(f"clips {bad} are not tuning clips; test clips must never be used for tuning")
        if not by_clip:
            raise ValueError(f"no clips for threshold {low}")
    cost = {low: tuning_cost(add_up(list(by_clip.values()))) for low, by_clip in results.items()}
    best = min(cost, key=lambda low: (cost[low], -low))
    return best, cost


def choose_setting(results, uses):
    """results: {setting name: {clip: score_clip result}}, in the order the settings were listed.
    Only tuning clips may be given (raises otherwise). Lowest tuning_cost wins; a tie goes to the
    setting listed first (list the simpler settings first)."""
    if not results:
        raise ValueError("no settings tried")
    for name, by_clip in results.items():
        bad = [c for c in by_clip if uses.get(c) != "tuning"]
        if bad:
            raise ValueError(f"clips {bad} are not tuning clips; test clips must never be used for tuning")
        if not by_clip:
            raise ValueError(f"no clips for setting {name}")
    cost = {name: tuning_cost(add_up(list(by_clip.values()))) for name, by_clip in results.items()}
    order = list(results)
    best = min(order, key=lambda n: (cost[n], order.index(n)))
    return best, cost


def baseline_count(frame_box_scores, high=0.30):
    """Count found by adding up per-frame detections: every box at or above `high` in every frame."""
    return sum(1 for scores in frame_box_scores for s in scores if s >= high)

import time

import numpy as np
import pandas as pd

from irat import config as C
from irat import demo as D
from irat import replay as R

CLIP_NAMES = {"T2": "Mostly dry potholes", "T1": "Mostly water-filled potholes"}
SIDE_NAMES = {"left": "Left", "centre": "Centre", "right": "Right"}
COUNTED_BGR = (9, 83, 180)
OTHER_BGR = (128, 114, 107)
SCORE_FILES = ("clips_06.csv", "tracks_06.csv", "potholes_06.csv")


def video_file(clip):
    return C.RS_DEMO_DIR / f"{clip}.mp4"


def times_file(clip):
    return C.RS_DEMO_DIR / f"{clip}_frames.csv"


def source_video():
    found = sorted(C.RS_DEMO_VIDEO_DIR.glob("*.mp4"))
    return found[0] if len(found) == 1 else None


def saved_files():
    return [C.RS_DEMO_BOXES / "frames_06e.csv", C.RS_DEMO_BOXES / "detections_06e.csv"] + [C.RS_DEMO_SCORES / f for f in SCORE_FILES]


def missing_inputs():
    clips = [f(c) for c in C.RS_DEMO_CLIPS for f in (video_file, times_file)]
    return [R.shown_path(p) for p in saved_files() + clips if not p.exists()]


def band_rows(height):
    lo, hi = int(round(height * C.RS_DEMO_BAND[0])), int(round(height * C.RS_DEMO_BAND[1]))
    if hi <= lo:
        raise ValueError(f"picture height {height} is too small for the road band")
    return lo, hi


def small_size(width, height):
    if width <= 0 or height <= 0:
        raise ValueError("picture size must be positive")
    w = C.DEMO_DISPLAY_W
    return w, int(round(height * w / width / 2)) * 2


def clip_frames(clip, frames=None):
    fr = pd.read_csv(C.RS_DEMO_BOXES / "frames_06e.csv") if frames is None else frames
    out = fr[fr["clip"] == clip].sort_values("frame").reset_index(drop=True)
    if out.empty:
        raise ValueError(f"no frames for clip {clip}")
    return out


def track_hits(tracks, frames):
    by = {f: {b for b, _ in d} for f, _, d in frames}
    order = [f for f, _, _ in frames]
    start = {t: i for i, (_, t, _) in enumerate(frames)}
    out = []
    for tr in tracks:
        i = start[tr["t0"]]
        hits = []
        for box in tr["boxes"]:
            while i < len(order) and box not in by[order[i]]:
                i += 1
            if i >= len(order):
                raise ValueError(f"track {tr['id']} has a box that is not in the saved boxes")
            hits.append((order[i], box))
            i += 1
        out.append(hits)
    return out


class Clip:
    def __init__(self, name, frames, boxes, saved_tracks, potholes):
        self.name = name
        self.frame_no = frames["frame"].to_numpy(dtype=int)
        raw = frames["t"].to_numpy(dtype=float)
        if len(raw) == 0 or (np.diff(raw) <= 0).any():
            raise ValueError("frame times must increase")
        self.t0 = float(raw[0])
        self.frame_s = raw - self.t0
        self.end_s = float(self.frame_s[-1])
        self.width, self.height = int(frames["band_w"].iloc[0]), int(frames["band_h"].iloc[0])
        self.boxes = boxes.assign(cls="pothole")
        listed = D.pothole_frames(frames, self.boxes, C.YOLO_CONF)
        tracks = D.run_tracker(listed, C.YOLO_CONF, C.DEMO_TRACK_MAX_LOST, C.DEMO_TRACK_INSIDE)
        self.tracks = self.track_rows(tracks, saved_tracks, track_hits(tracks, listed), raw)
        self.potholes = self.pothole_rows(potholes)
        self.by_frame = self.box_rows(listed, track_hits(tracks, listed))

    def track_rows(self, tracks, saved, hits, raw):
        got = [(int(t["id"]), round(t["t0"], 3), round(t["t1"], 3), int(t["frames"])) for t in tracks]
        want = [(int(r.track), round(r.t0, 3), round(r.t1, 3), int(r.frames)) for r in saved.itertuples()]
        if got != want:
            raise ValueError(f"clip {self.name}: the tracker gives {len(got)} tracks that do not equal the {len(want)} saved ones")
        at = dict(zip(self.frame_no.tolist(), self.frame_s.tolist()))
        rows = [dict(number=i + 1, counted_s=at[h[min(1, len(h) - 1)][0]], end_s=at[h[-1][0]], kind=k)
                for i, (h, k) in enumerate(zip(hits, saved["kind"]))]
        return pd.DataFrame(rows, columns=["number", "counted_s", "end_s", "kind"])

    def pothole_rows(self, potholes):
        p = potholes.sort_values(["last_s", "first_s", "pothole_id"]).reset_index(drop=True)
        return pd.DataFrame({"first_s": p["first_s"] - self.t0, "passed_s": p["last_s"] - self.t0, "side": p["place"].map(SIDE_NAMES),
                             "clear": p["sure"] == "yes", "found": p["caught"] == "yes"})

    def box_rows(self, listed, hits):
        owner = {(f, b): i + 1 for i, h in enumerate(hits) for f, b in h}
        return {f: [(owner.get((f, b), 0), *b) for b, _ in d] for f, _, d in listed if d}

    @classmethod
    def load(cls, name):
        frames = clip_frames(name)
        boxes = pd.read_csv(C.RS_DEMO_BOXES / "detections_06e.csv")
        tracks = pd.read_csv(C.RS_DEMO_SCORES / "tracks_06.csv")
        potholes = pd.read_csv(C.RS_DEMO_SCORES / "potholes_06.csv")
        return cls(name, frames, boxes[boxes["clip"] == name], tracks[tracks["clip"] == name], potholes[potholes["clip"] == name])

    def boxes_at(self, index):
        return self.by_frame.get(int(self.frame_no[index]), [])

    def state(self, t):
        t = float(min(max(t, 0.0), self.end_s))
        over = t >= self.end_s
        passed = self.potholes if over else self.potholes[self.potholes["passed_s"] <= t]
        clear = passed[passed["clear"]]
        ended = self.tracks[self.tracks["end_s"] <= t]
        return dict(t=t, done=over, passed=passed, clear=len(clear), found=int(clear["found"].sum()), counted=int((self.tracks["counted_s"] <= t).sum()),
                    false=int((ended["kind"] == "false").sum()), clear_total=int(self.potholes["clear"].sum()))


def draw(img, boxes, scale):
    import cv2
    out = img.copy()
    for number, x1, y1, x2, y2 in sorted(boxes):
        a, b = (int(round(x1 * scale)), int(round(y1 * scale))), (int(round(x2 * scale)), int(round(y2 * scale)))
        if not number:
            cv2.rectangle(out, a, b, OTHER_BGR, 1)
            continue
        cv2.rectangle(out, a, b, COUNTED_BGR, 3)
        text = str(number)
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        top = a[1] - h - 12 if a[1] - h - 12 >= 0 else b[1]
        cv2.rectangle(out, (a[0] - 1, top), (a[0] + w + 10, top + h + 12), COUNTED_BGR, -1)
        cv2.putText(out, text, (a[0] + 5, top + h + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def video_problems(reader, clip):
    out = []
    want = small_size(clip.width, clip.height)
    if (reader.w, reader.h) != want:
        out.append(f"the clip is {reader.w} x {reader.h} px, {want[0]} x {want[1]} expected")
    if reader.n != len(clip.frame_no):
        out.append(f"the clip has {reader.n} frames, the saved boxes {len(clip.frame_no)}")
    written = pd.read_csv(times_file(clip.name))["frame"].tolist()
    if written != clip.frame_no.tolist():
        out.append("the clip was cut at other frames than the saved boxes")
    return out


def play(clip, reader, speed, show_fps=C.DEMO_SHOW_FPS, refresh_s=C.DEMO_REFRESH_S, clock=time.perf_counter, sleep=time.sleep):
    if speed <= 0 or show_fps <= 0 or refresh_s <= 0:
        raise ValueError("speed, show_fps and refresh_s must be positive")
    scale = reader.w / clip.width
    start = clock()
    shown, last_k, done = -1, -1, False
    while not done:
        tick = clock()
        t = R.video_time(tick - start, speed, clip.end_s)
        idx = R.frame_index_at(clip.frame_s, t)
        done = t >= clip.end_s
        event = dict(t=t, frame=idx, image=None, state=None, done=done)
        if idx != shown:
            img = reader.read_to(idx)
            if img is not None:
                event["image"] = draw(img, clip.boxes_at(idx), scale)
            shown = idx
        k = int(t // refresh_s)
        if k != last_k or done:
            event["state"] = clip.state(t)
            last_k = k
        yield event
        if not done:
            sleep(max(0.0, 1.0 / show_fps - (clock() - tick)))


def score_rows():
    s = pd.read_csv(C.RS_DEMO_SCORES / "clips_06.csv")
    test = s[s["use"] == "test"]
    good = s[s["use"] == "test_good_road"]
    rows = [(f"Test clip {i + 1}", r.sure, r.caught_sure, r.false_tracks) for i, r in enumerate(test.itertuples())]
    rows.append(("All six test clips", test["sure"].sum(), test["caught_sure"].sum(), test["false_tracks"].sum()))
    rows += [("Good road, no potholes", r.sure, r.caught_sure, r.false_tracks) for r in good.itertuples()]
    return pd.DataFrame(rows, columns=["Clip", "Clear potholes", "Found", "False detections"])

import argparse
import csv
import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import repeats as R
from irat.label_files import FileProblem, read_table, sha256_text, write_table

SHEET_ZIP = C.PROCESSED / "roadsens4m_check" / "54" / "random_54_sheets.zip"
OUT = C.PROCESSED / "roadsens4m_check" / "62"
SEED = 62
EXPECTED = 42
STEP_S = 0.25
COLUMNS, ROWS = 2, 3
TILE_W, TILE_H, HEAD, GAP, BAR = 640, 512, 40, 4, 32
BAND_W, BAND_H = 2160, 1728
MAIN_W, SMALL_W = 960, 420
ZOOM_GROW, ZOOM_SMALLEST = 1.8, 130
AROUND = (-2, -1, 1, 2)
TIME_TOL_S = 0.002
KEY_FIELDS = ["item", "clip", "session", "track", "t0", "t1", "boxes", "max_conf", "tile_s", "box_gap_s"]
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def load_59():
    spec = importlib.util.spec_from_file_location("s59_for_62a", ROOT / "scripts" / "59_ordinary_roads.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def false_alarms():
    rows = read_table(C.RO_RESULTS / "tracks_59.csv", ["setting", "clip", "track", "t0", "t1", "frames", "kind"])
    return [r for r in rows if r["setting"] == "setting 1" and r["kind"] == "false"]


def stretches(S, wins):
    drives = set(C.RW_SESSIONS)
    frame_rows = [r for r in S.S12.read_csv(C.RO_BOXES / "frames_11.csv") if int(r["session"]) in drives]
    box_rows = [r for r in S.S12.read_csv(C.RO_BOXES / "detections_11.csv") if int(r["session"]) in drives]
    frames, boxes, widths, _ = S.S12.group_by_session(frame_rows, box_rows)
    check(set(widths.values()) == {BAND_W}, f"road band is {BAND_W} pixels wide in every drive")
    out = {}
    for w, win in wins.items():
        s = win["session"]
        out[w] = [f for f in S.S12.frame_list(frames[s], boxes.get(s, {})) if win["lo"] - 1e-9 <= f[1] < win["hi"] - 1e-9]
    return out, widths


class Sheets:
    def __init__(self, path):
        self.zip, self.saved = zipfile.ZipFile(path), {}

    def frame_times(self):
        out = {}
        for r in csv.DictReader(io.TextIOWrapper(self.zip.open("frame_times_54.csv"), encoding="utf-8")):
            out.setdefault(r["clip"], []).append((int(r["frame"]), float(r["t"])))
        return out

    def tile(self, clip, session, k):
        sheet, x, y = R.tile_place(k, COLUMNS, ROWS, TILE_W, TILE_H, HEAD, GAP)
        name = f"sheets/{clip}/{clip}_s{session:03d}_{sheet:03d}.jpg"
        if name not in self.saved:
            self.saved = {name: cv2.imdecode(np.frombuffer(self.zip.read(name), np.uint8), cv2.IMREAD_COLOR)}
        page = self.saved[name]
        if page is None or page.shape[1] != COLUMNS * TILE_W or page.shape[0] < y + TILE_H:
            raise FileProblem(f"{name} does not have the expected size")
        return page[y:y + TILE_H, x:x + TILE_W].copy()


def write_text(img, text, x, y, size=0.6):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 2, cv2.LINE_AA)


def clean(tile):
    return tile[BAR:TILE_H - 1]


def fit(img, width):
    return cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_CUBIC)


def draw_page(item, tile, box, gap, around):
    scale = TILE_W / BAND_W
    b = [box[0] * scale, box[1] * scale - BAR, box[2] * scale, box[3] * scale - BAR]
    plain = clean(tile)
    big = fit(plain, MAIN_W)
    f = MAIN_W / TILE_W
    colour = (0, 0, 255) if gap == 0 else (0, 165, 255)
    cv2.rectangle(big, (int(b[0] * f) - 3, int(b[1] * f) - 3), (int(b[2] * f) + 3, int(b[3] * f) + 3), colour, 2)
    x, y, side = R.square_round(b, plain.shape[1], plain.shape[0], ZOOM_GROW, ZOOM_SMALLEST)
    zoom = cv2.resize(plain[y:y + side, x:x + side], (big.shape[0], big.shape[0]), interpolation=cv2.INTER_CUBIC)
    top = np.hstack([big, np.full((big.shape[0], 6, 3), 90, np.uint8), zoom])
    head = np.zeros((40, top.shape[1], 3), np.uint8)
    when = "box is on this picture" if gap == 0 else f"box is from {abs(gap):.2f} s {'later: look also just ABOVE it' if gap > 0 else 'earlier: look also just BELOW it'}"
    write_text(head, f"{item}   {when}   right: the same place enlarged", 8, 27)
    small = []
    for step in AROUND:
        pic = around.get(step)
        s = fit(clean(pic), SMALL_W) if pic is not None else np.zeros_like(fit(plain, SMALL_W))
        cv2.rectangle(s, (0, 0), (120, 24), (0, 0, 0), -1)
        write_text(s, f"{step * STEP_S:+.2f} s", 6, 18, 0.5)
        small.append(s)
    strip = np.hstack(small)
    row = np.zeros((strip.shape[0], top.shape[1], 3), np.uint8)
    row[:, :min(strip.shape[1], row.shape[1])] = strip[:, :row.shape[1]]
    return np.vstack([head, top, np.full((6, top.shape[1], 3), 90, np.uint8), row])


def guide():
    words = {k: ", ".join(w for w, v in R.OBJECTS.items() if v == k) for k in ("fixed", "passing", "cannot tell")}
    return "\n".join([
        "HOW TO LABEL THE FALSE ALARMS (A01 to A42)", "",
        "Question for every picture: what is inside the box?", "",
        "Work alone and in order. Do not open key_62a.csv or labels_2.csv first.",
        "Red box: it was drawn on exactly this picture.",
        "Orange box: it comes from a moment up to 0.1 s away. The line at the top says whether the object is a little above or below the box.",
        "A thick red frame around a whole picture means nothing. Only the thin box counts.",
        "The four small pictures are the moments before and after.", "",
        "In the column object write ONE of these words:",
        f"  still there tomorrow:  {words['fixed']}", f"  gone tomorrow:         {words['passing']}", f"  cannot say:            {words['cannot tell']}", "",
        "fixed shadow = shadow of a tree, pole or building.  bricks = brick road or brick filling.  dirt or gravel = loose material or a dirt surface.",
        "other fixed = anything else that stays, such as worn road surface, grass or a tree.",
        "pothole = you think it is a real hole. It is counted as 'cannot tell'; the result of script 59 does not change.",
        "unclear = blurred, or nothing special in the box.", "",
        "same_as: if it is the same object as an EARLIER picture, write that picture's name, for example A03. Otherwise leave it empty.",
        "note: only if needed.", "",
        "Save as  CSV UTF-8 (Comma delimited)  under the name  labels_1.csv", ""])


def make_sheets():
    missing = [str(p) for p in (SHEET_ZIP, C.RW_WINDOWS, C.RO_RESULTS / "tracks_59.csv", C.RO_BOXES / "frames_11.csv", C.RO_BOXES / "detections_11.csv") if not p.exists()]
    if missing:
        raise FileProblem("Missing files:\n  " + "\n  ".join(missing))
    labels = OUT / "labels_1.csv"
    if labels.exists():
        raise FileProblem(f"{labels} already exists. The sheets are not made again, so that no label is lost.")
    S = load_59()
    wins = S.windows()
    alarms = false_alarms()
    check(len(alarms) == EXPECTED, f"{len(alarms)} false alarms in tracks_59.csv, setting 1 ({EXPECTED} expected)")
    frames, widths = stretches(S, wins)
    sheets = Sheets(SHEET_ZIP)
    times = sheets.frame_times()
    diff = [R.frame_differences(times[w], [f[:2] for f in frames[w]], TIME_TOL_S) for w in frames]
    total = {k: sum(d[k] for d in diff) for k in ("times", "inside", "edge")}
    check(total["times"] == total["inside"] == 0 and max(d["edge"] for d in diff) <= 1,
          f"sheets and boxes: {total['times']} frame times differ, {total['inside']} frames missing inside a window, {total['edge']} at a window edge (at most 1 per window allowed)")
    found, rebuilt = {}, 0
    for w in sorted({r["clip"] for r in alarms}):
        tracks = {t["id"]: t for t in S.track_stretch(frames[w], [], widths[wins[w]["session"]])[0][1]}
        for r in [r for r in alarms if r["clip"] == w]:
            t = tracks.get(int(r["track"]))
            rebuilt += t is not None and abs(t["t0"] - float(r["t0"])) <= TIME_TOL_S and abs(t["t1"] - float(r["t1"])) <= TIME_TOL_S and t["frames"] == int(r["frames"])
            found[(w, int(r["track"]))] = t
    if not check(rebuilt == len(alarms), f"{rebuilt} of {len(alarms)} tracks rebuilt with the same start, end and number of boxes as script 59"):
        raise FileProblem("The tracks do not match script 59, so no sheets were made.")
    folder = OUT / "sheets"
    folder.mkdir(parents=True, exist_ok=True)
    key = []
    for item, (w, track) in R.shuffled_names(found, SEED):
        t, session = found[(w, track)], wins[w]["session"]
        when = {f[0]: f[1] for f in frames[w]}
        tiles = R.tile_frames(times[w], wins[w]["lo"], wins[w]["hi"], STEP_S)
        k, box, gap = R.best_tile(tiles, [(f, when[f], b) for f, b in zip(t["at"], t["boxes"])])
        around = {s: sheets.tile(w, session, k + s) for s in AROUND if 0 <= k + s < len(tiles)}
        page = draw_page(item, sheets.tile(w, session, k), box, gap, around)
        if not cv2.imwrite(str(folder / f"{item}.jpg"), page, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise FileProblem(f"{folder / (item + '.jpg')} could not be written")
        key.append(dict(item=item, clip=w, session=session, track=track, t0=round(t["t0"], 3), t1=round(t["t1"], 3), boxes=t["frames"], max_conf=round(t["max_score"], 3), tile_s=round(tiles[k][2], 3), box_gap_s=gap))
    write_table(OUT / "key_62a.csv", key, KEY_FIELDS)
    write_table(OUT / "labels_blank.csv", [dict(item=r["item"]) for r in key], R.LABEL_FIELDS)
    (OUT / "HOW_TO_LABEL.txt").write_text(guide(), encoding="utf-8")
    exact, far = sum(r["box_gap_s"] == 0 for r in key), max(abs(r["box_gap_s"]) for r in key)
    check(len(list(folder.glob("A*.jpg"))) == len(alarms), f"{len(key)} pictures written")
    check(far <= STEP_S / 2 + 0.05, f"largest time between a picture and its box: {far:.3f} s")
    (OUT / "summary_62a.json").write_text(json.dumps(dict(script="62a", alarms=len(key), exact=exact, largest_gap_s=far, windows=len({r["clip"] for r in key}), drives=len({r["session"] for r in key}), seed=SEED,
                                                          tracks_sha256=sha256_text(C.RO_RESULTS / "tracks_59.csv"), problems=problems), indent=2), encoding="utf-8")
    print("\nSUMMARY (62a)  the false alarms of script 59, ready to be sorted by eye")
    print(f"false alarms {len(key)}, from {len({r['clip'] for r in key})} windows and {len({r['session'] for r in key})} drives")
    print(f"box exactly on the picture {exact}, box from a moment nearby {len(key) - exact} (at most {far:.3f} s)")
    print(f"folder: {OUT}")


def check_labels(path):
    items = [r["item"] for r in read_table(OUT / "key_62a.csv", KEY_FIELDS)]
    labels, bad = R.read_labels(read_table(path, R.LABEL_FIELDS), items, Path(path).name)
    if bad:
        raise FileProblem(f"{path} is not ready:\n  " + "\n  ".join(bad))
    check(len(labels) == len(items), f"{Path(path).name}: all {len(items)} pictures labelled")
    print("\nSUMMARY (62a check)")
    print(f"SHA-256 {sha256_text(path)}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sheets", "check"])
    ap.add_argument("file", nargs="?", default=str(OUT / "labels_1.csv"))
    a = ap.parse_args()
    try:
        make_sheets() if a.stage == "sheets" else check_labels(a.file)
    except FileProblem as e:
        sys.exit(f"STOP: {e}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

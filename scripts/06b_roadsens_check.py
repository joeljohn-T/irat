# ---------------------------------------------------------------------------
# IRAT major project | Phase 2 (tracking) | Tier 1 | script 06b
#
# WHAT IT DOES
#   Checks whether RoadSens-4M (Rajshahi, Bangladesh; figshare
#   10.6084/m9.figshare.30341143) has enough clearly visible asphalt potholes
#   for the tracking test and camera + IMU fusion.
#     labels : downloads the two label zips from figshare (about 255 MB),
#              unpacks them and the .rar files inside them (Windows tar.exe,
#              else 7-Zip) into data\processed\roadsens4m_check\unpacked,
#              lists what is inside, and counts pothole EVENTS (start to end),
#              not 0.01 s rows. Writes events.csv and sessions.csv.
#     frames : downloads one session's video from its Google Drive link and
#              saves one sheet per pothole event: frames from 2 s before the
#              labelled start to 0.5 s after the end, 4 per second, read in
#              order using each frame's stored time (no seeking). Also saves
#              align_check.jpg (speed bumps, which are easy to see) to check
#              that video time and label time line up.
#
#   LICENCE: the figshare files are CC BY 4.0 (DataCite record of
#   10.6084/m9.figshare.30341143.v3): usable in the paper with a citation of
#   the dataset and the Scientific Data article. The videos are on Google
#   Drive, outside the figshare deposit, and no licence is stated for them:
#   ask the authors before printing video frames in the paper. Do not commit
#   the downloads or the sheets (large; frames not cleared).
#
# HOW TO RUN (laptop, from D:\irat-major)
#   pip install requests pandas numpy opencv-python gdown
#   python scripts\06b_roadsens_check.py labels
#   python scripts\06b_roadsens_check.py frames                 (session with the most pothole events)
#   python scripts\06b_roadsens_check.py frames --session NAME   (another session)
#   python scripts\06b_roadsens_check.py frames --offset 1.5     (video starts 1.5 s after the labels' zero)
#
# EXPECTED
#   labels : the value counts of the label column(s), pothole and bump event
#            totals, then ALL CHECKS PASSED.
#   frames : video size and length, one sheet per pothole event in
#            data\processed\roadsens4m_check\sheets, then ALL CHECKS PASSED.
#
# PASTE BACK
#   labels : everything from "SUMMARY" to the end, and any error.
#   frames : everything from "SUMMARY" to the end, then upload align_check.jpg
#            and the sheets (the potholes are counted by eye from them).
# ---------------------------------------------------------------------------
import argparse
import csv
import io
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "roadsens4m"                 # downloads, never edited
OUT = ROOT / "data" / "processed" / "roadsens4m_check"     # made here, safe to delete

# figshare files, version 3 (sizes from the figshare API, 12 Dec 2026)
FIGSHARE = {
    "combined.zip": ("https://ndownloader.figshare.com/files/58678312", 113_710_926),
    "isolated.zip": ("https://ndownloader.figshare.com/files/58678315", 141_188_237),
}
RAW_DATA_NOTE = ("The raw data (with the camera folders) is hosted outside figshare. Link from the figshare "
                 "description: https://qucloud-my.sharepoint.com/:u:/g/personal/amitk_qu_edu_qa/"
                 "IQBVJwCi-hekR6iDmM-82WSzAS8GA45xCcF7OjYBSw2DBzI")

ROW_GAP_S = 0.05            # rows are 0.01 s apart; a gap above this starts a new event
MAX_EVENT_S = 15.0          # a labelled pothole longer than this is flagged, not dropped
BEFORE_S, AFTER_S, STEP_S = 2.0, 0.5, 0.25
MAX_TILES = 36              # long stretches get a wider step so one sheet stays readable
CROP_TOP = 0.30             # drop the top 30% of each frame (sky); the road is below
TILE_W, COLUMNS = 720, 3
ALIGN_EVENTS = 3            # bump events on the alignment sheet
LABEL_WORDS = ("annot", "label", "anomal", "class", "note", "event")
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


# ---------------- pure functions (tested in tests/test_roadsens_check.py) ----------------
def runs(times, values, word, gap=ROW_GAP_S):
    """0.01 s rows -> events. A run of rows whose label contains `word`, broken by any
    other label or by a time gap above `gap`. Returns [(start_s, end_s), ...]."""
    rows = sorted((float(t), str(v).lower()) for t, v in zip(times, values) if t == t)   # t == t drops NaN
    events, start, last = [], None, None
    for t, v in rows:
        hit = word in v
        if hit and start is not None and t - last <= gap:
            last = t
            continue
        if start is not None:
            events.append((start, last))
            start = None
        if hit:
            start = last = t
    if start is not None:
        events.append((start, last))
    return events


def pair_presses(times, texts, word):
    """Button presses -> events. If the texts say start/end, use them; otherwise the
    presses alternate start, end, start, end. Returns [(start, end, note)], note '' if fine."""
    rows = sorted((float(t), str(s).lower()) for t, s in zip(times, texts) if word in str(s).lower())
    out = []
    if any("start" in s or "end" in s for _, s in rows):
        opened = None
        for t, s in rows:
            if "start" in s:
                if opened is not None:
                    out.append((opened, opened, "start without end"))
                opened = t
            elif "end" in s:
                if opened is None:
                    out.append((t, t, "end without start"))
                else:
                    out.append((opened, t, ""))
                    opened = None
        if opened is not None:
            out.append((opened, opened, "start without end"))
    else:
        for i in range(0, len(rows) - 1, 2):
            out.append((rows[i][0], rows[i + 1][0], ""))
        if len(rows) % 2:
            out.append((rows[-1][0], rows[-1][0], "odd number of presses"))
    return [(a, b, n or ("longer than %.0f s" % MAX_EVENT_S if b - a > MAX_EVENT_S else "")) for a, b, n in out]


def parse_links(text):
    """Video_Links.txt -> [(session_id, url, duration_text)]. Any separator; the URL is found by pattern."""
    out = []
    for line in text.splitlines():
        m = re.search(r"https?://[^\s,;|\"']+", line)
        if not m:
            continue
        url = m.group(0).rstrip(",;\"')")
        rest = [p.strip(" \"'") for p in re.split(r"[,\t;|]", line.replace(m.group(0), " ")) if p.strip(" \"'")]
        if rest and rest[0].lower().startswith("session_id"):
            continue
        out.append((rest[0] if rest else "", url, rest[1] if len(rest) > 1 else ""))
    return out


def press_rows(times, texts, durations):
    """The real button presses: rows with a press duration. annotation_text is carried
    forward on every row from a start press to its end press, so labelled rows are not presses."""
    keep = [(t, x) for t, x, d in zip(times, texts, durations) if d == d and str(d).strip() not in ("", "nan")]
    return [t for t, _ in keep], [x for _, x in keep]


def drive_id(url):
    """Google Drive share link -> file id ('' if none). Works for /file/d/ID/..., ?id=ID and open?id=ID."""
    m = re.search(r"/file/d/([\w-]{10,})", url) or re.search(r"[?&]id=([\w-]{10,})", url)
    return m.group(1) if m else ""


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def sample_times(start, end, before=BEFORE_S, after=AFTER_S, step=STEP_S, max_n=MAX_TILES):
    """Sensor times to look at for one event, never below 0, at most max_n of them
    (a long labelled stretch gets a wider step instead of a huge sheet)."""
    if step <= 0 or max_n < 2:
        raise ValueError("step must be above 0 and max_n at least 2")
    t = max(0.0, start - before)
    step = max(step, (end + after - t) / (max_n - 1))
    out = []
    while t <= end + after + 1e-9:
        out.append(round(t, 3))
        t += step
    return out


# ---------------- downloads ----------------
def download(url, path, size):
    import requests
    if path.exists() and path.stat().st_size == size:
        print(f"already downloaded: {path.name}")
        return
    print(f"downloading {path.name} ({size / 1e6:.0f} MB) ...")
    tmp = path.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(path)


# ---------------- unpacking (the figshare zips hold .rar files) ----------------
class DirArchive:
    """A folder that answers namelist / open / read like zipfile.ZipFile."""
    def __init__(self, root):
        self.root = Path(root)

    def namelist(self):
        return [p.relative_to(self.root).as_posix() for p in sorted(self.root.rglob("*"))
                if p.is_file() and p.name != UNPACKED_MARK]

    def open(self, name):
        return open(self.root / name, "rb")

    def read(self, name):
        return (self.root / name).read_bytes()


UNPACKED_MARK = ".unpacked"


def is_first_rar(path):
    """True for x.rar and x.part1.rar (or part01); False for later volumes, which unpack with part 1."""
    m = re.search(r"\.part(\d+)\.rar$", path.name, re.I)
    return path.suffix.lower() == ".rar" and (m is None or int(m.group(1)) == 1)


def rar_tools():
    """Commands that can unpack .rar, best first. Windows 10/11 tar.exe (bsdtar) reads RAR and RAR5."""
    cands = []
    if os.environ.get("SystemRoot"):
        cands.append([str(Path(os.environ["SystemRoot"]) / "System32" / "tar.exe"), "-xf", "{rar}", "-C", "{dest}"])
    for exe in (shutil.which("7z"), r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"):
        if exe:
            cands.append([exe, "x", "-y", "-o{dest}", "{rar}"])
    for exe in (shutil.which("unrar"), shutil.which("bsdtar")):
        if exe:
            cands.append([exe, "x", "-o+", "{rar}", "{dest}" + os.sep] if "unrar" in exe.lower()
                         else [exe, "-xf", "{rar}", "-C", "{dest}"])
    return [c for c in cands if Path(c[0]).is_file()]


def extract_rar(rar, dest):
    dest.mkdir(parents=True, exist_ok=True)
    tried = []
    for cmd in rar_tools():
        cmd = [part.replace("{rar}", str(rar)).replace("{dest}", str(dest)) for part in cmd]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        except OSError as e:
            tried.append(f"{Path(cmd[0]).name}: {e}")
            continue
        if res.returncode == 0 and any(p.is_file() for p in dest.rglob("*")):
            return Path(cmd[0]).name
        tried.append(f"{Path(cmd[0]).name}: {(res.stderr or res.stdout).strip()[:150]}")
    raise RuntimeError(f"could not unpack {rar.name}; " +
                       ("tried " + " | ".join(tried) if tried else "no tool found (install 7-Zip)"))


def unpack(zpath, dest, extract=extract_rar):
    """Zip -> folder, with every .rar inside unpacked into a folder of the same name
    (rars inside rars too). Done once; a marker file skips it next time."""
    mark = dest / UNPACKED_MARK
    if not mark.exists():
        if dest.exists():
            shutil.rmtree(dest)                     # half-finished earlier attempt
        with zipfile.ZipFile(zpath) as z:
            z.extractall(dest)
        seen = set()
        while True:
            rars = [p for p in sorted(dest.rglob("*")) if p.is_file() and is_first_rar(p) and p not in seen]
            if not rars:
                break
            for p in rars:
                seen.add(p)
                out = p.parent / re.sub(r"(\.part\d+)?\.rar$", "", p.name, flags=re.I)
                tool = extract(p, out)
                print(f"   unpacked {p.relative_to(dest).as_posix()} with {tool}")
        mark.write_text("ok")
    return DirArchive(dest)


# ---------------- stage 1: labels ----------------
def session_key(member, siblings):
    """Generic file name (Combined.csv) -> its folder; otherwise the file name."""
    p = Path(member)
    generic = siblings > 1 and not re.search(r"combined|annotation", p.stem, re.I)
    return p.stem if generic else (p.parent.name or p.stem)


def read_csv_member(z, name, **kw):
    import pandas as pd
    with z.open(name) as f:
        return pd.read_csv(io.TextIOWrapper(f, encoding="utf-8", errors="replace"), low_memory=False, **kw)


def stage_labels():
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    zips = {}
    for name, (url, size) in FIGSHARE.items():
        path = RAW / name
        try:
            download(url, path, size)
        except Exception as e:
            check(False, f"{name} did not download: {type(e).__name__}: {str(e)[:200]}")
            continue
        if check(path.stat().st_size == size, f"{name}: {path.stat().st_size:,} bytes (figshare {size:,})"):
            dest = OUT / "unpacked" / path.stem
            print(f"unpacking {name} to {dest} (free disk {shutil.disk_usage(OUT).free / 1e9:.0f} GB) ...")
            try:
                zips[name] = unpack(path, dest)
            except Exception as e:
                check(False, f"{name} did not unpack: {type(e).__name__}: {str(e)[:300]}")
    if not zips:
        sys.exit("Nothing downloaded or unpacked. Paste the lines above.")

    print("\nWHAT IS INSIDE (folder -> files, 2 levels)")
    members = {}
    for zname, z in zips.items():
        names = [n for n in z.namelist() if not n.endswith("/")]
        members[zname] = names
        tree = {}
        for n in names:
            key = "/".join(n.split("/")[:2])
            tree[key] = tree.get(key, 0) + 1
        print(f"{zname}: {len(names)} files")
        for k in sorted(tree)[:25]:
            print(f"   {k}  ({tree[k]} files)")
        if len(tree) > 25:
            print(f"   ... and {len(tree) - 25} more folders")
        exts = {}
        for n in names:
            exts[Path(n).suffix.lower()] = exts.get(Path(n).suffix.lower(), 0) + 1
        print("   file types:", exts)

    # --- label sources
    print("\nLABEL COLUMNS")
    import pandas as pd
    runs_by_session, presses_by_session, examples = {}, {}, {}
    links = []
    for zname, z in zips.items():
        csvs = [n for n in members[zname] if n.lower().endswith(".csv")]
        per_folder = {}
        for n in csvs:
            per_folder[str(Path(n).parent)] = per_folder.get(str(Path(n).parent), 0) + 1
        for n in csvs:
            try:
                head = read_csv_member(z, n, nrows=3)
            except Exception:
                continue
            cols = list(head.columns)
            tcol = next((c for c in cols if c.lower() == "seconds_elapsed"), None)
            pcol = next((c for c in cols if "press_duration" in c.lower()), None)
            lcols = [c for c in cols if any(w in c.lower() for w in LABEL_WORDS) and c not in (tcol, pcol)]
            if not tcol or not lcols:
                continue
            key = (zname, session_key(n, per_folder[str(Path(n).parent)]))
            df = read_csv_member(z, n, usecols=[tcol] + lcols + ([pcol] if pcol else []))
            tl = next((c for c in lcols if c.lower() == "annotation_text"), None)
            if pcol and tl:                          # presses = rows with a press duration (cross-check)
                pt, px = press_rows(df[tcol].tolist(), df[tl].astype(str).tolist(), df[pcol].tolist())
                presses_by_session[key] = (pt, px)
                examples.setdefault(f"{zname} presses: {tl}", pd.Series(px, dtype=str).value_counts().head(15))
            for lc in lcols:
                vals = df[lc].astype(str)
                if not vals.str.contains("pothole|bump", case=False).any():
                    continue
                examples.setdefault(f"{zname} rows: {lc}", vals.value_counts().head(15))
                runs_by_session.setdefault(key, (df[tcol].tolist(), vals.tolist(), n))
                break
        links += [(zname, n, *row) for n in members[zname]
                  if re.search(r"video.?link", n, re.I) and n.lower().endswith(".txt")
                  for row in parse_links(z.read(n).decode("utf-8", "replace"))]
    for k, v in examples.items():
        print(f"\n{k} (most common values):")
        print(v.to_string())

    check(bool(runs_by_session) or bool(presses_by_session), "found a label column with pothole or bump labels")
    if not runs_by_session and not presses_by_session:
        print("\nNo label column found. The list above shows what is inside; paste it back.")
        finish("labels")
        return

    # --- events. Rows (the authors' own start/end pairing) first, presses as a cross-check.
    events, sessions = [], {}
    keys = sorted(set(runs_by_session) | set(presses_by_session))
    use_zip = "combined.zip" if any(k[0] == "combined.zip" for k in keys) else keys[0][0]
    for key in [k for k in keys if k[0] == use_zip]:
        zname, sess = key
        for kind in ("pothole", "bump"):
            if key in runs_by_session:
                t, v, member = runs_by_session[key]
                evs, src = [(a, b, "") for a, b in runs(t, v, kind)], "rows"
            else:
                t, v = presses_by_session[key]
                evs, src, member = pair_presses(t, v, kind), "presses", ""
            for i, (a, b, note) in enumerate(evs, 1):
                events.append(dict(session=sess, kind=kind, event=i, start_s=round(a, 3), end_s=round(b, 3),
                                   duration_s=round(b - a, 3), source=src, note=note))
            s = sessions.setdefault(sess, dict(session=sess, file=member, pothole_events=0, bump_events=0,
                                               press_check="", video_url="", video_duration=""))
            s[f"{kind}_events"] = len(evs)
        if key in runs_by_session and key in presses_by_session:     # same session, both sources
            t, v = presses_by_session[key]
            n_press = len(pair_presses(t, v, "pothole"))
            sessions[sess]["press_check"] = "same" if n_press == sessions[sess]["pothole_events"] else f"presses {n_press}"

    for zname, member, sid, url, dur in links:
        match = [s for s in sessions if norm(s) == norm(sid)] or \
                [s for s in sessions if norm(sid) and (norm(sid) in norm(s) or norm(s) in norm(sid))]
        if len(match) == 1:
            sessions[match[0]].update(video_url=url, video_duration=dur)

    write_csv(OUT / "events.csv", events)
    write_csv(OUT / "sessions.csv", sorted(sessions.values(), key=lambda s: s["session"]))

    pot = [e for e in events if e["kind"] == "pothole"]
    bad = [e for e in pot if e["note"]]
    with_links = sum(1 for s in sessions.values() if s["video_url"])
    print("\n\nSUMMARY (labels)  [data CC BY 4.0; video frames not cleared for print]")
    print(f"label source: {use_zip}, {('rows (0.01 s labels joined into events)' if any(e['source'] == 'rows' for e in pot) else 'button presses')}")
    print(f"sessions {len(sessions)}   with pothole events {sum(1 for s in sessions.values() if s['pothole_events'])}")
    print(f"pothole events {len(pot)}   bump events {sum(1 for e in events if e['kind'] == 'bump')}")
    if pot:
        d = sorted(e["duration_s"] for e in pot)
        print(f"pothole event length s: shortest {d[0]:.2f}, median {d[len(d) // 2]:.2f}, longest {d[-1]:.2f}, "
              f"total {sum(d):.0f}")
        print(f"pothole events longer than {MAX_EVENT_S:.0f} s (a stretch of road, not one pothole): "
              f"{sum(1 for x in d if x > MAX_EVENT_S)}")
    top = sorted(sessions.values(), key=lambda s: (-s["pothole_events"], s["session"]))[:10]
    print("sessions with the most pothole events: " + ", ".join(f"{s['session']} ({s['pothole_events']})" for s in top))
    disagree = [s["session"] for s in sessions.values() if s["press_check"].startswith("presses")]
    print(f"rows vs button presses disagree in {len(disagree)} sessions" + (f": {disagree[:10]}" if disagree else ""))
    check(len(pot) > 0, f"{len(pot)} pothole events found")
    check(len(bad) == 0, f"{len(bad)} pothole events with a pairing note (see events.csv)")
    print(f"video links found: {len(links)}, matched to {with_links} sessions")
    if not links:
        print("No Video_Links.txt in the figshare zips. " + RAW_DATA_NOTE)
        print("Open it in a browser, find the camera folder of the session above with the most pothole events, "
              "save its Video_Links.txt to data\\raw\\roadsens4m\\Video_Links.txt, then run the frames stage.")
    finish("labels")


# ---------------- stage 2: frames ----------------
def video_url_for(session):
    import pandas as pd
    s = pd.read_csv(OUT / "sessions.csv", dtype=str).fillna("")
    row = s[s.session == session]
    if len(row) and row.iloc[0].video_url:
        return row.iloc[0].video_url, row.iloc[0].video_duration
    manual = RAW / "Video_Links.txt"                       # saved by hand from the raw data, if needed
    if manual.exists():
        rows = parse_links(manual.read_text(encoding="utf-8", errors="replace"))
        hit = [r for r in rows if norm(r[0]) == norm(session)] or (rows if len(rows) == 1 else [])
        if hit:
            return hit[0][1], hit[0][2]
    return "", ""


def get_video(url, folder):
    import gdown
    folder.mkdir(parents=True, exist_ok=True)
    have = [p for p in folder.iterdir() if p.suffix.lower() in (".mp4", ".mov", ".mkv", ".avi")]
    if have:
        print(f"already downloaded: {have[0].name}")
        return have[0]
    if "/folders/" in url:
        gdown.download_folder(url, output=str(folder), quiet=False)
    else:
        fid = drive_id(url)
        if not fid:
            raise RuntimeError(f"no Google Drive file id in {url}")
        gdown.download(f"https://drive.google.com/uc?id={fid}", os.path.join(str(folder), ""), quiet=False)
    have = [p for p in folder.rglob("*") if p.suffix.lower() in (".mp4", ".mov", ".mkv", ".avi")]
    return max(have, key=lambda p: p.stat().st_size) if have else None


def shrink(frame):
    """Crop the sky off and resize to one sheet tile at once, so a 4K frame (25 MB) is
    kept as about 0.6 MB. Keeping hundreds of full 4K frames ran a laptop out of memory."""
    import cv2
    h, w = frame.shape[:2]
    crop = frame[int(h * CROP_TOP):, :]
    th = max(1, round(crop.shape[0] * TILE_W / max(1, crop.shape[1])))
    return cv2.resize(crop, (TILE_W, th), interpolation=cv2.INTER_AREA)


def grab_frames(path, wanted, keep=shrink):
    """Read the video in order and keep, for each wanted time, the first frame at or after it
    (passed through `keep`, which shrinks it). Frame times are the stored ones
    (CAP_PROP_POS_MSEC), never frame number / fps."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open the video")
    targets, got, last_t, n = sorted(set(wanted)), {}, -1.0, 0
    i = 0
    while i < len(targets):
        if not cap.grab():
            break
        n += 1
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if t < last_t:
            raise RuntimeError(f"frame times go backwards at frame {n}")
        last_t = t
        if t + 1e-6 >= targets[i]:
            ok, frame = cap.retrieve()
            if ok:
                frame = keep(frame)
            while i < len(targets) and targets[i] <= t + 1e-6:
                if ok:
                    got[targets[i]] = (t, frame)
                i += 1
    cap.release()
    return got, n, last_t


def make_sheet(tiles, title, path):
    import cv2
    import numpy as np
    if not tiles:
        return False
    imgs = []
    for label, frame in tiles:                 # frames arrive already shrunk (see shrink)
        crop = frame.copy()                    # one frame can serve two times: never draw on the shared one
        if crop.shape[1] != TILE_W:
            crop = shrink(crop)
        cv2.rectangle(crop, (0, 0), (TILE_W, 34), (0, 0, 0), -1)
        cv2.putText(crop, label, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        imgs.append(crop)
    th = imgs[0].shape[0]
    imgs = [cv2.resize(i, (TILE_W, th)) if i.shape[0] != th else i for i in imgs]
    while len(imgs) % COLUMNS:
        imgs.append(np.zeros_like(imgs[0]))
    rows = [np.hstack(imgs[r:r + COLUMNS]) for r in range(0, len(imgs), COLUMNS)]
    head = np.zeros((44, rows[0].shape[1], 3), np.uint8)
    cv2.putText(head, title, (8, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([head] + rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return True


def stage_frames(session, offset):
    import pandas as pd
    if not (OUT / "events.csv").exists():
        sys.exit("Run the labels stage first.")
    ev = pd.read_csv(OUT / "events.csv", dtype={"session": str})
    pot_all = ev[ev.kind == "pothole"]
    if not session:
        counts = pot_all.groupby("session").size().sort_values(ascending=False, kind="stable")
        session = counts.index[0]
        print(f"session with the most pothole events: {session} ({counts.iloc[0]})")
    pot = ev[(ev.session == session) & (ev.kind == "pothole")].sort_values("start_s")
    bumps = ev[(ev.session == session) & (ev.kind == "bump")].sort_values("start_s").head(ALIGN_EVENTS)
    check(len(pot) > 0, f"session {session}: {len(pot)} pothole events")

    url, dur = video_url_for(session)
    if not check(bool(url), f"video link for {session}: {url or 'none'}"):
        print(RAW_DATA_NOTE)
        finish("frames")
        return
    try:
        video = get_video(url, RAW / "video" / re.sub(r"[^\w.-]", "_", session))
    except Exception as e:
        video = None
        print(f"{type(e).__name__}: {str(e)[:300]}")
    if not check(video is not None, "the video downloads"):
        finish("frames")
        return
    import cv2
    cap = cv2.VideoCapture(str(video))
    fps, nframes = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    print(f"video {video.name}: {video.stat().st_size / 1e6:.0f} MB, {w:.0f} x {h:.0f}, header {fps:.2f} fps, "
          f"{nframes:.0f} frames (link says duration {dur or '?'})")
    check(fps > 0 and nframes > 0, "OpenCV reads the video header")

    wanted, plan = [], []
    for kind, table in (("pothole", pot), ("bump", bumps)):
        for r in table.itertuples():
            ts = [round(t - offset, 3) for t in sample_times(r.start_s, r.end_s)]
            ts = [t for t in ts if t >= 0]
            plan.append((kind, r, ts))
            wanted += ts
    print(f"reading the video in order up to {max(wanted):.1f} s (4K is slow: several minutes) ...")
    t0 = time.time()
    got, n_read, last_t = grab_frames(video, wanted)
    print(f"read {n_read} frames in {time.time() - t0:.0f} s; last frame time {last_t:.2f} s")

    sheets = OUT / "sheets" / re.sub(r"[^\w.-]", "_", session)
    sheets.mkdir(parents=True, exist_ok=True)
    table, align = [], []
    for kind, r, ts in plan:
        tiles = [(f"{kind[0].upper()}{r.event} v{got[t][0]:.2f}s ({t + offset - r.start_s:+.2f})", got[t][1])
                 for t in ts if t in got]
        if kind == "bump":
            align += tiles
            continue
        name = f"pothole_{r.event:03d}.jpg"
        made = make_sheet(tiles, f"{session} pothole {r.event}: label {r.start_s:.2f}-{r.end_s:.2f} s, "
                                 f"offset {offset:+.2f} s, (+x) = seconds after labelled start", sheets / name)
        table.append(dict(session=session, event=r.event, label_start_s=r.start_s, label_end_s=r.end_s,
                          video_start_s=round(r.start_s - offset, 2), frames=len(tiles),
                          sheet=name if made else "", sure_or_unsure="", video_time_s="", place_in_frame=""))
    make_sheet(align, f"ALIGNMENT: speed bumps, {session}, offset {offset:+.2f} s. The bump should be "
                      f"close at (+0.00)", sheets / "align_check.jpg")
    write_csv(sheets / "pothole_table.csv", table)

    missing = sum(1 for _, _, ts in plan for t in ts if t not in got)
    print("\n\nSUMMARY (frames)  [data CC BY 4.0; video frames not cleared for print]")
    print(f"session {session}: {len(pot)} pothole events, sheets in {sheets}")
    print(f"video time = label time - {offset:.2f} s")
    check(missing == 0, f"{missing} wanted frames missing (beyond the end of the video?)")
    check(sum(1 for t in table if t["sheet"]) == len(pot), f"{sum(1 for t in table if t['sheet'])} of {len(pot)} sheets made")
    check(len(align) > 0, f"align_check.jpg has {len(align)} frames from {len(bumps)} bump events")
    finish("frames")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        if not rows:
            f.write("")
            return
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def finish(stage):
    print("\nPROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else f"CHECKS FAILED ({stage})")


def main():
    ap = argparse.ArgumentParser(description="RoadSens-4M pothole check")
    ap.add_argument("stage", choices=["labels", "frames"])
    ap.add_argument("--session", default="")
    ap.add_argument("--offset", type=float, default=0.0, help="seconds from the labels' zero to the video's start")
    a = ap.parse_args()
    stage_labels() if a.stage == "labels" else stage_frames(a.session, a.offset)


if __name__ == "__main__":
    main()

import argparse
import importlib.util
import io
import json
import re
import shutil
import struct
import sys
import time
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat.label_files import FileProblem, number, read_table, write_table

spec = importlib.util.spec_from_file_location("rw54", ROOT / "scripts" / "kaggle" / "54_random_windows.py")
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)

CHUNK = 1 << 20
TAIL = 1 << 20
TRIES = 6
WAIT_S = 3.0
TIMEOUT = (30, 120)
PROGRESS_MB = 50
LIST_FIELDS = ["session", "name", "size", "compressed", "method", "crc32", "offset", "video", "copies"]
LABEL_FIELDS = ["session", "pothole_id", "first_s", "last_s", "place", "water", "sure", "note"]
AGAIN = "Run the same command again in a few minutes: SharePoint often refuses for a short time, and finished parts are kept."
LINK_HELP = ("Only if it still fails after three runs: open the page of the dataset, https://doi.org/10.6084/m9.figshare.30341143 , copy the raw data link (SharePoint) "
             "from its description, check in a browser that it opens without a sign-in, and run with  --url \"THE LINK\" .")
VIEWED = "viewed"
problems = []


class LinkError(RuntimeError):
    pass


class BadFile(RuntimeError):
    pass


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def link_forms(url):
    m = re.match(r"^(https?://[^/]+\.sharepoint\.com)/:\w:/\w/(personal|sites)/([^/]+)/([\w-]+)(?:\?.*)?$", url)
    if not m:
        return [url]
    host, kind, owner, token = m.groups()
    base = url.split("?")[0]
    code = re.search(r"[?&]e=([\w-]+)", url)
    e = f"e={code.group(1)}" if code else ""
    return [f"{base}?" + "&".join(x for x in (e, "download=1") if x), f"{host}/{kind}/{owner}/_layouts/15/download.aspx?share={token}" + (f"&{e}" if e else ""), base + (f"?{e}" if e else "")]


def content_range(text):
    m = re.fullmatch(r"\s*bytes\s+(\d+)-(\d+)/(\d+)\s*", text or "")
    return tuple(int(x) for x in m.groups()) if m else None


def why_not_bytes(status, headers, start, end):
    kind = headers.get("Content-Type", "").lower()
    if "text/html" in kind:
        return f"a web page came back instead of the zip (HTTP {status}); the server refused for now, or the link wants a sign-in"
    if status == 200:
        return "the server sent the whole file and ignored the range request"
    if status != 206:
        return f"HTTP {status}"
    got = content_range(headers.get("Content-Range"))
    if got is None or got[:2] != (start, end):
        return f"wrong range came back: {headers.get('Content-Range')}"
    return ""


class RemoteZip:
    def __init__(self, url, tries=TRIES, wait=WAIT_S):
        import requests
        self.requests = requests
        self.web = requests.Session()
        self.link, self.tries, self.wait = url, tries, wait
        self.url, self.size = None, None
        self.connect()

    def ask(self, url, start, end):
        return self.web.get(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}, stream=True, timeout=TIMEOUT, allow_redirects=True)

    def pause(self, turn, reply=None):
        after = reply.headers.get("Retry-After", "") if reply is not None else ""
        time.sleep(min(120.0, float(after)) if after.isdigit() else self.wait * (turn + 1))

    def connect(self):
        reasons = []
        for form in link_forms(self.link):
            for turn in range(min(3, self.tries)):
                try:
                    with self.ask(form, 0, 3) as r:
                        why = why_not_bytes(r.status_code, r.headers, 0, 3)
                        if r.status_code in (401, 403, 429, 500, 502, 503, 504) or "text/html" in r.headers.get("Content-Type", "").lower():
                            self.pause(turn, r)
                            continue
                        first = next(r.iter_content(4), b"") if not why else b""
                        if not why and first != b"PK\x03\x04":
                            why = "the file does not start like a zip"
                        if not why:
                            self.url, self.size = r.url, content_range(r.headers["Content-Range"])[2]
                            return
                except self.requests.RequestException as e:
                    why = type(e).__name__
                    self.pause(turn)
                    continue
                break
            reasons.append(f"{form.split('?')[0][:60]}...: {why}")
        raise LinkError("The zip could not be opened.\n  " + "\n  ".join(reasons) + "\n" + AGAIN + "\n" + LINK_HELP)

    def pieces(self, start, end):
        with self.ask(self.url, start, end) as r:
            why = why_not_bytes(r.status_code, r.headers, start, end)
            if why:
                if r.status_code in (429, 503):
                    self.pause(1, r)
                raise LinkError(why)
            yield from r.iter_content(CHUNK)

    def stream(self, start, end, take):
        done, idle = 0, 0
        while start + done <= end:
            before = done
            try:
                for block in self.pieces(start + done, end):
                    take(block)
                    done += len(block)
            except (LinkError, self.requests.RequestException) as e:
                print(f"  connection broke after {done / 1e6:.1f} MB ({str(e)[:100]}), trying again ...")
            idle = 0 if done > before else idle + 1
            if idle >= self.tries:
                raise LinkError(f"no data after {idle} tries. {AGAIN}")
            if start + done <= end:
                self.pause(idle)
                self.connect()

    def read(self, start, n):
        buf = bytearray()
        self.stream(start, min(self.size, start + n) - 1, buf.extend)
        return bytes(buf)


class TailFile(io.RawIOBase):
    def __init__(self, remote, tail=TAIL):
        self.remote, self.at = remote, 0
        self.first = max(0, remote.size - tail)
        self.end_bytes = remote.read(self.first, tail)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = max(0, offset + {0: 0, 1: self.at, 2: self.remote.size}[whence])
        return self.at

    def read(self, n=-1):
        n = self.remote.size - self.at if n is None or n < 0 else min(n, self.remote.size - self.at)
        if n <= 0:
            return b""
        if self.at >= self.first:
            out = self.end_bytes[self.at - self.first:self.at - self.first + n]
        else:
            out = self.remote.read(self.at, n)
        self.at += len(out)
        return out


def session_of(name):
    m = re.search(r"(?:^|/)(\d+)/camera/", name, re.I) or re.search(r"(?:^|/)(\d+)/", name)
    return int(m.group(1)) if m else None


def is_video(name):
    return re.search(r"(?:^|/)\d+/camera/[^/]+\.mp4$", name, re.I) is not None


def zip_rows(remote):
    with zipfile.ZipFile(TailFile(remote)) as z:
        infos = z.infolist()
    same = {}
    for i in infos:
        same[(i.CRC, i.file_size)] = same.get((i.CRC, i.file_size), 0) + 1
    rows = []
    for i in infos:
        name = i.filename.replace("\\", "/")
        rows.append(dict(session=session_of(name), name=name, size=i.file_size, compressed=i.compress_size, method=i.compress_type, crc32=f"{i.CRC:08x}", offset=i.header_offset,
                         video=int(is_video(name)), copies=same[(i.CRC, i.file_size)] if i.file_size else 0, locked=i.flag_bits & 1))
    return rows


def videos_by_session(rows):
    out = {}
    for r in rows:
        if r["video"]:
            out.setdefault(r["session"], []).append(r)
    return out


def compare_group(videos, group):
    keys = {s: sorted((r["crc32"], r["size"]) for r in videos.get(s, [])) for s in group}
    gone = [s for s in group if not keys[s]]
    have = [s for s in group if keys[s]]
    text = f"no mp4 for {gone}; " if gone else ""
    if len(have) < 2:
        return text + "nothing to compare"
    if all(keys[s] == keys[have[0]] for s in have):
        return text + f"mp4 of {have} identical (same CRC-32 and size)"
    pairs = [(a, b) for i, a in enumerate(have) for b in have[i + 1:] if keys[a] == keys[b]]
    return text + (f"identical pairs {pairs}, the rest different files" if pairs else f"mp4 of {have} are different files")


def same_videos(rows):
    groups = {}
    for r in rows:
        if r["video"] and r["size"]:
            groups.setdefault((r["crc32"], r["size"]), []).append(r["session"])
    return sorted(sorted(g) for g in groups.values() if len(g) > 1)


def data_start(header, offset):
    if len(header) != 30 or header[:4] != b"PK\x03\x04":
        raise BadFile("the zip changed: no file header at the saved place. Run the list stage again.")
    name_len, extra_len = struct.unpack("<HH", header[26:30])
    return offset + 30 + name_len + extra_len


def file_crc(path):
    crc = 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            crc = zlib.crc32(block, crc)
    return f"{crc:08x}"


def inflate(part, target):
    crc, size = 0, 0
    tool = zlib.decompressobj(-15)
    with open(part, "rb") as f, open(target, "wb") as g:
        block = f.read(CHUNK)
        while block and not tool.eof:
            out = tool.decompress(block, 4 * CHUNK)
            crc, size = zlib.crc32(out, crc), size + len(out)
            g.write(out)
            block = tool.unconsumed_tail or f.read(CHUNK)
        out = tool.flush()
        crc, size = zlib.crc32(out, crc), size + len(out)
        g.write(out)
    if not tool.eof:
        raise BadFile("the packed data ends too early")
    return f"{crc:08x}", size


def fetch(remote, row, folder):
    if row["method"] not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) or row.get("locked"):
        raise BadFile(f"{row['name']}: packing method {row['method']} or a password, cannot unpack")
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / re.sub(r"[^\w.-]", "_", row["name"].split("/")[-1])
    if final.exists() and final.stat().st_size == row["size"] and file_crc(final) == row["crc32"]:
        return final, "already there"
    part = final.with_name(final.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > row["compressed"]:
        part.unlink()
        have = 0
    need = row["compressed"] - have + (row["size"] if row["method"] == zipfile.ZIP_DEFLATED else 0)
    free = shutil.disk_usage(folder).free
    if free < need + (1 << 28):
        raise BadFile(f"{need / 1e9:.2f} GB needed, {free / 1e9:.2f} GB free on this disk")
    first = data_start(remote.read(row["offset"], 30), row["offset"])
    if have:
        print(f"  going on from {have / 1e6:.0f} MB")
    if have < row["compressed"]:
        state = dict(done=have, said=have, t=time.time())
        with open(part, "ab") as f:
            def take(block):
                f.write(block)
                state["done"] += len(block)
                if state["done"] - state["said"] >= PROGRESS_MB * 1e6:
                    state["said"] = state["done"]
                    f.flush()
                    print(f"  {state['done'] / 1e6:.0f} of {row['compressed'] / 1e6:.0f} MB, {(state['done'] - have) / 1e6 / max(0.1, time.time() - state['t']):.1f} MB/s")
            remote.stream(first + have, first + row["compressed"] - 1, take)
    temp = final.with_name(final.name + ".tmp.part")
    if row["method"] == zipfile.ZIP_STORED:
        crc, size = file_crc(part), part.stat().st_size
        temp = part
    else:
        try:
            crc, size = inflate(part, temp)
        except (zlib.error, BadFile) as e:
            crc, size = str(e), -1
    if (crc, size) != (row["crc32"], row["size"]):
        temp.unlink(missing_ok=True)
        part.unlink(missing_ok=True)
        raise BadFile(f"{final.name}: size {size} and CRC-32 {crc}, expected {row['size']} and {row['crc32']}. The bad copy was deleted: run the command again.")
    temp.replace(final)
    part.unlink(missing_ok=True)
    return final, "downloaded"


def merged(events, before, after, offset=0.0):
    out = []
    for a, b in sorted(events):
        if b < a:
            raise ValueError("stretch ends before it starts")
        a, b = max(0.0, round(a - before - offset, 3)), round(b + after - offset, 3)
        if b <= 0:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def cut_plan(plan, video_end, step=W.STEP_S):
    kept, notes = [], []
    for name, session, use, a, b in plan:
        if b <= video_end:
            kept.append((name, session, use, a, b))
            continue
        end = round(a + int((video_end - a) / step + 1e-9) * step, 3) if video_end > a else a
        if end > a:
            kept.append((name, session, use, a, end))
        notes.append(f"{name} {a}-{b} s " + (f"cut at the end of the video, {end} s" if end > a else f"lies after the end of the video, {video_end:.2f} s"))
    return kept, notes


def open_video(path):
    import cv2
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        print("  OpenCV's FFmpeg reader could not open the video, trying the default reader. Frame times may differ a little: check them against a bump.")
        cap = cv2.VideoCapture(str(path))
    return cap


def video_end(path):
    import cv2
    cap = open_video(path)
    fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    return (frames - 1) / fps if fps > 0 and frames > 1 else 0.0


def sheet_plan(session, potholes, bumps, offset=0.0):
    plan = [(f"P{i:02d}", session, "stretch", a, b) for i, (a, b) in enumerate(merged(potholes, C.RZ_BEFORE_S, C.RZ_AFTER_S, offset), 1)]
    for i, (a, _) in enumerate(sorted(bumps)[:C.RZ_BUMPS], 1):
        t = a - offset
        if t + C.RZ_BUMP_S > 0:
            plan.append((f"B{i}", session, "bump", max(0.0, round(t - C.RZ_BUMP_S, 3)), round(t + C.RZ_BUMP_S, 3)))
    return plan


def maybe_landscape(frame, side=W.SIDE_FRACTION):
    h, w = frame.shape[:2]
    if h >= w:
        return False
    k, j = max(1, int(w * side)), max(1, int(h * side))
    across = abs(float(frame[:, :k].mean()) - float(frame[:, -k:].mean()))
    down = abs(float(frame[:j].mean()) - float(frame[-j:].mean()))
    return down > across


def read_tiles(session, video, plan, turn, band):
    import cv2
    cap = open_video(video)
    info = dict(opened=cap.isOpened(), read=0, backwards=0, bad=0, turn=turn, last_t=-1.0, doubt=False, size=(0, 0))
    tiles, looks = {c[0]: {} for c in plan}, []
    if not info["opened"]:
        return tiles, looks, info
    info["fps"], info["frames"] = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stop = max(c[4] for c in plan)
    last = -1.0
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        info["backwards"] += t < last
        last = t
        if t >= stop:
            break
        info["read"] += 1
        need = [(c, W.slot_of(t, c[3], c[4])) for c in plan]
        need = [(c, s) for c, s in need if s is not None and s not in tiles[c[0]]]
        if not need:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            info["bad"] += 1
            continue
        if info["size"] == (0, 0):
            info["size"] = (frame.shape[1], frame.shape[0])
            info["doubt"] = maybe_landscape(frame)
            if turn == "auto":
                k = max(1, int(frame.shape[1] * W.SIDE_FRACTION))
                info["turn"] = W.turn_for(frame.shape[1], frame.shape[0], float(frame[:, :k].mean()), float(frame[:, -k:].mean()))
        frame = W.upright(frame, info["turn"])
        lo, hi = W.road_rows(frame.shape[0], *band)
        for c, s in need:
            tiles[c[0]][s] = (round(t, 3), W.make_tile(frame[lo:hi], f"{c[0]} s{session}  video {t:7.2f} s"))
        if len(looks) < 3 and any(s == 0 for _, s in need):
            view = cv2.resize(frame, (max(1, round(frame.shape[1] * 960 / frame.shape[0])), 960), interpolation=cv2.INTER_AREA)
            for y in band:
                cv2.line(view, (0, int(960 * y)), (view.shape[1], int(960 * y)), (0, 255, 255), 2)
            looks.append(view)
    info["last_t"] = round(last, 3)
    cap.release()
    return tiles, looks, info


def verdict(rows, sessions, below, name="labels"):
    counts, seen, viewed = {s: 0 for s in sessions}, set(), set()
    for r in rows:
        where = f"{name} line {r.get('line', '?')}"
        if not r["session"].isdigit() or int(r["session"]) not in counts:
            raise FileProblem(f"{where}: session must be one of {list(sessions)}, found {r['session']!r}")
        s = int(r["session"])
        if r["pothole_id"].lower() == VIEWED:
            viewed.add(s)
            continue
        if not r["pothole_id"] or (s, r["pothole_id"]) in seen:
            raise FileProblem(f"{where}: pothole_id is empty or used twice: {r['pothole_id']!r}")
        seen.add((s, r["pothole_id"]))
        if r["sure"].lower() not in ("yes", "no"):
            raise FileProblem(f"{where}: sure must be yes or no, found {r['sure']!r}")
        if number(r["last_s"], "last_s", where) < number(r["first_s"], "first_s", where):
            raise FileProblem(f"{where}: ends before it starts")
        counts[s] += r["sure"].lower() == "yes"
    return counts, sum(counts.values()) >= below, [s for s in sessions if s not in viewed]


def stage_list(url, sessions):
    remote = RemoteZip(url)
    rows = zip_rows(remote)
    write_table(C.RZ_RESULTS / "zip_list.csv", rows, LIST_FIELDS)
    videos = videos_by_session(rows)
    n = sum(len(v) for v in videos.values())
    check(remote.size == C.RZ_SIZE, f"zip size {remote.size:,} bytes ({C.RZ_SIZE:,} expected)")
    check(len(rows) == C.RZ_ENTRIES, f"{len(rows):,} entries ({C.RZ_ENTRIES:,} expected)")
    check(n == C.RZ_VIDEOS, f"{n} mp4 files under <session>/Camera/ in {len(videos)} sessions ({C.RZ_VIDEOS} expected)")
    for s in sessions:
        check(len(videos.get(s, [])) == 1, f"session {s}: {len(videos.get(s, []))} mp4")
    print("\n\nSUMMARY (58 list)  RoadSens4M.zip [Measured from the zip's own list]")
    print(f"mp4 total {sum(r['size'] for v in videos.values() for r in v) / 1e9:.2f} GB; packing methods {sorted({r['method'] for v in videos.values() for r in v})} (0 = stored, 8 = deflate)")
    for g in C.RZ_SAME_RECORDING:
        print(f"same sensor recording {'/'.join(map(str, g))}: {compare_group(videos, g)}")
    print(f"all groups of identical mp4 files: {same_videos(rows) or 'none'}")
    print(f"non-video files with an identical copy: {sum(1 for r in rows if not r['video'] and r['copies'] > 1)}")
    for s in sessions:
        for r in videos.get(s, []):
            print(f"session {s}: {r['name']}  {r['size'] / 1e6:.0f} MB, {r['compressed'] / 1e6:.0f} MB to download, method {r['method']}, CRC-32 {r['crc32']}")
    print(f"to download for {list(sessions)}: {sum(r['compressed'] for s in sessions for r in videos.get(s, [])) / 1e9:.2f} GB")
    print(f"sessions 1 to 86 without an mp4: {[s for s in range(1, 87) if s not in videos]}")


def stage_get(url, sessions):
    remote = RemoteZip(url)
    videos = videos_by_session(zip_rows(remote))
    done = []
    for s in sessions:
        if not check(len(videos.get(s, [])) == 1, f"session {s}: {len(videos.get(s, []))} mp4 in the zip"):
            continue
        row = videos[s][0]
        print(f"session {s}: {row['name']}, {row['compressed'] / 1e6:.0f} MB")
        t = time.time()
        try:
            path, how = fetch(remote, row, C.RZ_VIDEO_DIR / str(s))
        except (BadFile, LinkError) as e:
            check(False, f"session {s}: {e}")
            continue
        check(True, f"session {s}: {how}, size and CRC-32 {row['crc32']} right")
        done.append((s, path, row["size"], how, time.time() - t))
    print("\n\nSUMMARY (58 get)")
    for s, path, size, how, sec in done:
        print(f"session {s}: {path}  {size / 1e6:.0f} MB, {how}, {sec / 60:.1f} min")
    print(f"{len(done)} of {len(sessions)} videos ready")


def stage_sheets(sessions, offset, turn, band):
    import cv2
    import numpy as np
    if not C.RZ_EVENTS.exists():
        raise FileProblem(f"{C.RZ_EVENTS} is missing. Run scripts\\06b_roadsens_check.py labels first.")
    events = read_table(C.RZ_EVENTS, ["session", "kind", "start_s", "end_s"])
    out = C.RZ_SHEETS
    table, seconds, files = [], 0.0, []
    for s in sessions:
        found = sorted((C.RZ_VIDEO_DIR / str(s)).glob("*.mp4"))
        if not check(len(found) == 1, f"session {s}: {len(found)} mp4 in {C.RZ_VIDEO_DIR / str(s)}"):
            continue
        mine = {k: [(float(e["start_s"]), float(e["end_s"])) for e in events if e["session"] == str(s) and e["kind"] == k] for k in ("pothole", "bump")}
        if not check(bool(mine["pothole"]), f"session {s}: {len(mine['pothole'])} labelled pothole stretches, {len(mine['bump'])} bumps"):
            continue
        plan, notes = cut_plan(sheet_plan(s, mine["pothole"], mine["bump"], offset), video_end(found[0]))
        for note in notes:
            print(f"  session {s}: {note}")
        if not check(any(c[2] == "stretch" for c in plan), f"session {s}: {sum(c[2] == 'stretch' for c in plan)} parts inside the video"):
            continue
        print(f"reading session {s} in order up to {max(c[4] for c in plan):.0f} s ...")
        tiles, looks, info = read_tiles(s, found[0], plan, turn, band)
        check(info["opened"] and info["backwards"] == 0 and info["bad"] == 0, f"session {s}: opened {info['opened']}, {info['read']} frames read, {info['backwards']} times backwards, {info['bad']} bad frames")
        check(turn != "auto" or not info["doubt"], f"session {s}: decoded {info['size'][0]} x {info['size'][1]}, turned {info['turn']}" + (" - the video may really be landscape: look at the look file, then run again with --turn none" if info["doubt"] and turn == "auto" else ""))
        folder = out / "sheets" / str(s)
        if folder.exists():
            for old in folder.glob("*.jpg"):
                old.unlink()
        folder.mkdir(parents=True, exist_ok=True)
        if looks:
            path = folder / f"look_{s}.jpg"
            cv2.imwrite(str(path), np.hstack(looks), [cv2.IMWRITE_JPEG_QUALITY, 88])
            files.append(path)
        if not mine["bump"]:
            print(f"  session {s} has no bump label, so the timing cannot be checked on it")
        seconds += sum(b - a for a, b in mine["pothole"])
        for name, _, use, a, b in plan:
            want, got = W.slot_times(a, b), tiles[name]
            check(len(got) == len(want), f"session {s} {name}: {len(got)} of {len(want)} tiles, {a}-{b} s")
            groups = W.sheet_groups(len(want))
            for k, (i, j) in enumerate(groups, 1):
                tl = [got[x][1] for x in range(i, j) if x in got]
                if not tl:
                    continue
                title = f"session {s} {name} ({use})  sheet {k}/{len(groups)}  video {want[i]:.2f}-{want[j - 1] + W.STEP_S:.2f} s  no boxes"
                if use == "bump":
                    title += f"  bump label starts {b - C.RZ_BUMP_S:.2f} s"
                path = folder / f"{s:03d}_{name}_{k:03d}.jpg"
                W.make_sheet(tl, title, path)
                files.append(path)
            table.append(dict(session=s, part=name, use=use, start_s=a, end_s=b, tiles=len(got), tiles_expected=len(want), sheets=len(groups)))
    write_table(out / "parts_58.csv", table, ["session", "part", "use", "start_s", "end_s", "tiles", "tiles_expected", "sheets"])
    write_table(out / "count_template.csv", [], LABEL_FIELDS)
    zpath = out / "sessions_58_sheets.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
        for p in files:
            z.write(p, p.relative_to(out).as_posix())
        for p in ("parts_58.csv", "count_template.csv"):
            z.write(out / p, p)
    print("\n\nSUMMARY (58 sheets)  [video frames not cleared for print]")
    for s in sessions:
        mine = [r for r in table if r["session"] == s]
        print(f"session {s}: {sum(r['use'] == 'stretch' for r in mine)} parts, {sum(r['sheets'] for r in mine if r['use'] == 'stretch')} sheets, {sum(r['sheets'] for r in mine if r['use'] == 'bump')} bump sheets")
    print(f"{seconds:.1f} s of labelled pothole stretch; video time = label time - {offset:.2f} s; road band {band[0]:.2f} to {band[1]:.2f}")
    print(f"zip: {zpath}, {len(files)} pictures, {zpath.stat().st_size / 1e6:.0f} MB")


def stage_count(sessions):
    counts, go, unseen = verdict(read_table(C.RZ_LABELS, LABEL_FIELDS), sessions, C.RZ_STOP_BELOW, C.RZ_LABELS.name)
    print("\nSUMMARY (58 count)  [Measured by eye]")
    for s, n in counts.items():
        print(f"session {s}: {n} clear potholes, " + ("not marked as fully viewed" if s in unseen else "fully viewed"))
    total = f"total {sum(counts.values())}, needed {C.RZ_STOP_BELOW}: "
    if not check(not unseen, "every session fully viewed" + (f"; missing: {unseen}" if unseen else "")):
        print(total + f"NO DECISION YET. When all sheets of a session were looked at, add one row with the session number and {VIEWED} as pothole_id.")
        return
    print(total + ("GO ON" if go else "STOP, the fine-tuning task is over"))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["list", "get", "sheets", "count"])
    ap.add_argument("--sessions", type=int, nargs="+", default=list(C.RZ_SESSIONS))
    ap.add_argument("--url", default=C.RZ_URL)
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--turn", choices=["auto", "none", "cw", "ccw"], default="auto")
    ap.add_argument("--band", type=float, nargs=2, default=list(C.RZ_BAND))
    a = ap.parse_args()
    start = time.time()
    try:
        if a.stage == "list":
            stage_list(a.url, a.sessions)
        elif a.stage == "get":
            stage_get(a.url, a.sessions)
        elif a.stage == "sheets":
            stage_sheets(a.sessions, a.offset, a.turn, tuple(a.band))
        else:
            stage_count(a.sessions)
    except (LinkError, FileProblem) as e:
        sys.exit(f"STOP: {e}")
    print(f"{(time.time() - start) / 60:.1f} min")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

# ---------------------------------------------------------------------------
# IRAT major project | Phase 2 (tracking) | Tier 1 | script 06e (Kaggle part of script 06)
#
# WHAT IT DOES
#   Runs the detector once on every frame of the 9 tracking clips and saves every pothole box,
#   so the tracker (scripts/06_tracking.py, laptop) can be run and tuned again and again with no
#   GPU and no video.
#   1. Detector: YOLO11s, imgsz 640 (or the size in IRAT_IMGSZ, see IMAGE SIZE CHECK below), weights from notebook irat-04-train-yolo11s (SHA-256 checked
#      against its summary json). Boxes are kept down to conf 0.10 (DETECT_FLOOR), the lowest value
#      the tracker may use to continue a track; the tracker itself starts tracks at 0.30.
#   2. Each session video is downloaded by Google Drive id (gdown), as in 06d, read IN ORDER with its
#      stored frame times (never seek); reading stops after the last clip of the session. A sideways
#      (landscape) frame is turned upright exactly as in 06d (brighter side, the sky, to the top,
#      decided on the first frame used). Only the road band (38% to 83% of the height) is passed
#      to the detector. Frame numbers count every frame from the start of the video, as in 06d, so
#      they join to 06d's frame_times.csv on (clip, frame).
#   3. Writes frames_06e.csv (every clip frame: clip, session, frame, t, band size, boxes),
#      detections_06e.csv (every pothole box, band pixels), sessions_06e.csv, summary_06e.json.
#   No hand labels are read here; the tracker and the scoring are on the laptop.
#   RoadSens-4M was never used in training. Video frames are not saved (no stated licence).
#
# IMAGE SIZE CHECK (14 Dec 2026)
#   The same model and weights, run at imgsz 960 instead of 640 (no retraining). The notebook
#   06e_960.ipynb sets IRAT_IMGSZ=960 in its first line; nothing else changes. Output goes to
#   /kaggle/working/phase2_06e_960/. Expected time about 5 min longer than the 640 run (28.9 vs
#   13.5 ms per frame on a T4, script 06c).
#
# HOW TO RUN (Kaggle)
#   New notebook, accelerator "GPU T4 x2" (only GPU 0 is used), Internet on.
#   Input: Add Input > Notebook Output Files > irat-04-train-yolo11s.
#   If Google Drive refuses a video: upload it as a private dataset with the file named
#   <session>.mp4 (e.g. 89.mp4) and add it as an input.
#   Save Version > Save & Run All. Estimate 35 to 50 min (8 downloads of 0.7 to 2.2 GB, about
#   37,000 4K frames decoded, 16,200 frames detected).
#
# EXPECTED
#   8 videos read, 9 clips, 1800 or 1801 frames per clip (same count as 06d), 0 frame times going
#   backwards, 0 bad frames, turns: 89, 91, 95, 100 sideways, the others none (as in 06d), then
#   ALL CHECKS PASSED.
#   Output: /kaggle/working/phase2_06e/. Download the Output and unzip it to
#   data\processed\roadsens4m_check\06e\ on the laptop (so the CSVs are in ...\06e\phase2_06e\).
#
# PASTE BACK
#   Everything from "SUMMARY" to the end, or the first error with the 20 lines above it.
# ---------------------------------------------------------------------------
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

# ---------------- settings (environment variables are only for testing) ----------------
TESTING = os.environ.get("IRAT_TEST") == "1"
INPUT = Path(os.environ.get("IRAT_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("IRAT_WORK", "/kaggle/working"))
TMP = Path(os.environ.get("IRAT_TMP", "/tmp/irat"))         # videos go here, not into the saved output
VIDEO_DIR = os.environ.get("IRAT_VIDEO_DIR")                # testing: <session>.mp4 files here


def out_name(imgsz):
    """Output folder for one image size: 640 keeps the name of the first run, others get their size."""
    if imgsz <= 0 or imgsz % 32:
        raise ValueError(f"image size {imgsz} must be a positive multiple of 32")
    return "phase2_06e" if imgsz == 640 else f"phase2_06e_{imgsz}"



ULTRALYTICS = "8.4.26"                      # same version as training
NAMES = ["linear_crack", "alligator_crack", "pothole"]
DETECT_IMGSZ = int(os.environ.get("IRAT_IMGSZ", "640"))   # 640 = training size; 960 for the size check
OUT = WORK / out_name(DETECT_IMGSZ)
DETECT_FLOOR = 0.10                         # boxes saved down to this conf; tracks START at 0.30 (YOLO_CONF)
WEIGHTS_TAIL = "phase2_full/yolo11s/weights/best.pt"
SUMMARY_JSON = "summary_full_yolo11s.json"
ROAD_TOP, ROAD_BOTTOM = 0.38, 0.83          # road band, as in 06c and 06d
SIDE_FRACTION = 0.15                        # as in 06d
EXPECT_W, EXPECT_H = 2160, 3840             # upright portrait 4K
MIN_MB = 200

# The fixed clip list (= data/reference/tracking_clips.csv). (clip, session, use, start_s, end_s)
CLIPS = [("T1", 101, "tuning", 141.5, 201.5), ("T2", 101, "tuning", 226.5, 286.5),
         ("X1", 89, "test", 114.5, 174.5), ("X2", 91, "test", 139.0, 199.0),
         ("X3", 95, "test", 30.5, 90.5), ("X4", 96, "test", 0.0, 60.0),
         ("X5", 102, "test", 124.0, 184.0), ("X6", 103, "test", 72.0, 132.0),
         ("G1", 100, "test_good_road", 36.5, 96.5)]
DRIVE_ID = {89: "1Lkj66X1OJafV7RLXc5sJuh8IhhKOV5r8", 91: "1I24cFOnSFLy80GKoC_fwPkzm8EU3rQA3",
            95: "1BwuV4D54VZ5ZueBWZktiGKVo8XNHLZkm", 96: "1_OyRC4PdNx5x_aT8EooxPJXcfJ38VCNX",
            102: "1AqDkaVHaZNPESzmi5krE3h9hGxUVSFK5", 100: "1AzlZL04jkHa59iSXX35yArbkDk8qgvjl",
            101: "1Ax4RtNDLjs20YtPuVM3cw6CiPf2NjqIS", 103: "1pJ5df6DOzDvBahvz-0_bS-gColVG0ZPA"}
# Turn found by 06d (sessions_06d.csv v1 and v2): 89, 91, 95, 100 are stored sideways.
TURN_06D_SIDEWAYS = {89, 91, 95, 100}
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


# ---------------- pure functions (tested in tests/test_tracking.py) ----------------
def clips_at(t, clips):
    """Clips whose [start, end) holds frame time t (same rule as slot_of in 06d)."""
    return [c for c in clips if c[3] - 1e-9 <= t < c[4] - 1e-9]


def clips_by_session(clips):
    out = {}
    for c in clips:
        out.setdefault(c[1], []).append(c)
    return {s: sorted(v, key=lambda c: c[3]) for s, v in sorted(out.items())}


def turn_for(width, height, left_mean, right_mean):
    """As in 06d: 'none' for portrait; sideways frame: sky (brighter side) to the top."""
    if height >= width:
        return "none"
    if left_mean == right_mean:
        raise ValueError("cannot tell which side is the sky")
    return "cw" if left_mean > right_mean else "ccw"


def upright(frame, turn):
    import cv2
    if turn == "none":
        return frame
    return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE if turn == "cw" else cv2.ROTATE_90_COUNTERCLOCKWISE)


def road_rows(h, top=ROAD_TOP, bottom=ROAD_BOTTOM):
    if not 0 <= top < bottom <= 1:
        raise ValueError("road band must satisfy 0 <= top < bottom <= 1")
    return int(round(h * top)), int(round(h * bottom))


def collect_shas(obj):
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "best_pt_sha256" and isinstance(v, str):
                found.append(v)
            else:
                found += collect_shas(v)
    elif isinstance(obj, list):
        for v in obj:
            found += collect_shas(v)
    return found


# ---------------- files ----------------
def find_files(root, test):
    """os.walk with links followed (Path.glob misses Kaggle's linked input folders)."""
    hits = []
    if not root.exists():
        return hits
    for dirpath, _, filenames in os.walk(root, followlinks=True):
        for f in filenames:
            p = Path(dirpath) / f
            if test(p):
                hits.append(p)
    return sorted(hits)


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def get_weights():
    if os.environ.get("IRAT_WEIGHTS"):
        return Path(os.environ["IRAT_WEIGHTS"]), "testing"
    pts = find_files(INPUT, lambda p: p.as_posix().endswith(WEIGHTS_TAIL))
    jss = find_files(INPUT, lambda p: p.name == SUMMARY_JSON)
    if len(pts) != 1 or len(jss) != 1:
        sys.exit(f"Need exactly one {WEIGHTS_TAIL} and one {SUMMARY_JSON} under {INPUT}; found "
                 f"{len(pts)} and {len(jss)}. Add Input > Notebook Output Files > irat-04-train-yolo11s.")
    sha = sha256_file(pts[0])
    known = collect_shas(json.loads(jss[0].read_text()))
    check(sha in known, f"best.pt SHA-256 {sha[:16]} matches {SUMMARY_JSON}")
    check(sha.startswith("1a7dff2e2b086ad0"), "best.pt is the final YOLO11s (SHA-256 starts 1a7dff2e2b086ad0)")
    return pts[0], sha


def get_video(session):
    if VIDEO_DIR:
        return Path(VIDEO_DIR) / f"{session}.mp4", "testing"
    have = find_files(INPUT, lambda p: p.name == f"{session}.mp4")
    if have:
        return have[0], "Kaggle input"
    TMP.mkdir(parents=True, exist_ok=True)
    path = TMP / f"{session}.mp4"
    try:
        import gdown
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
        import gdown
    print(f"downloading session {session} video from Google Drive ...")
    t = time.time()
    try:
        gdown.download(id=DRIVE_ID[session], output=str(path), quiet=True)
    except Exception as e:
        print(f"gdown failed: {type(e).__name__}: {str(e)[:300]}")
    mb = path.stat().st_size / 1e6 if path.exists() else 0
    if mb < MIN_MB:
        return None, f"download failed ({mb:.1f} MB on disk)"
    print(f"downloaded {mb:.0f} MB in {time.time() - t:.0f} s")
    return path, "Google Drive (gdown)"


def write_csv(path, rows, fields):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)


# ---------------- reading (thread: decode in order, hand over road bands of clip frames) ----------------
def reader(video, clips, out_q, info):
    import cv2
    try:
        cap = cv2.VideoCapture(str(video))
        info["opened"] = cap.isOpened()
        if not cap.isOpened():
            return
        info.update(fps=cap.get(cv2.CAP_PROP_FPS), frames_header=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        stop = max(c[4] for c in clips)
        n, last = 0, -1.0
        info.update(backwards=0, bad_frames=0)
        while True:
            if not cap.grab():
                info["ended"] = True
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t < last:
                info["backwards"] += 1
            last = t
            if t >= stop:
                break
            inside = clips_at(t, clips)
            if inside:
                ok, frame = cap.retrieve()
                if not ok:
                    info["bad_frames"] += 1
                    out_q.put((n, t, inside, None))
                else:
                    if "turn" not in info:
                        w = frame.shape[1]
                        k = max(1, int(w * SIDE_FRACTION))
                        info["turn"] = turn_for(w, frame.shape[0], float(frame[:, :k].mean()),
                                                float(frame[:, -k:].mean()))
                        info["decoded"] = [frame.shape[1], frame.shape[0]]
                    frame = upright(frame, info["turn"])
                    info.setdefault("shape", [frame.shape[1], frame.shape[0]])
                    y0, y1 = road_rows(frame.shape[0])
                    out_q.put((n, t, inside, frame[y0:y1].copy()))
                    del frame
            n += 1
        info.update(read=n, last_t=round(last, 3))
        cap.release()
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
    finally:
        out_q.put(None)


def detect_session(model, device, pothole_cls, session, video, clips):
    q = queue.Queue(maxsize=32)
    info = {}
    th = threading.Thread(target=reader, args=(video, clips, q, info), daemon=True)
    t0 = time.time()
    th.start()
    frame_rows, det_rows = [], []
    done = 0
    while True:
        item = q.get()
        if item is None:
            break
        n, t, inside, band = item
        if band is None:
            for c in inside:
                frame_rows.append(dict(clip=c[0], session=session, frame=n, t=round(t, 3), ok=0,
                                       band_w="", band_h="", boxes=0))
            continue
        r = model.predict(band, imgsz=DETECT_IMGSZ, conf=DETECT_FLOOR, device=device, verbose=False)[0]
        cls = r.boxes.cls.cpu().numpy().astype(int).tolist()
        confs = r.boxes.conf.cpu().numpy().tolist()
        xyxy = r.boxes.xyxy.cpu().numpy().tolist()
        pot = [(b, c) for b, c, k in zip(xyxy, confs, cls) if k == pothole_cls]
        for c in inside:
            frame_rows.append(dict(clip=c[0], session=session, frame=n, t=round(t, 3), ok=1,
                                   band_w=band.shape[1], band_h=band.shape[0], boxes=len(pot)))
            for b, s in pot:
                det_rows.append(dict(clip=c[0], session=session, frame=n, t=round(t, 3), conf=round(s, 4),
                                     x1=round(b[0], 1), y1=round(b[1], 1), x2=round(b[2], 1), y2=round(b[3], 1)))
        done += 1
        if done % 1000 == 0:
            print(f"  {done} frames detected, video time {t:.0f} s, {time.time() - t0:.0f} s so far")
    th.join(timeout=60)
    info["wall_s"] = round(time.time() - t0, 1)
    return frame_rows, det_rows, info


# ---------------- main ----------------
def main():
    os.environ["WANDB_MODE"] = "disabled"
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    try:
        import ultralytics
        assert ultralytics.__version__ == ULTRALYTICS
    except (ImportError, AssertionError):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"ultralytics=={ULTRALYTICS}"], check=True)
        for m in [m for m in sys.modules if m.split(".")[0] == "ultralytics"]:
            del sys.modules[m]
        import ultralytics
    import cv2
    import torch
    from ultralytics import YOLO
    ultralytics.settings.update({"wandb": False})

    gpus = torch.cuda.device_count()
    if not gpus and not TESTING:
        sys.exit('No GPU found. Set the accelerator to "GPU T4 x2" and run again.')
    device = 0 if gpus else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if gpus else "cpu"
    print(f"opencv {cv2.__version__}, ultralytics {ultralytics.__version__}, {gpu_name}")
    os.chdir(TMP)

    weights, sha = get_weights()
    model = YOLO(str(weights))
    names = [model.names[i] for i in sorted(model.names)]
    check(TESTING or names == NAMES, f"classes {names}")
    pothole_cls = names.index("pothole") if "pothole" in names else len(names) - 1
    check(DETECT_FLOOR <= 0.30, f"boxes kept down to conf {DETECT_FLOOR} (tracks start at 0.30)")

    all_frames, all_dets, session_rows = [], [], []
    t_all = time.time()
    for session, cs in clips_by_session(CLIPS).items():
        print(f"\nsession {session}: clips {', '.join(c[0] for c in cs)}")
        video, source = get_video(session)
        if video is None:
            check(False, f"session {session}: video {source}")
            continue
        mb = video.stat().st_size / 1e6
        fr, de, info = detect_session(model, device, pothole_cls, session, video, cs)
        if not TESTING:
            video.unlink(missing_ok=True)
        all_frames += fr
        all_dets += de
        shape = info.get("shape", [0, 0])
        turn = info.get("turn", "-")
        print(f"  {source}: {mb:.0f} MB, decoded {info.get('decoded')}, turned {turn}, used {shape}, "
              f"{info.get('read', 0)} frames read, {len(fr)} clip frames, {len(de)} pothole boxes, {info['wall_s']:.0f} s")
        check("error" not in info, f"session {session}: reader " + info.get("error", "ran to the end"))
        check(info.get("opened", False), f"session {session}: OpenCV opened the video")
        check(TESTING or shape == [EXPECT_W, EXPECT_H], f"session {session}: upright frames {shape}")
        check(TESTING or (turn != "none") == (session in TURN_06D_SIDEWAYS),
              f"session {session}: turn {turn} agrees with 06d")
        check(info.get("backwards", 1) == 0, f"session {session}: {info.get('backwards')} frame times going backwards")
        check(info.get("bad_frames", 1) == 0, f"session {session}: {info.get('bad_frames')} bad frames")
        session_rows.append(dict(session=session, source=source, mb=round(mb), fps_header=round(info.get("fps", 0), 3),
                                 frames_read=info.get("read", 0), last_t=info.get("last_t", ""),
                                 backwards=info.get("backwards", ""), bad_frames=info.get("bad_frames", ""),
                                 turn=turn, width=shape[0], height=shape[1], clip_frames=len(fr),
                                 boxes=len(de), wall_s=info["wall_s"]))

    clip_rows = []
    for c in CLIPS:
        fr = [r for r in all_frames if r["clip"] == c[0]]
        de = [r for r in all_dets if r["clip"] == c[0]]
        ts = [r["t"] for r in fr]
        ok_cover = bool(ts) and ts[0] - c[3] < 0.1 and c[4] - ts[-1] < 0.1
        gap = max((b - a for a, b in zip(ts, ts[1:])), default=0.0)
        check(ok_cover and 1790 <= len(fr) <= 1810 and gap < 0.1,
              f"{c[0]}: {len(fr)} frames, {ts[0] if ts else '-'} to {ts[-1] if ts else '-'} s, largest gap {gap:.3f} s")
        clip_rows.append(dict(clip=c[0], session=c[1], use=c[2], frames=len(fr),
                              boxes_floor=len(de), boxes_030=sum(r["conf"] >= 0.30 for r in de),
                              frames_with_box_030=len({r["frame"] for r in de if r["conf"] >= 0.30})))

    write_csv(OUT / "frames_06e.csv", all_frames, ["clip", "session", "frame", "t", "ok", "band_w", "band_h", "boxes"])
    write_csv(OUT / "detections_06e.csv", all_dets, ["clip", "session", "frame", "t", "conf", "x1", "y1", "x2", "y2"])
    write_csv(OUT / "sessions_06e.csv", session_rows, list(session_rows[0]) if session_rows else ["session"])
    write_csv(OUT / "clips_06e.csv", clip_rows, list(clip_rows[0]))
    summary = dict(script="06e", best_pt_sha256=sha, conf_floor=DETECT_FLOOR, imgsz=DETECT_IMGSZ,
                   road_band=[ROAD_TOP, ROAD_BOTTOM], gpu=gpu_name, opencv=cv2.__version__,
                   ultralytics=ultralytics.__version__, clips=clip_rows, sessions=session_rows,
                   wall_min=round((time.time() - t_all) / 60, 1), problems=problems,
                   labels="boxes and frame times Measured; conf floor Assumed")
    (OUT / "summary_06e.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\n\nSUMMARY (06e)  [RoadSens-4M; no video frames saved]")
    print(f"YOLO11s {sha[:16]}  imgsz {DETECT_IMGSZ}  boxes kept from conf {DETECT_FLOOR}  {gpu_name}  "
          f"{(time.time() - t_all) / 60:.1f} min")
    print(f"{'clip':<4} {'sess':>4} {'use':<15} {'frames':>6} {'boxes>=0.10':>11} {'boxes>=0.30':>11} {'frames w/ box':>13}")
    for r in clip_rows:
        print(f"{r['clip']:<4} {r['session']:>4} {r['use']:<15} {r['frames']:>6} {r['boxes_floor']:>11} "
              f"{r['boxes_030']:>11} {r['frames_with_box_030']:>13}")
    print(f"\n{'sess':>4} {'MB':>5} {'read':>6} {'turn':>5} {'size':>11} {'wall s':>6}")
    for r in session_rows:
        print(f"{r['session']:>4} {r['mb']:>5} {r['frames_read']:>6} {r['turn']:>5} {r['width']:>5}x{r['height']:<5} {r['wall_s']:>6}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print(f"Files saved in {OUT}")
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

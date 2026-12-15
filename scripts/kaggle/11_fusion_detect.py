# ---------------------------------------------------------------------------
# IRAT major project | Phase 3 (fusion) | Tier 1 | script 11 (Kaggle camera step)
#
# WHAT IT DOES
#   Runs the detector once on EVERY frame of the 14 RoadSens-4M sessions that have video and
#   saves every pothole box, so the tracker (script 12, laptop) and the fusion (script 13) can be
#   run again and again with no GPU and no video. Same pipeline as script 06e, but whole drives
#   instead of 60 s clips:
#   1. Detector: YOLO11s, imgsz 640, weights from notebook irat-04-train-yolo11s (SHA-256 checked).
#      Boxes are kept down to conf 0.10 (DETECT_FLOOR); the tracker starts and continues at 0.30.
#   2. Each session video is downloaded by Google Drive id (gdown), read IN ORDER with its stored
#      frame times (never seek), and deleted after use. A sideways (landscape) frame is turned
#      upright as in 06d and 06e. Only the road band (38% to 83% of the height) goes to the
#      detector. Frame numbers count every frame from the start of the video.
#   3. Checks that need no labels: frame times never go backwards, no bad frames, the video is as
#      long as the IMU file (within 2 s, Assumed), and the sky is brighter than the road after
#      turning (a wrongly turned video would give the detector the wrong band).
#   4. Writes frames_11.csv (every frame: clip = "S<session>", session, frame, t, ok, band size,
#      boxes), detections_11.csv (every pothole box, band pixels), sessions_11.csv, summary_11.json.
#      The files are rewritten after each session, so a stopped run still leaves finished sessions.
#   No hand labels and no IMU data are read here. RoadSens-4M was never used in training.
#   Video frames are not saved (no stated licence).
#
# HOW TO RUN (Kaggle)
#   New notebook, accelerator "GPU T4 x2" (only GPU 0 is used), Internet on.
#   Input: Add Input > Notebook Output Files > irat-04-train-yolo11s.
#   If Google Drive refuses a video: upload it as a private dataset with the file named
#   <session>.mp4 (e.g. 88.mp4) and add it as an input. Sessions that failed are re-run alone with
#   11_fusion_detect_99.ipynb (same script, IRAT_SESSIONS = 99, output phase3_11_99/); script 12
#   reads every phase3_11* folder.
#   Save Version > Save & Run All. Estimate 1.5 to 2.5 hours [Assumed; 06e took 18.7 min for 8
#   downloads and 16,200 detected frames; this run detects about 87,500 frames and downloads 14
#   videos]. Uses GPU hours (30 free per week): stop the session when it finishes.
#
# EXPECTED
#   14 videos read, about 87,500 frames in total (the IMU files hold 2,918.8 s), 0 frame times going
#   backwards, 0 bad frames, turns: 89, 91, 95, 100 sideways (as in 06d); the other sessions are
#   reported for the first time. End: ALL CHECKS PASSED.
#   Output: /kaggle/working/phase3_11/. Download the Output and unzip it to
#   data\processed\roadsens4m_check\11\ on the laptop (so the CSVs are in ...\11\phase3_11\).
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

ULTRALYTICS = "8.4.26"                      # same version as training and 06e
NAMES = ["linear_crack", "alligator_crack", "pothole"]
DETECT_IMGSZ = 640
OUT = WORK / os.environ.get("IRAT_OUT_NAME", "phase3_11")   # another name only for a re-run of failed sessions
DETECT_FLOOR = 0.10                         # boxes saved down to this conf; tracks START at 0.30 (YOLO_CONF)
WEIGHTS_TAIL = "phase2_full/yolo11s/weights/best.pt"
SUMMARY_JSON = "summary_full_yolo11s.json"
ROAD_TOP, ROAD_BOTTOM = 0.38, 0.83          # road band, as in 06c, 06d and 06e
SIDE_FRACTION = 0.15                        # as in 06d
MIN_MB = 200
SKY_SAMPLE_EVERY = 100                      # frames; brightness of the top and bottom third is sampled this often
LENGTH_TOL_S = 2.0                          # [Assumed] video length vs IMU length
PROGRESS_EVERY = 3000

# Sessions with video (config.FUSION_SESSIONS) and their IMU length in seconds [Measured, script 10, 15 Dec 2026]
SESSION_LENGTH = {88: 148.50, 89: 243.91, 91: 199.27, 92: 111.40, 93: 164.77, 94: 84.65, 95: 259.84,
                  96: 100.69, 98: 298.34, 99: 434.24, 100: 187.51, 101: 315.23, 102: 238.26, 103: 132.20}
SESSIONS = tuple(sorted(SESSION_LENGTH))
# A re-run of sessions whose download failed: set IRAT_SESSIONS (e.g. "99") and IRAT_OUT_NAME (e.g. "phase3_11_99")
# before the script starts (the notebook 11_fusion_detect_99.ipynb does this). Default: all 14 sessions.
_only = os.environ.get("IRAT_SESSIONS", "").strip()
RUN_SESSIONS = tuple(sorted(int(x) for x in _only.split(","))) if _only else SESSIONS
if not set(RUN_SESSIONS) <= set(SESSIONS):
    raise ValueError(f"IRAT_SESSIONS {RUN_SESSIONS} has a session that is not in {SESSIONS}")
DRIVE_ID = {88: "1QjGxlgIVwW3tevJUZj-larH7OjwmFliq", 89: "1Lkj66X1OJafV7RLXc5sJuh8IhhKOV5r8",
            91: "1I24cFOnSFLy80GKoC_fwPkzm8EU3rQA3", 92: "1YjjHosPv9Z3VLCx7OA8xt651cFWMEUq3",
            93: "1iwRboI6NxJWXyct0fdFcUcojouddp7Jj", 94: "1faZaNXWBV1WxROA5fD4Q_9t_XQTlycTD",
            95: "1BwuV4D54VZ5ZueBWZktiGKVo8XNHLZkm", 96: "1_OyRC4PdNx5x_aT8EooxPJXcfJ38VCNX",
            98: "1XS92MNFsCULlcLysv3_wAhMmnAuzc47V", 99: "1wepv8zoegXsGsupWvwE6I4bjIJ8NntJS",
            100: "1AzlZL04jkHa59iSXX35yArbkDk8qgvjl", 101: "1Ax4RtNDLjs20YtPuVM3cw6CiPf2NjqIS",
            102: "1AqDkaVHaZNPESzmi5krE3h9hGxUVSFK5", 103: "1pJ5df6DOzDvBahvz-0_bS-gColVG0ZPA"}
# Turn found by 06d for the four sessions it saw sideways. The others are reported here for the first time.
TURN_06D_SIDEWAYS = {89, 91, 95, 100}
TURN_06D_PORTRAIT = {101, 102, 103, 96}
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


# ---------------- pure functions (tested in tests/test_fusion_detect.py) ----------------
def clip_name(session):
    """Name of a whole-drive 'clip' (the join key that script 06's frame and box readers expect)."""
    return f"S{int(session)}"


def whole_drive(session):
    """The single clip entry for a whole drive: (clip, session, use, start_s, end_s)."""
    return (clip_name(session), int(session), "fusion", 0.0, float("inf"))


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


def thirds_means(frame):
    """Mean brightness of the top third and the bottom third of an upright frame."""
    h = frame.shape[0]
    third = max(1, h // 3)
    return float(frame[:third].mean()), float(frame[h - third:].mean())


def sky_above_road(top_means, bottom_means):
    """True when, on average over the sampled frames, the top third is brighter than the bottom third.
    False for no samples (nothing to say it is right)."""
    if not top_means or len(top_means) != len(bottom_means):
        return False
    return sum(top_means) / len(top_means) > sum(bottom_means) / len(bottom_means)


def length_matches(video_s, imu_s, tol=LENGTH_TOL_S):
    return abs(float(video_s) - float(imu_s)) <= tol


def frames_match_header(read, header, frac=0.02):
    """Frames read agree with the header count within frac (a header of 0 or less gives nothing to compare)."""
    return header > 0 and abs(read - header) <= frac * header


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


# ---------------- reading (thread: decode in order, hand over the road band of every frame) ----------------
def reader(video, out_q, info):
    import cv2
    try:
        cap = cv2.VideoCapture(str(video))
        info["opened"] = cap.isOpened()
        if not cap.isOpened():
            return
        info.update(fps=cap.get(cv2.CAP_PROP_FPS), frames_header=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        n, last = 0, -1.0
        info.update(backwards=0, bad_frames=0, top_means=[], bottom_means=[])
        while True:
            if not cap.grab():
                info["ended"] = True
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t < last:
                info["backwards"] += 1
            last = t
            ok, frame = cap.retrieve()
            if not ok:
                info["bad_frames"] += 1
                out_q.put((n, t, None))
            else:
                if "turn" not in info:
                    w = frame.shape[1]
                    k = max(1, int(w * SIDE_FRACTION))
                    info["turn"] = turn_for(w, frame.shape[0], float(frame[:, :k].mean()),
                                            float(frame[:, -k:].mean()))
                    info["decoded"] = [frame.shape[1], frame.shape[0]]
                frame = upright(frame, info["turn"])
                info.setdefault("shape", [frame.shape[1], frame.shape[0]])
                if n % SKY_SAMPLE_EVERY == 0:
                    a, b = thirds_means(frame)
                    info["top_means"].append(a)
                    info["bottom_means"].append(b)
                y0, y1 = road_rows(frame.shape[0])
                out_q.put((n, t, frame[y0:y1].copy()))
                del frame
            n += 1
        info.update(read=n, last_t=round(last, 3))
        cap.release()
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
    finally:
        out_q.put(None)


def detect_session(model, device, pothole_cls, session, video):
    q = queue.Queue(maxsize=32)
    info = {}
    th = threading.Thread(target=reader, args=(video, q, info), daemon=True)
    t0 = time.time()
    th.start()
    clip = clip_name(session)
    frame_rows, det_rows = [], []
    done = 0
    while True:
        item = q.get()
        if item is None:
            break
        n, t, band = item
        if band is None:
            frame_rows.append(dict(clip=clip, session=session, frame=n, t=round(t, 3), ok=0,
                                   band_w="", band_h="", boxes=0))
            continue
        r = model.predict(band, imgsz=DETECT_IMGSZ, conf=DETECT_FLOOR, device=device, verbose=False)[0]
        cls = r.boxes.cls.cpu().numpy().astype(int).tolist()
        confs = r.boxes.conf.cpu().numpy().tolist()
        xyxy = r.boxes.xyxy.cpu().numpy().tolist()
        pot = [(b, c) for b, c, k in zip(xyxy, confs, cls) if k == pothole_cls]
        frame_rows.append(dict(clip=clip, session=session, frame=n, t=round(t, 3), ok=1,
                               band_w=band.shape[1], band_h=band.shape[0], boxes=len(pot)))
        for b, s in pot:
            det_rows.append(dict(clip=clip, session=session, frame=n, t=round(t, 3), conf=round(s, 4),
                                 x1=round(b[0], 1), y1=round(b[1], 1), x2=round(b[2], 1), y2=round(b[3], 1)))
        done += 1
        if done % PROGRESS_EVERY == 0:
            print(f"  {done} frames detected, video time {t:.0f} s, {time.time() - t0:.0f} s so far")
    th.join(timeout=60)
    info["wall_s"] = round(time.time() - t0, 1)
    return frame_rows, det_rows, info


FRAME_FIELDS = ["clip", "session", "frame", "t", "ok", "band_w", "band_h", "boxes"]
DET_FIELDS = ["clip", "session", "frame", "t", "conf", "x1", "y1", "x2", "y2"]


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
    check(len(SESSIONS) == 14, f"{len(SESSIONS)} sessions listed")

    all_frames, all_dets, session_rows = [], [], []
    t_all = time.time()
    for session in RUN_SESSIONS:
        print(f"\nsession {session}")
        video, source = get_video(session)
        if video is None:
            check(False, f"session {session}: video {source}")
            continue
        mb = video.stat().st_size / 1e6
        fr, de, info = detect_session(model, device, pothole_cls, session, video)
        if not TESTING:
            video.unlink(missing_ok=True)
        all_frames += fr
        all_dets += de
        shape = info.get("shape", [0, 0])
        turn = info.get("turn", "-")
        sky = sky_above_road(info.get("top_means", []), info.get("bottom_means", []))
        print(f"  {source}: {mb:.0f} MB, decoded {info.get('decoded')}, turned {turn}, used {shape}, "
              f"{info.get('read', 0)} frames read, {len(de)} pothole boxes, {info['wall_s']:.0f} s")
        check("error" not in info, f"session {session}: reader " + info.get("error", "ran to the end"))
        check(info.get("opened", False), f"session {session}: OpenCV opened the video")
        check(info.get("backwards", 1) == 0, f"session {session}: {info.get('backwards')} frame times going backwards")
        check(info.get("bad_frames", 1) == 0, f"session {session}: {info.get('bad_frames')} bad frames")
        check(frames_match_header(info.get("read", 0), info.get("frames_header", 0)),
              f"session {session}: {info.get('read', 0)} frames read, header says {info.get('frames_header')}")
        check(shape[1] > shape[0], f"session {session}: upright frame is portrait {shape}")
        check(sky, f"session {session}: sky brighter than road after turning (top third "
                   f"{sum(info.get('top_means', [0])) / max(len(info.get('top_means', [])), 1):.0f}, bottom third "
                   f"{sum(info.get('bottom_means', [0])) / max(len(info.get('bottom_means', [])), 1):.0f})")
        if session in TURN_06D_SIDEWAYS:
            check(turn != "none", f"session {session}: turn {turn} agrees with 06d (sideways)")
        if session in TURN_06D_PORTRAIT:
            check(turn == "none", f"session {session}: turn {turn} agrees with 06d (upright)")
        check(length_matches(info.get("last_t", 0.0), SESSION_LENGTH[session]),
              f"session {session}: video {info.get('last_t')} s, IMU {SESSION_LENGTH[session]} s (within {LENGTH_TOL_S} s)")
        session_rows.append(dict(session=session, source=source, mb=round(mb), fps_header=round(info.get("fps", 0), 3),
                                 frames_header=info.get("frames_header", ""), frames_read=info.get("read", 0),
                                 last_t=info.get("last_t", ""), imu_length_s=SESSION_LENGTH[session],
                                 backwards=info.get("backwards", ""), bad_frames=info.get("bad_frames", ""),
                                 turn=turn, width=shape[0], height=shape[1], boxes=len(de),
                                 boxes_030=sum(r["conf"] >= 0.30 for r in de), wall_s=info["wall_s"]))
        # rewritten after every session, so a stopped run keeps the finished ones
        write_csv(OUT / "frames_11.csv", all_frames, FRAME_FIELDS)
        write_csv(OUT / "detections_11.csv", all_dets, DET_FIELDS)
        write_csv(OUT / "sessions_11.csv", session_rows, list(session_rows[0]))

    done = {r["session"] for r in session_rows}
    check(done == set(RUN_SESSIONS), f"{len(done)} of {len(RUN_SESSIONS)} sessions finished")
    summary = dict(script="11", best_pt_sha256=sha, conf_floor=DETECT_FLOOR, imgsz=DETECT_IMGSZ,
                   road_band=[ROAD_TOP, ROAD_BOTTOM], gpu=gpu_name, opencv=cv2.__version__,
                   ultralytics=ultralytics.__version__, sessions=session_rows,
                   frames=len(all_frames), boxes=len(all_dets),
                   wall_min=round((time.time() - t_all) / 60, 1), problems=problems,
                   labels="boxes and frame times Measured; conf floor, length tolerance Assumed")
    (OUT / "summary_11.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\n\nSUMMARY (11)  [RoadSens-4M; no video frames saved]")
    print(f"YOLO11s {sha[:16]}  imgsz {DETECT_IMGSZ}  boxes kept from conf {DETECT_FLOOR}  {gpu_name}  "
          f"{(time.time() - t_all) / 60:.1f} min")
    print(f"{'sess':>4} {'MB':>5} {'frames':>7} {'video s':>8} {'IMU s':>7} {'turn':>5} {'size':>11} "
          f"{'boxes>=0.10':>11} {'boxes>=0.30':>11} {'wall s':>6}")
    for r in session_rows:
        print(f"{r['session']:>4} {r['mb']:>5} {r['frames_read']:>7} {r['last_t']:>8} {r['imu_length_s']:>7} "
              f"{r['turn']:>5} {r['width']:>5}x{r['height']:<5} {r['boxes']:>11} {r['boxes_030']:>11} {r['wall_s']:>6}")
    print(f"\nTotal {len(all_frames)} frames, {len(all_dets)} boxes")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print(f"Files saved in {OUT}")
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

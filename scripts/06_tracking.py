# ---------------------------------------------------------------------------
# IRAT major project | Phase 2 (tracking) | Tier 1 | script 06 (laptop), version 3
#
# WHAT IT DOES
#   Turns per-frame pothole boxes into pothole tracks and scores them against the hand labels.
#   1. Reads the boxes saved by the Kaggle pass (scripts/kaggle/06e_tracking_detect.py) and joins
#      its frames to 06d's frame_times.csv on (clip, frame): same frames, same times.
#   2. Tracker: ByteTrack-style (irat/tracking.py). Tracks start and continue on boxes at conf 0.30
#      (YOLO_CONF; no weaker boxes, run 1 showed no gain from them). A track counts once matched
#      on a second frame; it ends after 30 frames (about 1 s) unmatched.
#   3. Settings are chosen by this script on T1 and T2 ONLY, from the list SETTINGS (simplest
#      first): smallest missed sure + false tracks + duplicate tracks, a tie goes to the earlier
#      setting. choose_setting refuses test clips. The chosen setting is then run once on all clips.
#   4. Match: a track belongs to a labelled pothole if its time span overlaps first_s..last_s
#      (widened by 0.25 s, one sheet tile) and its place agrees (left / centre / right third; rule
#      "majority" = most of its boxes, "any" = any of its boxes). Several candidates: longest
#      overlap, then sure, then earlier. A track on an UNSURE pothole is neither a hit nor a false
#      track. G1 has no potholes, so every G1 track is false. A track that ends before the car
#      reaches the pothole still counts (only overlap is needed, 06c).
#   5. Per clip and for X1-X6 together: sure potholes caught / missed, false tracks, duplicate
#      tracks per caught pothole, count error (tracks - sure; "outside" = distance from the range
#      sure .. sure + unsure). Baseline: count by adding up per-frame boxes at conf 0.30.
#      Sensitivity: the same with place ignored (time only).
#
# VERSION 2 (14 Dec 2026, after run 1 = commit fdeff58f, results/phase2_06/)
#   Run 1 (pre-set rules, LOW tuned 0.10-0.30) caught 27 of 68 sure potholes in X1-X6. On T1+T2
#   only: the weak-box step made no difference (cost 44-47 for every LOW), so LOW = 0.30. Most
#   duplicate tracks run at the same time on one pothole (19 of 24 on T1+T2), and in 139 of 298
#   box pairs one box lies more than 70% inside the other: the detector's IoU filter keeps a
#   small box inside a big one. New option: drop such a box before tracking (INSIDE_FRAC 0.7,
#   [Assumed], not tuned). Also tried: place rule "any", confirmation within 5 frames. The X clips
#   are seen for the second time in this run; report both runs.
#
# VERSION 3 (14 Dec 2026)
#   Look at run 2's 35 missed potholes: some had strong boxes that were never confirmed, because a
#   pothole close to the car jumps too far between two frames. Added six easier ways to confirm a
#   new track (looser overlap, grown boxes, up to 3 frames apart), chosen on T1+T2 only as before.
#   None beat run 2's setting there (cost 39-46 against 38), so the tracker is unchanged and the
#   X1-X6 numbers repeat run 2. They are for diagnosis only, not a new test result.
#
# IMAGE SIZE CHECK (14 Dec 2026)
#   --imgsz 960 reads the boxes of the 960 Kaggle pass (06e\phase2_06e_960\) and writes to
#   results\phase2_06_imgsz960\. Rule fixed BEFORE the run: 960 is kept only if its best T1+T2
#   cost is below 38 (the 640 cost) AND G1 stays at 0 tracks. X1-X6 are printed for diagnosis
#   only, never used to decide.
#
# HOW TO RUN (laptop, from D:\irat-major)
#   06e Output must be unzipped to data\processed\roadsens4m_check\06e\ (CSVs in ...\phase2_06e\).
#   .venv\Scripts\python scripts\06_tracking.py
#   Image size check: .venv\Scripts\python scripts\06_tracking.py --imgsz 960
#   Tests: .venv\Scripts\python -m pytest -q tests\test_tracking.py
#
# EXPECTED
#   Join checks OK, settings table for T1+T2 with 11 rows and "inside filter + any third" chosen
#   (cost 38), per-clip table, X1-X6 totals (33 of 68 sure caught, as run 2), G1 0 tracks, then
#   ALL CHECKS PASSED.
#   Output: results\phase2_06_run3\ (runs 1 and 2 are left as they are). Under a minute.
#
# PASTE BACK
#   Everything from "SUMMARY" to the end, or the first error with the 20 lines above it.
# ---------------------------------------------------------------------------
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config                                   # noqa: E402
from irat import tracking as tk                            # noqa: E402

# ---------------- settings ----------------
IMGSZ = 640                                 # detector image size of the boxes; --imgsz 960 for the size check
if "--imgsz" in sys.argv:
    IMGSZ = int(sys.argv[sys.argv.index("--imgsz") + 1])
DET_DIR = config.PROCESSED / "roadsens4m_check" / "06e" / ("phase2_06e" if IMGSZ == 640 else f"phase2_06e_{IMGSZ}")
FRAME_TIMES_06D = [config.PROCESSED / "roadsens4m_check" / "06d" / d / "frame_times.csv"
                   for d in ("phase2_06d", "phase2_06d_v2")]
LABELS = config.REFERENCE / "tracking_labels.csv"
CLIPS_CSV = config.REFERENCE / "tracking_clips.csv"
OUT = config.RESULTS / ("phase2_06_run3" if IMGSZ == 640 else f"phase2_06_imgsz{IMGSZ}")
COST_640 = 38                               # best T1+T2 cost at imgsz 640 (runs 2 and 3)

HIGH = config.YOLO_CONF                     # tracks start AND continue at 0.30 (no weak-box step)
LOW = HIGH
INSIDE_FRAC = 0.7                           # drop a box more than 70% inside a stronger box [Assumed]
# Tried on T1 + T2 only, simplest first: (name, drop boxes inside others, place rule, confirm within
# frames, largest 1 - IoU for a new track's second box, how much boxes are grown for that match)
SETTINGS = [("run 1 rules", False, "majority", 1, 0.7, 0.0),
            ("any third", False, "any", 1, 0.7, 0.0),
            ("confirm within 5", False, "majority", 5, 0.7, 0.0),
            ("inside filter", True, "majority", 1, 0.7, 0.0),
            ("inside filter + any third", True, "any", 1, 0.7, 0.0),     # chosen in run 2
            # run 3: the above "inside + any" with an easier way to confirm a new track
            ("new overlap 0.2", True, "any", 1, 0.8, 0.0),
            ("new overlap 0.1", True, "any", 1, 0.9, 0.0),
            ("new confirm within 3", True, "any", 3, 0.7, 0.0),
            ("grown boxes 0.25", True, "any", 1, 0.7, 0.25),
            ("grown boxes 0.5", True, "any", 1, 0.7, 0.5),
            ("new overlap 0.1 + within 3", True, "any", 3, 0.9, 0.0)]
MAX_LOST = 30                               # frames (about 1 s at 30 fps), ByteTrack default [Assumed]
TOL_S = 0.25                                # label span widened by one sheet tile [Assumed]
TIME_TOL_JOIN = 0.002                       # s, 06e vs 06d frame time
EXPECT_SURE_TEST, EXPECT_UNSURE_TEST = 68, 71   # currenttask.md, hand labels X1-X6
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def load_06e_module():
    spec = importlib.util.spec_from_file_location("s06e", ROOT / "scripts" / "kaggle" / "06e_tracking_detect.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)


# ---------------- joins and label checks (tested in tests/test_tracking.py) ----------------
def check_labels(labels, clips):
    """List of problems with the hand labels (empty = fine). clips: {clip: (session, use, start, end)}."""
    bad, seen = [], set()
    for r in labels:
        c = r["clip"]
        if c not in clips:
            bad.append(f"{r['pothole_id']}: unknown clip {c}")
            continue
        s, use, a, b = clips[c]
        if int(r["session"]) != s:
            bad.append(f"{r['pothole_id']}: session {r['session']} but clip {c} is session {s}")
        if not r["pothole_id"].startswith(c + "-"):
            bad.append(f"{r['pothole_id']}: id does not start with {c}-")
        if r["pothole_id"] in seen:
            bad.append(f"{r['pothole_id']}: repeated")
        seen.add(r["pothole_id"])
        f, l = float(r["first_s"]), float(r["last_s"])
        if not a - 1e-6 <= f <= l <= b + 1e-6:
            bad.append(f"{r['pothole_id']}: {f}-{l} s outside clip {a}-{b} s or ends before it starts")
        if r["place"] not in tk.PLACES:
            bad.append(f"{r['pothole_id']}: place {r['place']!r}")
        if r["sure"] not in ("yes", "no"):
            bad.append(f"{r['pothole_id']}: sure {r['sure']!r}")
        if use == "test_good_road":
            bad.append(f"{r['pothole_id']}: a pothole on the good-road clip")
    return bad


def join_frames(frames_06e, times_06d, tol=TIME_TOL_JOIN):
    """Compare 06e frames with 06d frame times on (clip, frame). Returns (only_06e, only_06d, time_off)."""
    a = {(r["clip"], int(r["frame"])): float(r["t"]) for r in frames_06e}
    b = {(r["clip"], int(r["frame"])): float(r["t"]) for r in times_06d}
    only_a = sorted(set(a) - set(b))
    only_b = sorted(set(b) - set(a))
    off = sorted(k for k in set(a) & set(b) if abs(a[k] - b[k]) > tol)
    return only_a, only_b, off


def clip_frames(frames_06e, dets, clip):
    """[(frame, t, [(box, conf), ...]), ...] in frame order for one clip, frames with no box included.
    Raises if a box is on a frame that is not in the frame list."""
    fr = sorted((int(r["frame"]), float(r["t"])) for r in frames_06e if r["clip"] == clip and r["ok"] == "1")
    boxes = {}
    for d in dets:
        if d["clip"] == clip:
            boxes.setdefault(int(d["frame"]), []).append(
                ((float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"])), float(d["conf"])))
    known = {f for f, _ in fr}
    stray = sorted(set(boxes) - known)
    if stray:
        raise ValueError(f"{clip}: boxes on frames not in the frame list: {stray[:5]}")
    return [(f, t, boxes.get(f, [])) for f, t in fr]


def run_clip(frames, potholes, width, low=LOW, use_place=True, inside=False, place_rule="majority",
             confirm_within=1, match_new=0.7, new_buffer=0.0):
    if inside:
        frames = [(f, t, tk.drop_inside(d, INSIDE_FRAC)) for f, t, d in frames]
    tracks = tk.bytetrack(frames, high=HIGH, low=low, max_lost=MAX_LOST, confirm_within=confirm_within,
                          match_new=match_new, new_buffer=new_buffer)
    for tr in tracks:
        tr["place"] = tk.track_place(tr["boxes"], width)
        tr["places"] = tk.track_places(tr["boxes"], width)
    assigned = tk.assign(tracks, potholes, tol=TOL_S, use_place=use_place, place_rule=place_rule)
    return tracks, assigned, tk.score_clip(tracks, potholes, assigned)


def num(x):
    return "-" if x is None else f"{x:.2f}"


def pct(x):
    return "-" if x is None else f"{100 * x:.0f}%"


def main():
    t_start = time.time()
    m06e = load_06e_module()

    # ---- clip list
    clip_rows = read_csv(CLIPS_CSV)
    clips = {r["clip"]: (int(r["session"]), r["use"], float(r["start_s"]), float(r["end_s"])) for r in clip_rows}
    check([(c, *v) for c, v in clips.items()] == [tuple(c) for c in m06e.CLIPS],
          f"clip list: tracking_clips.csv = 06e CLIPS ({len(clips)} clips)")
    uses = {c: v[1] for c, v in clips.items()}
    tuning = [c for c in clips if uses[c] == "tuning"]
    tests = [c for c in clips if uses[c] == "test"]
    good = [c for c in clips if uses[c] == "test_good_road"]
    check(tuning == ["T1", "T2"] and len(tests) == 6 and good == ["G1"], f"tuning {tuning}, test {tests}, good road {good}")
    check(not {clips[c][0] for c in tuning} & {clips[c][0] for c in tests + good},
          "tuning session is not a test session")

    # ---- labels
    labels = read_csv(LABELS)
    bad = check_labels(labels, clips)
    check(not bad, f"hand labels: {len(labels)} rows" + ("" if not bad else " - " + "; ".join(bad[:5])))
    pot = {c: [dict(pothole_id=r["pothole_id"], first_s=float(r["first_s"]), last_s=float(r["last_s"]),
                    place=r["place"], sure=r["sure"] == "yes") for r in labels if r["clip"] == c] for c in clips}
    n_sure = sum(p["sure"] for c in tests for p in pot[c])
    n_unsure = sum(not p["sure"] for c in tests for p in pot[c])
    check((n_sure, n_unsure) == (EXPECT_SURE_TEST, EXPECT_UNSURE_TEST),
          f"X1-X6: {n_sure} sure, {n_unsure} unsure (expected {EXPECT_SURE_TEST}, {EXPECT_UNSURE_TEST})")

    # ---- boxes from Kaggle, joined to 06d frame times
    for p in [DET_DIR / "frames_06e.csv", DET_DIR / "detections_06e.csv", *FRAME_TIMES_06D]:
        if not p.exists():
            sys.exit(f"Missing {p}. Run 06e on Kaggle and unzip its Output to {DET_DIR.parent}.")
    frames = read_csv(DET_DIR / "frames_06e.csv")
    dets = read_csv(DET_DIR / "detections_06e.csv")
    times = [r for p in FRAME_TIMES_06D for r in read_csv(p)]
    times = [r for r in times if r["clip"] in clips]
    # 06d v1 also holds clips that were redrawn later (X2, X5 of sessions 90 and 97 failed there; no rows)
    only_e, only_d, off = join_frames(frames, times)
    check(not only_e and not only_d and not off,
          f"06e frames vs 06d frame_times: {len(frames)} vs {len(times)} rows, {len(only_e)} only in 06e, "
          f"{len(only_d)} only in 06d, {len(off)} times differ by over {TIME_TOL_JOIN * 1000:.0f} ms")
    check(all(r["ok"] == "1" for r in frames), f"{sum(r['ok'] != '1' for r in frames)} frames that did not decode")
    widths = {int(r["band_w"]) for r in frames if r["ok"] == "1"}
    check(widths == {2160}, f"band width {sorted(widths)} px (2160 expected)")
    width = 2160
    sha = json.loads((DET_DIR / "summary_06e.json").read_text()).get("best_pt_sha256", "") \
        if (DET_DIR / "summary_06e.json").exists() else ""
    check(sha.startswith("1a7dff2e2b086ad0"), f"boxes from best.pt {sha[:16] or '(no summary_06e.json)'}")
    size = json.loads((DET_DIR / "summary_06e.json").read_text()).get("imgsz") \
        if (DET_DIR / "summary_06e.json").exists() else None
    check(size == IMGSZ, f"boxes made at imgsz {size} (this run expects {IMGSZ})")
    floor = min((float(d["conf"]) for d in dets), default=1.0)
    check(floor <= LOW + 1e-9, f"lowest saved conf {floor:.3f} (tracker uses boxes from {LOW})")
    per_clip = {c: clip_frames(frames, dets, c) for c in clips}

    # ---- choose the setting on T1 + T2 only
    results, tune_rows = {}, []
    for name, inside, rule, cw, mn, buf in SETTINGS:
        results[name] = {c: run_clip(per_clip[c], pot[c], width, inside=inside, place_rule=rule,
                                     confirm_within=cw, match_new=mn, new_buffer=buf)[2] for c in tuning}
        tot = tk.add_up(list(results[name].values()))
        tune_rows.append(dict(setting=name, inside_filter=inside, place_rule=rule, confirm_within=cw,
                              match_new=mn, new_buffer=buf,
                              **{k: tot[k] for k in ("sure", "caught_sure", "missed_sure", "false_tracks",
                                                     "duplicate_tracks", "tracks", "tracks_on_unsure")},
                              cost=tk.tuning_cost(tot)))
    chosen, cost = tk.choose_setting(results, uses)
    _, inside, rule, cw, mn, buf = next(x for x in SETTINGS if x[0] == chosen)
    try:                                     # the guard itself: a test clip must be refused
        tk.choose_setting({"x": {"X1": results[SETTINGS[0][0]]["T1"]}}, uses)
        check(False, "choose_setting accepted a test clip")
    except ValueError:
        check(True, "choose_setting refuses test clips")

    # ---- all clips with the chosen setting, once
    track_rows, pothole_rows, rows = [], [], []
    scores, scores_time_only = {}, {}
    for c in clips:
        kw = dict(inside=inside, place_rule=rule, confirm_within=cw)
        tracks, assigned, s = run_clip(per_clip[c], pot[c], width, **kw)
        _, _, s2 = run_clip(per_clip[c], pot[c], width, use_place=False, **kw)
        scores[c], scores_time_only[c] = s, s2
        sure_ids = {p["pothole_id"] for p in pot[c] if p["sure"]}
        for tr in tracks:
            pid = assigned[tr["id"]]
            kind = "false" if pid is None else ("sure" if pid in sure_ids else "unsure")
            track_rows.append(dict(clip=c, track=tr["id"], t0=round(tr["t0"], 3), t1=round(tr["t1"], 3),
                                   frames=tr["frames"], max_conf=round(tr["max_score"], 4), place=tr["place"],
                                   places=" ".join(p for p in tk.PLACES if p in tr["places"]),
                                   pothole_id=pid or "", kind=kind))
        for p in pot[c]:
            n = sum(1 for v in assigned.values() if v == p["pothole_id"])
            pothole_rows.append(dict(clip=c, pothole_id=p["pothole_id"], sure="yes" if p["sure"] else "no",
                                     first_s=p["first_s"], last_s=p["last_s"], place=p["place"], tracks=n,
                                     caught="yes" if n else "no"))
        base = tk.baseline_count([[s_ for _, s_ in d] for _, _, d in per_clip[c]], HIGH)
        rows.append(dict(clip=c, use=uses[c], setting=chosen, **s, baseline_count=base,
                         baseline_error=base - s["sure"], baseline_error_rel=tk.ratio(base - s["sure"], s["sure"])))
        check(len({tr["id"] for tr in tracks}) == len(tracks), f"{c}: track ids unique")
    check(all(r["kind"] == "false" for r in track_rows if r["clip"] in good),
          f"G1: all {sum(r['clip'] in good for r in track_rows)} tracks counted as false")
    for c in clips:
        s = scores[c]
        check(s["caught_sure"] + s["missed_sure"] == s["sure"]
              and s["false_tracks"] + s["tracks_on_sure"] + s["tracks_on_unsure"] == s["tracks"],
              f"{c}: counts add up")

    tot_x = tk.add_up([scores[c] for c in tests])
    tot_x2 = tk.add_up([scores_time_only[c] for c in tests])
    base_x = sum(r["baseline_count"] for r in rows if r["clip"] in tests)
    check(tot_x["sure"] == EXPECT_SURE_TEST, f"X1-X6 sure in the score = {tot_x['sure']}")

    # ---- outputs
    write_csv(OUT / "settings_06.csv", tune_rows, list(tune_rows[0]))
    clip_fields = ["clip", "use", "setting", "sure", "unsure", "tracks", "caught_sure", "missed_sure", "recall",
                   "false_tracks", "tracks_on_sure", "tracks_on_unsure", "duplicate_tracks", "duplicates_per_caught",
                   "count_error", "count_error_rel", "outside_range", "baseline_count", "baseline_error",
                   "baseline_error_rel"]
    write_csv(OUT / "clips_06.csv", rows, clip_fields)
    write_csv(OUT / "tracks_06.csv", track_rows, list(track_rows[0]) if track_rows else ["clip"])
    write_csv(OUT / "potholes_06.csv", pothole_rows, list(pothole_rows[0]))
    summary = dict(script="06", version=3, high=HIGH, low=LOW, inside_frac=INSIDE_FRAC, settings=SETTINGS,
                   setting_chosen=chosen, tuning_cost=cost, max_lost=MAX_LOST,
                   tol_s=TOL_S, best_pt_sha256=sha, clips=rows, test_total=tot_x, test_total_time_only=tot_x2,
                   test_baseline_count=base_x, problems=problems,
                   labels=("counts Measured against hand labels (one labeller); setting chosen on T1+T2; "
                           "X1-X6 are for diagnosis only, not a new test (runs 1 and 2: results/phase2_06, phase2_06_run2); "
                           "MAX_LOST, TOL_S, INSIDE_FRAC and tuning cost Assumed"))
    (OUT / "summary_06.json").write_text(json.dumps(summary, indent=2, default=str))

    # ---- print
    print("\n\nSUMMARY (06, version 3)  [Measured on RoadSens-4M clips vs hand labels; settings marked Assumed]")
    print(f"tracker: boxes from {HIGH}, {MAX_LOST} frames lost max, label tolerance {TOL_S} s, inside filter {INSIDE_FRAC}")
    print("settings tried (T1+T2 only):")
    print(f"{'setting':<26} {'caught':>6} {'missed':>6} {'false':>5} {'dup':>4} {'tracks':>6} {'on unsure':>9} {'cost':>5}")
    for r in tune_rows:
        print(f"{r['setting']:<26} {r['caught_sure']:>6} {r['missed_sure']:>6} {r['false_tracks']:>5} "
              f"{r['duplicate_tracks']:>4} {r['tracks']:>6} {r['tracks_on_unsure']:>9} {r['cost']:>5}")
    print(f"chosen: {chosen}  (X1-X6 below are for diagnosis only, not a new test)")
    print(f"\n{'clip':<4} {'sure':>4} {'uns':>4} {'caught':>6} {'recall':>6} {'false':>5} {'dup':>4} {'dup/caught':>10} "
          f"{'tracks':>6} {'cnt err':>7} {'outside':>7} {'baseline':>8}")
    for r in rows:
        print(f"{r['clip']:<4} {r['sure']:>4} {r['unsure']:>4} {r['caught_sure']:>6} {pct(r['recall']):>6} "
              f"{r['false_tracks']:>5} {r['duplicate_tracks']:>4} "
              f"{num(r['duplicates_per_caught']):>10} "
              f"{r['tracks']:>6} {r['count_error']:>+7} {r['outside_range']:>7} {r['baseline_count']:>8}")
    t = tot_x
    print(f"\nX1-X6 together: sure caught {t['caught_sure']} of {t['sure']} ({pct(t['recall'])}), missed {t['missed_sure']}, "
          f"false tracks {t['false_tracks']}, duplicate tracks {t['duplicate_tracks']} "
          f"({num(t['duplicates_per_caught'])} per caught pothole), "
          f"tracks on unsure {t['tracks_on_unsure']}")
    print(f"  count: {t['tracks']} tracks vs {t['sure']} sure (range {t['sure']}-{t['sure'] + t['unsure']}), "
          f"error {t['count_error']:+d} ({pct(t['count_error_rel'])}); baseline (boxes added up) {base_x}, "
          f"error {base_x - t['sure']:+d} ({pct(tk.ratio(base_x - t['sure'], t['sure']))})")
    t2 = tot_x2
    print(f"  time only (place ignored): caught {t2['caught_sure']} of {t2['sure']}, false {t2['false_tracks']}, "
          f"duplicates {t2['duplicate_tracks']}")
    g = scores["G1"]
    print(f"G1 (good road, 60 s): {g['tracks']} tracks, all false")
    if IMGSZ != 640:
        keep = cost[chosen] < COST_640 and g["tracks"] == 0
        print(f"IMAGE SIZE {IMGSZ}: best T1+T2 cost {cost[chosen]} vs {COST_640} at 640, G1 {g['tracks']} tracks "
              f"-> {'KEEP ' + str(IMGSZ) if keep else 'STAY AT 640'}")
    print(f"{time.time() - t_start:.1f} s")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print(f"Files saved in {OUT}")
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

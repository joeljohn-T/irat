import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import ordinary_roads as O
from irat import tracking as tk
from irat.label_files import FileProblem, read_table, sha256_text, write_table


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S06 = load("s06_for_59", "06_tracking.py")
S12 = load("s12_for_59", "12_fusion_tracks.py")
S16 = load("s16_for_59", "16_false_alarm_rate.py")

RULE = [
    "A pothole belongs to window [a, b) only if a <= last_s < b; every other labelled hole is context and never a hit or a miss.",
    "Setting 1 is the headline result: script 06 run 2, 'inside filter + any third', boxes of 0.30 and above, over the longer stretch (3 s before and after, cut at the video ends).",
    "Setting 2 is the declared alternative, shown beside it and never put in its place: setting 1, then tracks merged when the boxes overlap by half of the smaller box in at least half of their shared frames, and a track needs 3 boxed frames.",
    "Tracks are matched to all labelled holes of the longer stretch, context included, tolerance 0.25 s, any third.",
    "Hit = a sure pothole of the window with at least one track; further tracks on it are duplicates.",
    "False alarm = a track whose last box time is in [a, b) and that matches no labelled hole. Tracks on unsure or context holes are neither.",
    "Hit rate = hits / sure potholes, and again with unsure holes counted as real.",
    "False alarms per km use the km driven from a to b: phone GPS position at a, every second after it and b, straight lines between fixes, steps over script 16's speed limit dropped; if the GPS starts or ends up to 1 s inside the window the distance is scaled to the full window. Script 16's own value, which misses part of a second at the edges, is given beside it.",
    "Never seen = a sure pothole of the window with no box of 0.30 or above anywhere in the road band from first_s to last_s; also given for its own third only.",
    "95% intervals: the 10 drives are drawn again with replacement.",
    "Whole drives (setting 1 only): the windows stand for all time outside the X or G1 clip of their drive, the clip stands for itself.",
]
CODE = ["scripts/59_ordinary_roads.py", "irat/label_files.py", "irat/tracking.py", "irat/ordinary_roads.py", "scripts/06_tracking.py", "scripts/12_fusion_tracks.py", "scripts/16_false_alarm_rate.py"]
DIFF_FIELDS = ["clip", "session", "kind", "in_window"] + [f"{k}_{i}" for i in (1, 2) for k in ("pothole_id", "first_s", "last_s", "place", "sure", "note")] + ["decision"]
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def stop_if(bad, head):
    if bad:
        raise FileProblem(head + "\n  " + "\n  ".join(bad))


def windows():
    return O.read_windows(read_table(C.RW_WINDOWS, O.WINDOW_FIELDS))


def labels(path, wins):
    holes, bad = O.read_labels(read_table(path, O.LABEL_FIELDS), wins, Path(path).name)
    stop_if(bad, f"{path} is not ready:")
    return holes


def now_lock():
    boxes = [C.RO_BOXES / f for f in ("frames_11.csv", "detections_11.csv", "summary_11.json")]
    gps = [S16.SENSOR_DIR / f"{s}.csv" for s in C.RW_SESSIONS]
    old = [C.RO_CLIP_RESULTS / "clips_06.csv", C.RO_CLIP_RESULTS / "potholes_06.csv", C.REFERENCE / "tracking_clips.csv"]
    stop_if([str(p) for p in boxes + gps + old if not p.exists()], "Missing files (the GPS files come from  scripts\\06b_roadsens_check.py labels ):")
    return dict(rule=RULE, setting=next(list(x) for x in S06.SETTINGS if x[0] == C.RO_SETTING), high=S06.HIGH, low=S06.LOW, inside=S06.INSIDE_FRAC, max_lost=S06.MAX_LOST, tol_s=C.RO_TOL_S,
                merge=[C.RO_MERGE_BOX_SHARE, C.RO_MERGE_FRAME_SHARE, C.RO_MIN_BOXES], bootstrap=[C.RO_BOOT_RUNS, C.RO_BOOT_SEED, C.RO_CONF], labels_sha256=sha256_text(C.RW_LABELS),
                windows_sha256=sha256_text(C.RW_WINDOWS), boxes_sha256={p.name: sha256_text(p) for p in boxes}, gps_sha256={p.name: sha256_text(p) for p in gps}, old_clips_sha256={p.name: sha256_text(p) for p in old},
                code_sha256={f: sha256_text(ROOT / f) for f in CODE})


def lock_file():
    return C.RO_RESULTS / "lock_59.json"


def differences(old, new):
    return [k for k in new if old.get(k) != new[k]]


def stage_check(path):
    wins = windows()
    holes = labels(path, wins)
    print(f"OK       {Path(path).name}: all {len(wins)} windows labelled")
    inside = [h for w, v in holes.items() for h in v if O.owns(h, wins[w]["a"], wins[w]["b"])]
    print("\nSUMMARY (59 check)  [Measured by eye]")
    print(f"{sum(map(len, holes.values()))} rows; in the windows {sum(h['sure'] for h in inside)} sure and {sum(not h['sure'] for h in inside)} unsure; {sum(not v for v in holes.values())} windows marked none")
    print(f"SHA-256 {sha256_text(path)}")


def stage_lock():
    labels(C.RW_LABELS, windows())
    new = now_lock()
    path = lock_file()
    if path.exists():
        diff = differences(json.loads(path.read_text(encoding="utf-8")), new)
        if not diff:
            print(f"OK       the lock is already there and nothing changed: {path}")
            return
        if (C.RO_RESULTS / "rates_59.csv").exists():
            raise FileProblem(f"The windows were already scored and these parts changed since: {diff}. The lock stays as it is. Ask before you go on.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(new, written_utc=datetime.now(timezone.utc).isoformat(timespec="seconds")), indent=2), encoding="utf-8")
    print(f"OK       lock written: {path}")
    print(f"labels SHA-256 {new['labels_sha256']}")


def distance(session, a, b):
    if session not in distance.saved:
        distance.saved[session] = S16.read_gps(session)
    fixes = S16.per_second(distance.saved[session], a, b)
    short, _ = S16.distance_km(fixes)
    km, dropped = O.driven_km(distance.saved[session], a, b, S16.distance_km)
    check(len(fixes) >= 0.9 * (b - a) and dropped == 0 and km > 0, f"session {session} {a}-{b} s: {len(fixes)} GPS seconds, {km:.3f} km ({short:.3f} by script 16), {dropped} steps dropped")
    return dict(km=km, km_script_16=short)


distance.saved = {}


def track_stretch(frames, holes, width):
    _, inside, rule, within, new, grown = next(x for x in S06.SETTINGS if x[0] == C.RO_SETTING)
    tracks, assigned, _ = S06.run_clip(frames, holes, width, inside=inside, place_rule=rule, confirm_within=within, match_new=new, new_buffer=grown)
    for t in tracks:
        t["at"] = O.frames_of(t, frames)
    fewer = O.merge_tracks(tracks, C.RO_MERGE_BOX_SHARE, C.RO_MERGE_FRAME_SHARE, C.RO_MIN_BOXES)
    return [("setting 1", tracks, assigned), ("setting 2", fewer, tk.assign(fewer, holes, tol=C.RO_TOL_S, use_place=True, place_rule=rule))]


def clip_rows():
    clips = {r["clip"]: r for r in read_table(C.REFERENCE / "tracking_clips.csv", ["clip", "session", "start_s", "end_s"])}
    done = {r["clip"]: r for r in read_table(C.RO_CLIP_RESULTS / "clips_06.csv", ["clip", "sure", "unsure", "caught_sure", "duplicate_tracks", "false_tracks"])}
    holes = read_table(C.RO_CLIP_RESULTS / "potholes_06.csv", ["clip", "caught"])
    out = {}
    for c in C.RO_TEST_CLIPS:
        s, a, b = int(clips[c]["session"]), float(clips[c]["start_s"]), float(clips[c]["end_s"])
        r = {k: int(done[c][k]) for k in ("sure", "unsure", "caught_sure", "duplicate_tracks", "false_tracks")}
        out[s] = dict(sure=r["sure"], hits=r["caught_sure"], duplicates=r["duplicate_tracks"], real=r["sure"] + r["unsure"], hits_real=sum(h["clip"] == c and h["caught"] == "yes" for h in holes),
                      false_alarms=r["false_tracks"], **distance(s, a, b), seconds=b - a)
    return out


def text(x):
    return "-" if x is None else f"{x:.3f}"


def stage_score():
    wins = windows()
    holes = labels(C.RW_LABELS, wins)
    if not lock_file().exists():
        raise FileProblem("There is no lock yet. Run  scripts\\59_ordinary_roads.py lock  first.")
    diff = differences(json.loads(lock_file().read_text(encoding="utf-8")), now_lock())
    stop_if(diff, "These parts changed after the lock was written, nothing was scored:")
    check(True, "labels, windows, boxes, code and rule are the locked ones")
    check(S06.TOL_S == C.RO_TOL_S and S06.HIGH == S06.LOW == 0.30, "tracker starts and goes on at 0.30, tolerance 0.25 s")
    about = json.loads((C.RO_BOXES / "summary_11.json").read_text(encoding="utf-8"))
    check(about["best_pt_sha256"].startswith(C.YOLO11S_SHA_PREFIX) and about["imgsz"] == 640, f"boxes from YOLO11s {about['best_pt_sha256'][:16]} at {about['imgsz']}")
    drives = sorted({w["session"] for w in wins.values()})
    check(tuple(drives) == C.RW_SESSIONS, f"{len(drives)} drives")
    frame_rows = [r for r in S12.read_csv(C.RO_BOXES / "frames_11.csv") if int(r["session"]) in drives]
    box_rows = [r for r in S12.read_csv(C.RO_BOXES / "detections_11.csv") if int(r["session"]) in drives]
    frames, boxes, widths, bad = S12.group_by_session(frame_rows, box_rows)
    check(set(widths.values()) == {C.RS_DEMO_FRAME[0]} and not bad and sorted(frames) == drives, f"frames of {len(frames)} drives, band width {sorted(set(widths.values()))}, {sum(bad.values())} bad frames")
    lengths = {s: v[-1][1] for s, v in frames.items()}

    rows, track_rows, hole_rows = [], [], []
    for w, win in wins.items():
        s, a, b = win["session"], win["a"], win["b"]
        stretch = [f for f in S12.frame_list(frames[s], boxes.get(s, {})) if win["lo"] - 1e-9 <= f[1] < win["hi"] - 1e-9]
        km = distance(s, a, b)
        check(bool(stretch) and stretch[0][1] - win["lo"] < 0.1 and win["hi"] - stretch[-1][1] < 0.1, f"{w}: frames cover {win['lo']}-{win['hi']} s")
        seen = O.never_seen(stretch, holes[w], a, b, widths[s], S06.HIGH)
        unseen = dict(no_box=sum(x for x, _ in seen.values()), no_box_in_third=sum(x for _, x in seen.values()))
        for name, tracks, assigned in track_stretch(stretch, holes[w], widths[s]):
            rows.append(dict(clip=w, session=s, setting=name, **O.score_window(tracks, holes[w], assigned, a, b), **unseen, **km, seconds=b - a))
            sure = {h["pothole_id"]: h["sure"] for h in holes[w]}
            mine = {h["pothole_id"] for h in holes[w] if O.owns(h, a, b)}
            for t in tracks:
                p = assigned[t["id"]]
                kind = ("false" if a <= t["t1"] < b else "outside") if p is None else ("" if p in mine else "context ") + ("sure" if sure[p] else "unsure")
                track_rows.append(dict(setting=name, clip=w, track=t["id"], t0=round(t["t0"], 3), t1=round(t["t1"], 3), frames=t["frames"], pothole_id=p or "", kind=kind))
            for h in holes[w]:
                n = sum(p == h["pothole_id"] for p in assigned.values())
                hole_rows.append(dict(setting=name, clip=w, pothole_id=h["pothole_id"], sure="yes" if h["sure"] else "no", in_window="yes" if h["pothole_id"] in mine else "context", tracks=n, no_box="yes" if seen.get(h["pothole_id"], (0, 0))[0] else "", no_box_in_third="yes" if seen.get(h["pothole_id"], (0, 0))[1] else ""))

    rates, per_drive = [], []
    for name in ("setting 1", "setting 2"):
        drive = O.by_drive([r for r in rows if r["setting"] == name])
        rates += O.rate_table(drive, C.RO_BOOT_RUNS, C.RO_BOOT_SEED, C.RO_CONF, name, "windows")
        per_drive += [dict(table="windows", setting=name, session=s, **d) for s, d in drive.items()]
    first = O.by_drive([r for r in rows if r["setting"] == "setting 1"])
    whole = O.whole_drives(first, clip_rows(), lengths)
    rates += O.rate_table(whole, C.RO_BOOT_RUNS, C.RO_BOOT_SEED, C.RO_CONF, "setting 1", "whole drives")
    per_drive += [dict(table="whole drives", setting="setting 1", session=s, **d) for s, d in whole.items()]

    out = C.RO_RESULTS
    write_table(out / "windows_59.csv", rows, ["clip", "session", "setting"] + O.SUMS + O.SEEN)
    write_table(out / "drives_59.csv", per_drive, ["table", "setting", "session"] + O.SUMS + O.SEEN)
    write_table(out / "tracks_59.csv", track_rows, ["setting", "clip", "track", "t0", "t1", "frames", "pothole_id", "kind"])
    write_table(out / "potholes_59.csv", hole_rows, ["setting", "clip", "pothole_id", "sure", "in_window", "tracks", "no_box", "no_box_in_third"])
    write_table(out / "rates_59.csv", rates, list(rates[0]))
    (out / "summary_59.json").write_text(json.dumps(dict(script="59", labels_sha256=sha256_text(C.RW_LABELS), rates=rates, video_s=lengths, problems=problems,
                                                         labels="counts, km and rates Measured by eye labels and saved boxes; whole-drive table Estimated from the windows; tolerance and merge shares Assumed"), indent=2), encoding="utf-8")
    print("\n\nSUMMARY (59)  ordinary roads, 24 random windows")
    print("setting 1 is the headline result, setting 2 the declared alternative")
    print(f"labels SHA-256 {sha256_text(C.RW_LABELS)}")
    for table, tag in (("windows", "[Measured]"), ("whole drives", "[Estimated, weighted by drive time]")):
        print(f"\n{table} {tag}")
        print(f"{'setting':<10} {'rate':<40} {'top':>8} {'bottom':>8} {'value':>7} {'95% from':>9} {'to':>7}")
        for r in rates:
            if r["table"] == table:
                print(f"{r['setting']:<10} {r['rate']:<40} {r['top']:>8.2f} {r['bottom']:>8.2f} {text(r['value']):>7} {text(r['low']):>9} {text(r['high']):>7}")
                if r["draws_without_value"]:
                    print(f"           {r['draws_without_value']} of {C.RO_BOOT_RUNS} draws had nothing to divide by and were left out")
    for name in ("setting 1", "setting 2"):
        print(f"{name}: {sum(r['duplicates'] for r in rows if r['setting'] == name)} duplicate tracks on sure potholes")


def stage_compare(one, two):
    wins = windows()
    rows, f = O.compare_labels(labels(one, wins), labels(two, wins), wins)
    write_table(C.RO_RESULTS / "disagreements_59.csv", rows, DIFF_FIELDS)
    (C.RO_RESULTS / "agreement_59.json").write_text(json.dumps(dict(f, sha256=[sha256_text(one), sha256_text(two)]), indent=2), encoding="utf-8")
    n, m = f["all_labels"], f["in_window"]
    print("\nSUMMARY (59 compare)  [Measured by eye]")
    print(f"all labels:     {n['matched']} matched, {n['only_1']} only labeller 1, {n['only_2']} only labeller 2, agreement {text(f['agreement_all'])}")
    print(f"in the windows: {m['matched']} matched, {m['only_1']} only labeller 1, {m['only_2']} only labeller 2, agreement {text(f['agreement_in_window'])}")
    print(f"matched but sure against unsure: {n['sure_unsure']}; same sure or unsure {text(f['same_sure'])}, kappa {text(f['kappa_sure'])}")
    print(f"matched but one puts it in the window and one outside: {n['edge']}; windows empty for both: {f['windows_both_empty']} of {len(wins)}")
    print(f"{len(rows)} lines to settle: {C.RO_RESULTS / 'disagreements_59.csv'}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["check", "compare", "lock", "score"])
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()
    if len(a.files) > {"check": 1, "compare": 2}.get(a.stage, 0) or a.stage == "compare" and len(a.files) != 2:
        ap.error("compare needs two label files, check takes one, lock and score take none")
    try:
        if a.stage == "check":
            stage_check(a.files[0] if a.files else C.RW_LABELS)
        elif a.stage == "compare":
            stage_compare(*a.files)
        elif a.stage == "lock":
            stage_lock()
        else:
            stage_score()
    except FileProblem as e:
        sys.exit(f"STOP: {e}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

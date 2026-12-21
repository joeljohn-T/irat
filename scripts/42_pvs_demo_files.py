import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import demo as D

OUT = C.DEMO_DIR
RES = C.DEMO_RESULTS
GPS_ZIP, GPS_CSV = "dataset_gps_mpu_left.csv.zip", "dataset_gps_mpu_left.csv"
LABEL_ZIP, LABEL_CSV = "dataset_labels.csv.zip", "dataset_labels.csv"
VIDEO_ZIP = "video_environment.mp4.zip"
SAMPLE_FRACTIONS = (0.1, 0.3, 0.5, 0.7, 0.9)
PLOT_WHITE_SHARE = 0.5
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def short(path):
    try:
        return str(Path(path).relative_to(C.ROOT))
    except ValueError:
        return str(path)


def find_zip(drive, name):
    p = D.drive_dir(C.PVS_RAW, drive) / name
    return p if p.exists() else None


def load_drive(drive):
    gz, lz = find_zip(drive, GPS_ZIP), find_zip(drive, LABEL_ZIP)
    if gz is None or lz is None:
        sys.exit(f"Missing files for drive {drive}: expected {GPS_ZIP} and {LABEL_ZIP} in {D.drive_dir(C.PVS_RAW, drive)}")
    folder = OUT / "pvs" / f"drive_{drive}"
    gps_path, gps_new = D.extract_member(gz, GPS_CSV, folder / GPS_CSV)
    lab_path, lab_new = D.extract_member(lz, LABEL_CSV, folder / LABEL_CSV)
    gps = pd.read_csv(gps_path, usecols=D.GPS_COLUMNS)
    labels = pd.read_csv(lab_path)
    return gps, labels, (gz, lz), (gps_new or lab_new)


def drive_checks(drive, gps, labels):
    n = len(gps)
    check(n == len(labels), f"drive {drive}: {n:,} sensor rows and {len(labels):,} label rows")
    check(not gps.isna().any().any(), f"drive {drive}: no blank cell in the GPS and sensor file")
    step = np.diff(gps["timestamp"].to_numpy())
    check(step.min() > 0 and step.max() < C.PVS_SENSOR_STEP_S * 1.1 and step.min() > C.PVS_SENSOR_STEP_S * 0.9,
          f"drive {drive}: sensor rows every {step.mean() * 1000:.2f} ms (range {step.min() * 1000:.3f} to {step.max() * 1000:.3f} ms), no gap")
    length = float(gps["timestamp"].iloc[-1] - gps["timestamp"].iloc[0])
    want = C.PVS_DRIVE_LENGTH_S[drive]
    check(abs(length - want) <= C.PVS_LENGTH_TOL_S, f"drive {drive}: length {length:.2f} s (recorded {want} s)")
    decoded, flags, counts = D.decode_labels(labels)
    for k, v in flags.items():
        check(v, f"drive {drive}: labels {k.replace('_', ' ')}")
    if counts["bump_and_none_rows"]:
        print(f"NOTE     drive {drive}: {counts['bump_and_none_rows']} label rows ({counts['bump_and_none_rows'] * C.PVS_SENSOR_STEP_S:.2f} s) say both 'no speed bump' and a speed bump in the source file; the speed bump is used")
    return decoded, length, counts


def track_table(gps, fixes, t0, decoded):
    row_s = gps["timestamp"].to_numpy() - t0
    idx = np.clip(np.searchsorted(row_s, fixes["fix_s"].to_numpy()), 0, len(row_s) - 1)
    out = fixes[["fix_s", "lat", "lon"]].copy()
    out["speed_ms"] = gps["speed"].to_numpy()[fixes["row"].to_numpy()]
    for col in ("surface", "quality", "bump"):
        out[col] = decoded[col].to_numpy(dtype=object)[idx]
    return out


def surface_seconds(decoded):
    return {s: round(float((decoded["surface"] == s).sum() * C.PVS_SENSOR_STEP_S), 1) for s in D.SURFACES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-video", action="store_true")
    args = ap.parse_args()
    t_all = time.time()
    drives = [C.DEMO_DRIVE, *C.DEMO_EXTRA_DRIVES]
    summary = dict(script="42", drives={})
    files = []
    tracks = {}
    for d in drives:
        print(f"\n--- drive {d} ---")
        gps, labels, zips, extracted = load_drive(d)
        for z in zips:
            files.append(dict(drive=d, file=z.name, bytes=z.stat().st_size, sha256=D.sha256_file(z)))
        decoded, length, counts = drive_checks(d, gps, labels)
        fixes, t0 = D.gps_fixes(gps)
        check(bool((np.diff(fixes["fix_s"]) > 0).all()), f"drive {d}: {len(fixes):,} GPS fixes with increasing times")
        gaps = np.diff(fixes["fix_s"].to_numpy())
        lag = (gps.loc[fixes["row"].to_numpy(), "timestamp"].to_numpy() - t0) - fixes["fix_s"].to_numpy()
        ratio = D.speed_ratio(fixes, gps["speed"].to_numpy()[fixes["row"].to_numpy()])
        lo, hi = C.DEMO_SPEED_RATIO_RANGE
        check(lo <= ratio <= hi, f"drive {d}: distance between fixes over time divided by the speed column, median {ratio:.3f} (range {lo} to {hi}: the speed column is in m/s)")
        km = D.track_length_km(fixes["lat"], fixes["lon"])
        tr = track_table(gps, fixes, t0, decoded)
        OUT.mkdir(parents=True, exist_ok=True)
        tr.to_csv(OUT / f"pvs{d}_track.csv.gz", index=False)
        tracks[d] = (gps, fixes, t0, decoded)
        summary["drives"][str(d)] = dict(
            sensor_rows=len(gps), length_s=round(length, 2), first_row_unix=t0, gps_fixes=len(fixes), track_km=round(km, 3),
            largest_fix_gap_s=round(float(gaps.max()), 2), fix_gaps_over_limit=int((gaps > C.DEMO_GPS_MAX_GAP_S).sum()),
            largest_fix_arrival_lag_s=round(float(lag.max()), 2), speed_ratio=round(ratio, 3), shift_s=C.PVS_SHIFT_S[d],
            surface_seconds=surface_seconds(decoded), speed_bump_rows={k: int((decoded["bump"] == k).sum()) for k in ("asphalt", "cobblestone")},
            bad_road_seconds=round(float((decoded["quality"] == "bad").sum() * C.PVS_SENSOR_STEP_S), 1), label_rows_bump_and_none=counts["bump_and_none_rows"])
        print(f"drive {d}: track {km:.2f} km, fixes {len(fixes):,}, largest fix gap {gaps.max():.0f} s ({int((gaps > C.DEMO_GPS_MAX_GAP_S).sum())} gaps over {C.DEMO_GPS_MAX_GAP_S:.0f} s), "
              f"largest delay of a fix reaching the sensor file {lag.max():.2f} s, surface seconds {surface_seconds(decoded)}")

    print("\n--- same route check (drives 6 and 9 against drive 3) ---")
    ref = tracks[C.DEMO_DRIVE][1]
    route = {}
    for d in C.DEMO_EXTRA_DRIVES:
        fx = tracks[d][1]
        share, med = D.route_share(fx["lat"], fx["lon"], ref["lat"], ref["lon"], C.DEMO_ROUTE_WITHIN_M)
        route[d] = (share, med)
        check(share >= C.DEMO_ROUTE_SHARE, f"drive {d}: {share:.1%} of its GPS fixes lie within {C.DEMO_ROUTE_WITHIN_M:.0f} m of drive {C.DEMO_DRIVE}'s trace (median {med:.1f} m; need {C.DEMO_ROUTE_SHARE:.0%})")
        summary["drives"][str(d)]["share_within_route_m"] = round(share, 4)
        summary["drives"][str(d)]["median_distance_to_drive3_m"] = round(med, 2)

    vid = {}
    if args.skip_video:
        print("\nvideo step skipped (--skip-video)")
    else:
        import cv2
        print("\n--- drive 3 video ---")
        zv = find_zip(C.DEMO_DRIVE, VIDEO_ZIP)
        if zv is None:
            sys.exit(f"Missing {VIDEO_ZIP} in {D.drive_dir(C.PVS_RAW, C.DEMO_DRIVE)}")
        files.append(dict(drive=C.DEMO_DRIVE, file=zv.name, bytes=zv.stat().st_size, sha256=D.sha256_file(zv)))
        member = D.only_member(zv, ".mp4")
        mp4, new = D.extract_member(zv, member, OUT / "pvs" / f"drive_{C.DEMO_DRIVE}" / Path(member).name)
        print(f"video file {short(mp4)} ({mp4.stat().st_size / 1e6:,.0f} MB){' (unpacked now)' if new else ' (already unpacked)'}")
        cap = cv2.VideoCapture(str(mp4))
        check(cap.isOpened(), "video opens")
        header_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        header_fps = float(cap.get(cv2.CAP_PROP_FPS))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        wanted = D.sample_indices(header_frames, SAMPLE_FRACTIONS)
        t1 = time.time()
        times, samples = D.read_times_and_frames(cap, cv2.CAP_PROP_POS_MSEC, wanted)
        cap.release()
        print(f"read {len(times):,} frame times in order in {time.time() - t1:.0f} s; picture {w} x {h}; header {header_frames:,} frames at {header_fps:.2f} fps")
        gaps = np.diff(times)
        mean_fps = (len(times) - 1) / (times[-1] - times[0])
        check(len(times) == header_frames, f"{len(times):,} frames read, the video header says {header_frames:,}")
        check(bool((gaps > 0).all()), f"frame times only go forwards (smallest step {gaps.min() * 1000:.1f} ms)")
        print(f"frame times: first {times[0]:.3f} s, last {times[-1]:.3f} s, average {mean_fps:.2f} frames per second, median step {np.median(gaps) * 1000:.1f} ms, "
              f"largest gap {gaps.max():.3f} s, {int((gaps > 0.1).sum()):,} gaps over 0.1 s")
        probe = D.ffprobe_frame_times(mp4)
        cmp = D.compare_frame_times(times, probe, C.DEMO_FFPROBE_TOL_S)
        if probe is None:
            print("NOTE     neither ffprobe nor PyAV could read the packet times: frame times not cross-checked")
            probe_dev = None
        elif cmp is None:
            check(False, f"the file holds {len(probe):,} packet times, OpenCV read {len(times):,} frames")
            probe_dev = None
        else:
            probe_dev = cmp[0]
            check(cmp[0] <= C.DEMO_FFPROBE_TOL_S, f"OpenCV frame times equal the file's packet times within {cmp[0] * 1000:.3f} ms after a constant offset of {cmp[1] * 1000:.1f} ms (limit {C.DEMO_FFPROBE_TOL_S * 1000:.0f} ms)")
        look = OUT / "look_42"
        look.mkdir(parents=True, exist_ok=True)
        for old in look.glob("frame_*.jpg"):
            old.unlink()
        shares = {}
        for i, img in sorted(samples.items()):
            shares[i] = D.white_share(img)
            cv2.imwrite(str(look / f"frame_{i:06d}_{times[i]:.2f}s.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        check(len(samples) == len(wanted) and len(wanted) > 0, f"{len(samples)} of {len(wanted)} sample frames decoded and saved in {short(look)}")
        plot_like = [i for i, v in shares.items() if v > PLOT_WHITE_SHARE]
        check(not plot_like, "no sample frame looks like a plot (white share " + ", ".join(f"{v:.2f}" for v in shares.values()) + f"; plot limit {PLOT_WHITE_SHARE})")
        gps, fixes, t0, decoded = tracks[C.DEMO_DRIVE]
        shift = C.PVS_SHIFT_S[C.DEMO_DRIVE]
        row_s = gps["timestamp"].to_numpy() - t0
        check(times[-1] + shift <= row_s[-1], f"the video (sensor time {times[0] + shift:.2f} to {times[-1] + shift:.2f} s) ends inside the sensor file ({row_s[-1]:.2f} s)")
        ft = D.frame_table(times, shift, row_s, gps["speed"].to_numpy(), fixes, decoded, C.DEMO_GPS_MAX_GAP_S)
        before, after, middle = D.span_edges(ft["in_span"])
        step = float(np.median(gaps))
        outside_s = (before + after) * step
        print(f"GPS fixes cover sensor time {fixes['fix_s'].iloc[0]:.2f} to {fixes['fix_s'].iloc[-1]:.2f} s; frames cover {ft['sensor_s'].min():.2f} to {ft['sensor_s'].max():.2f} s")
        print(f"frames without a GPS position (not extrapolated, flagged in_span = False): {before:,} at the start, {after:,} at the end ({outside_s:.2f} s of video)")
        check(middle == 0, "every frame between the first and the last positioned frame has a position")
        check(outside_s <= C.DEMO_OUTSIDE_GPS_MAX_S, f"{outside_s:.2f} s of video lie outside the GPS span (limit {C.DEMO_OUTSIDE_GPS_MAX_S} s)")
        bad_gps = int((~ft["gps_ok"]).sum())
        print(f"frames whose neighbouring GPS fixes are more than {C.DEMO_GPS_MAX_GAP_S:.0f} s apart: {bad_gps:,} ({bad_gps / len(ft):.1%}); their position is interpolated and marked gps_ok = False")
        check(bool(ft[["surface", "quality", "bump"]].notna().all().all()), "every frame has road labels")
        check(bool((ft["lat"].notna() == ft["in_span"]).all() and (ft["lon"].notna() == ft["in_span"]).all()), "a frame has a position exactly when it lies inside the GPS span")
        km_video = D.track_length_km(ft.loc[ft["in_span"], "lat"], ft.loc[ft["in_span"], "lon"])
        km_fix = summary["drives"][str(C.DEMO_DRIVE)]["track_km"]
        print(f"drive 3 path over the positioned frames {km_video:.2f} km (whole GPS trace {km_fix:.2f} km)")
        ft.to_csv(OUT / f"pvs{C.DEMO_DRIVE}_frames.csv.gz", index=False)
        vid = dict(frames=len(times), header_frames=header_frames, header_fps=round(header_fps, 3), width=w, height=h, mean_fps=round(mean_fps, 3),
                   largest_gap_s=round(float(gaps.max()), 3), median_step_s=round(float(np.median(gaps)), 4), gaps_over_100ms=int((gaps > 0.1).sum()),
                   first_frame_s=round(float(times[0]), 3), last_frame_s=round(float(times[-1]), 3), file=Path(member).name, sample_white_share={str(i): round(v, 3) for i, v in shares.items()}, ffprobe_max_dev_s=None if probe_dev is None else round(probe_dev, 6),
                   frames_gps_not_ok=bad_gps, frames_without_position=before + after, seconds_without_position=round(outside_s, 3), path_km_over_frames=round(km_video, 3), surface_frames={s: int((ft["surface"] == s).sum()) for s in D.SURFACES},
                   quality_frames={q: int((ft["quality"] == q).sum()) for q in D.QUALITIES})
        print("frames by surface: " + ", ".join(f"{s} {vid['surface_frames'][s]:,}" for s in D.SURFACES) + "; by road quality (left side): " + ", ".join(f"{q} {vid['quality_frames'][q]:,}" for q in D.QUALITIES))

    summary["video"] = vid
    summary["problems"] = problems
    summary["labels"] = "GPS, labels, frame times Measured; position of a frame is a linear interpolation between 1 Hz fixes; shifts Measured in script 14 (drive 9 not accepted: 0.56 s against a 0.5 s rule)"
    RES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(files).to_csv(RES / "files_42.csv", index=False)
    D.write_json(RES / "summary_42.json", summary)

    print("\nSUMMARY (42)  PVS demo files  [Measured]")
    for d in drives:
        s = summary["drives"][str(d)]
        print(f"drive {d}: {s['length_s']:.1f} s, {s['track_km']:.2f} km, {s['gps_fixes']:,} GPS fixes, shift {s['shift_s']} s, bad road {s['bad_road_seconds']:.0f} s, surface seconds {s['surface_seconds']}")
    for d, (share, med) in route.items():
        print(f"drive {d} against drive 3's trace: {share:.1%} of fixes within {C.DEMO_ROUTE_WITHIN_M:.0f} m, median distance {med:.1f} m")
    if vid:
        print(f"video {vid['file']} {vid['width']} x {vid['height']}: {vid['frames']:,} frames, last at {vid['last_frame_s']} s, {vid['mean_fps']} fps average, median step {vid['median_step_s'] * 1000:.1f} ms, largest gap {vid['largest_gap_s']} s, ffprobe deviation {vid['ffprobe_max_dev_s']}, {vid['frames_without_position']:,} frames ({vid['seconds_without_position']} s) without a GPS position")
    print(f"saved to {short(OUT)} and {short(RES)}")
    print(f"\nminutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

import json
import sys
import time
from pathlib import Path

import h3
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import demo as D
from irat import geo

K44 = C.DEMO_DIR / "kaggle_44" / "phase8_44"
DRIVES = (C.DEMO_DRIVE,) + tuple(C.DEMO_EXTRA_DRIVES)
LABELS = ("Measured", "Simulated", "Assumed", "Demo")
CLASS_ORDER = ("arterial", "sub_arterial", "other")
FORBIDDEN_WORDS = ("name", "phone", "mobile", "email", "address")
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def short(p):
    try:
        return str(Path(p).relative_to(ROOT))
    except ValueError:
        return str(p)


def forbidden_columns(columns):
    return [c for c in columns if any(w in str(c).lower() for w in FORBIDDEN_WORDS)]


def labels_ok(labels):
    return bool(labels) and all(v in LABELS for v in labels.values())


def load_drive(d):
    fr = pd.read_csv(K44 / f"frames_44_drive{d}.csv")
    bx = pd.read_csv(K44 / f"boxes_44_drive{d}.csv")
    fx = pd.read_csv(C.DEMO_DIR / f"pvs{d}_track.csv.gz")
    return fr, bx, fx


def drive_checks(d, fr, bx, fx, row):
    check(len(fr) == int(row["frames"]), f"drive {d}: {len(fr):,} frames, script 44 summary says {int(row['frames']):,}")
    check(bool((fr["frame"].to_numpy() == np.arange(len(fr))).all()), f"drive {d}: frame numbers are 0 to {len(fr) - 1}, in order")
    check(bool((np.diff(fr["t"].to_numpy()) > 0).all()), f"drive {d}: frame times strictly increase")
    check(abs(float(fr["t"].iloc[-1]) - float(row["last_s"])) < 1e-6, f"drive {d}: last frame at {fr['t'].iloc[-1]:.3f} s, summary {float(row['last_s']):.3f} s")
    check(bool((fr["ok"] == 1).all()), f"drive {d}: every frame was read and detected")
    check(set(bx["cls"]) <= {"pothole", "alligator_crack", "linear_crack"}, f"drive {d}: box classes are {sorted(set(bx['cls']))}")
    check(bool(bx["conf"].between(0.10, 1.0).all()), f"drive {d}: every box has confidence between 0.10 and 1")
    w, h = int(fr["band_w"].iloc[0]), int(fr["band_h"].iloc[0])
    inside = (bx["x1"] >= 0) & (bx["y1"] >= 0) & (bx["x2"] <= w) & (bx["y2"] <= h) & (bx["x2"] > bx["x1"]) & (bx["y2"] > bx["y1"])
    check(bool(inside.all()), f"drive {d}: every box lies inside the {w} x {h} road band")
    check(bool(bx["frame"].isin(fr["frame"]).all()), f"drive {d}: every box is on a listed frame")
    pot = bx[(bx["cls"] == "pothole") & (bx["conf"] >= C.YOLO_CONF)]
    check(len(pot) == int(row["potholes_030"]) and pot["frame"].nunique() == int(row["frames_with_pothole_030"]),
          f"drive {d}: {len(pot)} pothole boxes at >= {C.YOLO_CONF} on {pot['frame'].nunique()} frames (script 44: {int(row['potholes_030'])} on {int(row['frames_with_pothole_030'])})")
    check(bool((np.diff(fx["fix_s"].to_numpy()) > 0).all()), f"drive {d}: GPS fix times increase ({len(fx):,} fixes)")
    return pot


def process_drive(d, fr, bx, fx):
    shift = C.PVS_SHIFT_S[d]
    frames = D.pothole_frames(fr, bx, C.YOLO_CONF)
    tracks = D.run_tracker(frames, C.YOLO_CONF, C.DEMO_TRACK_MAX_LOST, C.DEMO_TRACK_INSIDE)
    table = D.track_table(tracks, fr["frame"], fr["t"], d)
    placed = D.place_tracks(table, fx, shift, C.DEMO_GPS_MAX_GAP_S)
    sensor = fr["t"].to_numpy(dtype=float) + shift
    lat, lon, inside, gap, ok = D.interpolate_track(fx["fix_s"], fx["lat"], fx["lon"], sensor, C.DEMO_GPS_MAX_GAP_S)
    cells = np.full(len(placed), None, dtype=object)
    if placed["in_span"].any():
        cells[placed["in_span"].to_numpy()] = geo.hex_cells(placed.loc[placed["in_span"], "lat"], placed.loc[placed["in_span"], "lon"], C.H3_RESOLUTION)
    placed["cell"] = cells
    near = D.nearest_index(fx["fix_s"], sensor)
    pos = pd.DataFrame({"frame": fr["frame"], "video_s": fr["t"], "sensor_s": sensor, "lat": lat, "lon": lon, "in_span": inside, "gps_ok": ok,
                        "surface": fx["surface"].to_numpy(dtype=object)[near]})
    first, last = float(sensor[inside].min()), float(sensor[inside].max())
    plat, plon = D.drive_polyline(fx, first, last)
    pla, plo, pln = D.cut_pieces(plat, plon, C.SIM_STEP_M)
    km = D.cell_km(pla, plo, pln, C.H3_RESOLUTION)
    return dict(drive=d, shift=shift, tracks=placed, positions=pos, km=km, pieces=(pla, plo, pln), polyline_km=D.track_length_km(plat, plon),
                window=(first, last), frames_out=int((~inside).sum()), frames_gap=int((inside & ~ok).sum()))


def main():
    t_all = time.time()
    need = [K44 / "drives_44.csv", K44 / "summary_44.json", C.DEMO_ROADS]
    for d in DRIVES:
        need += [K44 / f"frames_44_drive{d}.csv", K44 / f"boxes_44_drive{d}.csv", C.DEMO_DIR / f"pvs{d}_track.csv.gz"]
    missing = [p for p in need if not p.exists()]
    if missing:
        hint = "  (script 45a writes the roads file)" if C.DEMO_ROADS in missing else ""
        sys.exit("Missing files:\n  " + "\n  ".join(short(p) for p in missing) + hint)
    small = [p for p in need if p.suffix == ".csv" and p.stat().st_size < 100 and p.name != "drives_44.csv"]
    if small:
        sys.exit("These files are almost empty (the old zero-box output?): " + ", ".join(short(p) for p in small))

    s44 = json.loads((K44 / "summary_44.json").read_text())
    drives_44 = pd.read_csv(K44 / "drives_44.csv").set_index("drive")
    check(s44["problems"] == [] and s44["video"] == "video_environment.mp4", f"script 44 summary: road video {s44['video']}, problems {s44['problems'] or 'none'}, YOLO11s {s44['best_pt_sha256'][:16]}")
    check(s44["best_pt_sha256"].startswith(C.YOLO11S_SHA_PREFIX) and s44["stride"] == C.DEMO_FRAME_STRIDE == 1 and s44["conf_floor"] <= C.YOLO_CONF,
          f"boxes come from the YOLO11s weights, every frame, conf floor {s44['conf_floor']}")

    runs = {}
    for d in DRIVES:
        fr, bx, fx = load_drive(d)
        drive_checks(d, fr, bx, fx, drives_44.loc[d])
        t0 = time.time()
        runs[d] = process_drive(d, fr, bx, fx)
        runs[d]["fps_parts"] = D.rate_by_part(fr["t"], 3)
        runs[d]["pothole_boxes"] = int(((bx["cls"] == "pothole") & (bx["conf"] >= C.YOLO_CONF)).sum())
        print(f"drive {d}: tracked and placed in {time.time() - t0:.1f} s")

    for d, r in runs.items():
        t = r["tracks"]
        check(bool(t["track"].is_unique), f"drive {d}: {len(t)} tracks with distinct numbers")
        check(bool((t["hits"] >= 1).all() and (t["t1"] >= t["t0"]).all()), f"drive {d}: every track has frames and ends after it starts")
        fx = pd.read_csv(C.DEMO_DIR / f"pvs{d}_track.csv.gz")
        p = t[t["in_span"]]
        box_ok = bool((p["lat"].between(fx["lat"].min() - 1e-4, fx["lat"].max() + 1e-4) & p["lon"].between(fx["lon"].min() - 1e-4, fx["lon"].max() + 1e-4)).all())
        check(box_ok, f"drive {d}: every placed track lies inside the box of the drive's own GPS fixes")
        res_ok = all(h3.get_resolution(c) == C.H3_RESOLUTION for c in p["cell"])
        check(res_ok, f"drive {d}: every track cell is H3 resolution {C.H3_RESOLUTION}")
        pla, plo, pln = r["pieces"]
        check(abs(float(pln.sum()) / 1000.0 - r["polyline_km"]) < 1e-6 and abs(float(r["km"].sum()) - r["polyline_km"]) < 1e-6,
              f"drive {d}: km per cell add up to the drive's {r['polyline_km']:.3f} km in {len(r['km'])} cells")
        check(bool((r["km"] > 0).all()), f"drive {d}: no cell is listed with 0 km")

    cells = sorted(set().union(*[set(r["km"].index) for r in runs.values()]))
    passes, edge = [], {}
    for d, r in runs.items():
        t = r["tracks"]
        seen = set(t["cell"].dropna())
        edge[d] = int(sum(1 for c in t["cell"].dropna() if c not in r["km"].index))
        passes.append((f"d{d}", r["km"], seen))
    post, n_pass = D.run_map(cells, passes, C.SIM_DETECT_PER_PASS, C.SIM_FA_PER_KM, C.MAP_PRIOR, C.MAP_Q_FLOOR, C.MAP_ODDS_CLIP)
    check(bool(((post.to_numpy() > 0) & (post.to_numpy() < 1)).all()), f"{len(cells)} route cells, every posterior strictly between 0 and 1")
    check(edge == {d: 0 for d in DRIVES}, f"tracks in a cell the drive has no km in (left out of the map): {edge}")
    final = post[f"d{DRIVES[-1]}"]
    flagged = [c for c in cells if final[c] >= C.MATCH_FA_THRESHOLD]

    all_tracks = pd.concat([r["tracks"] for r in runs.values()], ignore_index=True)
    roads = pd.read_csv(C.DEMO_ROADS)
    road_cells = geo.hex_cells(roads["lat"], roads["lon"], C.H3_RESOLUTION)
    dl = np.concatenate([r["pieces"][0] for r in runs.values()])
    dn = np.concatenate([r["pieces"][1] for r in runs.values()])
    road_class = D.main_road_class(roads["lat"].to_numpy(), roads["lon"].to_numpy(), roads["length_m"].to_numpy(), roads["road_class"].to_numpy(),
                                   dl, dn, road_cells, C.TIER4_SNAP_MAX_M, CLASS_ORDER)
    road_class = road_class[road_class.index.isin(cells)]
    check(len(road_class) > 0, f"{len(road_class)} of {len(cells)} route cells have a road within {C.TIER4_SNAP_MAX_M:g} m of the drives (class by most length)")
    prio = D.priority_table(cells, final, all_tracks, road_class, C.DEMO_S_GRADE, C.MATCH_FA_THRESHOLD)
    check(len(prio) == len(flagged) and set(prio["cell"]) == set(flagged), f"priority list has one row for each of the {len(flagged)} cells with posterior >= {C.MATCH_FA_THRESHOLD}")
    if len(prio):
        check(bool((prio["band"] == [("High" if v >= C.PRIORITY_HIGH else "Medium" if v >= C.PRIORITY_MEDIUM else "Low") for v in prio["score"]]).all()),
              f"bands follow the cut-offs {C.PRIORITY_HIGH} and {C.PRIORITY_MEDIUM}")
        by_hand = C.AHP_WEIGHTS[0] * prio["S"] + C.AHP_WEIGHTS[1] * prio["T"] + C.AHP_WEIGHTS[2] * prio["C"]
        check(bool(np.allclose(prio["score"], by_hand)), "priority scores equal 0.571 S + 0.286 T + 0.143 C worked by hand")
    rep, info = D.repair_list(prio, C.BUDGET_CENTRAL, C.DEMO_COST_RS, C.CREW_CENTRAL, C.CPSAT_TIME_S)
    check(info["spent"] <= info["budget"], f"repair list spends Rs {info['spent']:,} of a budget of Rs {info['budget']:,} (25% of Rs {info['total_cost']:,})")
    check(int(rep["selected"].sum()) <= C.CREW_CENTRAL, f"{int(rep['selected'].sum())} cells selected, crew limit {C.CREW_CENTRAL}")
    if info["status"] == "OPTIMAL":
        check(info["objective"] >= max(info["ranked_objective"], info["greedy_objective"]),
              f"CP-SAT score {info['objective']} is at least the ranked list's {info['ranked_objective']} and the greedy list's {info['greedy_objective']}")
    else:
        print(f"note: CP-SAT status {info['status']}; no comparison with the ranked and greedy lists")

    cell_rows = pd.DataFrame({"cell": cells}).set_index("cell")
    centres = [h3.cell_to_latlng(c) for c in cells]
    cell_rows["lat"], cell_rows["lon"] = [c[0] for c in centres], [c[1] for c in centres]
    for d, r in runs.items():
        cell_rows[f"km_d{d}"] = r["km"].reindex(cells).fillna(0.0)
        cell_rows[f"tracks_d{d}"] = r["tracks"].dropna(subset=["cell"]).groupby("cell").size().reindex(cells).fillna(0).astype(int)
        cell_rows[f"post_after_d{d}"] = post[f"d{d}"]
    cell_rows["passes"] = n_pass
    cell_rows["flagged"] = [c in set(flagged) for c in cells]
    cell_rows["road_class"] = [road_class.get(c, "none") for c in cells]
    cell_rows = cell_rows.reset_index()

    labels = dict(video_time="Measured", boxes="Measured", tracks="Measured", position="Measured", position_rule="Assumed", shift_drives_3_6="Measured",
                  shift_drive_9="Assumed", km_per_cell="Measured", posterior="Simulated", flagged="Simulated", road_class="Assumed", S="Assumed",
                  T="Assumed", potholes_per_cell="Assumed", priority_score="Demo", band="Demo", cost_rs="Demo", repair_list="Demo")
    check(labels_ok(labels), "every reported number has a label from Measured, Simulated, Assumed, Demo")
    outputs = dict(tracks=all_tracks, cells=cell_rows, priority=prio, repairs=rep)
    check(not [c for df in outputs.values() for c in forbidden_columns(df.columns)], "no column of any output looks like a name, phone, e-mail or address")
    check(not roads.empty and forbidden_columns(roads.columns) == [], "the roads file has no name or phone columns")

    C.DEMO_RESULTS_45.mkdir(parents=True, exist_ok=True)
    for name, df in outputs.items():
        df.to_csv(C.DEMO_RESULTS_45 / f"{name}.csv", index=False)
    for d, r in runs.items():
        r["positions"].to_csv(C.DEMO_DIR / f"frames_45_drive{d}.csv.gz", index=False, compression="gzip")

    print("\nSUMMARY (45)  demo pipeline on the saved boxes, PVS drives 3, 6, 9  [boxes, tracks, GPS Measured; map Simulated; priority and repairs Demo]")
    print(f"tracker: boxes >= {C.YOLO_CONF}, inside filter {C.DEMO_TRACK_INSIDE}, {C.DEMO_TRACK_MAX_LOST} frames lost at most (run 2 settings), position at the track's last frame [Assumed]")
    print(f"{'drive':>5} {'frames':>7} {'min':>5} {'boxes':>6} {'tracks':>6} {'placed':>6} {'cells':>5} {'km':>6} {'shift s':>8} {'fps by third (first / middle / last)'}")
    for d, r in runs.items():
        t = r["tracks"]
        f3 = " / ".join(f"{x:.1f}" for x in r["fps_parts"])
        print(f"{d:>5} {len(r['positions']):>7,} {r['window'][1] / 60 - r['window'][0] / 60:>5.1f} {r['pothole_boxes']:>6} {len(t):>6} {int(t['in_span'].sum()):>6} {len(r['km']):>5} "
              f"{r['polyline_km']:>6.2f} {r['shift']:>8.2f} {f3}")
    for d, r in runs.items():
        if r["fps_parts"].min() < 0.75 * r["fps_parts"].max():
            print(f"  drive {d}: the video's frame rate falls to {r['fps_parts'].min():.1f} per second in one third of the drive, so {C.DEMO_TRACK_MAX_LOST} lost frames last up to {C.DEMO_TRACK_MAX_LOST / r['fps_parts'].min():.1f} s there (the tracker was tuned at 30 per second)")
    print(f"frames outside the GPS span (not placed): { {d: r['frames_out'] for d, r in runs.items()} }; frames between fixes more than {C.DEMO_GPS_MAX_GAP_S:g} s apart: { {d: r['frames_gap'] for d, r in runs.items()} }")
    print("drive 9's time shift is labelled Assumed (0.56 s from the accepted rule's 0.5 s); drives 3 and 6 are Measured")

    passes_per_cell = {int(k): int(v) for k, v in pd.Series(n_pass).value_counts().sort_index().items()}
    print(f"\nMAP  (d {C.SIM_DETECT_PER_PASS:.3f}, {C.SIM_FA_PER_KM} false alarms per km, prior {C.MAP_PRIOR}, flag at posterior >= {C.MATCH_FA_THRESHOLD}) [Simulated rates on Measured drives]")
    print(f"route cells {len(cells)}; passes per cell {passes_per_cell}")
    for d in DRIVES:
        n_f = int((post[f"d{d}"] >= C.MATCH_FA_THRESHOLD).sum())
        print(f"  after drive {d}: {n_f} cells flagged, highest posterior {post[f'd{d}'].max():.2f}")
    if flagged:
        print(f"{'cell':<16} {'road':<12} " + " ".join(f"{'km d' + str(d):>6} {'trk':>3} {'post':>5}" for d in DRIVES))
        for c in flagged:
            row = cell_rows.set_index("cell").loc[c]
            print(f"{c:<16} {road_class.get(c, 'none'):<12} " + " ".join(f"{row[f'km_d{d}']:>6.2f} {int(row[f'tracks_d{d}']):>3} {row[f'post_after_d{d}']:>5.2f}" for d in DRIVES))
        short_cells = [c for c in flagged if cell_rows.set_index('cell').loc[c, [f'km_d{d}' for d in DRIVES]].min() < 0.25]
        print(f"flagged cells with a drive crossing of under 0.25 km (a single detection can flag these): {len(short_cells)} of {len(flagged)}")
    else:
        print("no cell reaches the flag threshold: the demo shows the software running, not accuracy")

    print(f"\nPRIORITY  one row per flagged cell, S = {C.DEMO_S_GRADE} for every cell [Assumed]; T from the OSM road class [Assumed]; C = posterior [Simulated]  [Demo]")
    if len(prio):
        print(prio.assign(score=prio["score"].round(3), C=prio["C"].round(2))[["cell", "tracks", "potholes", "surface", "road_class", "S", "T", "C", "score", "band"]].to_string(index=False))
        print("bands: " + ", ".join(f"{k} {v}" for k, v in prio["band"].value_counts().items()))
    else:
        print("empty")

    print(f"\nREPAIR LIST  Rs {C.DEMO_COST_RS} per pothole [Assumed, Bengaluru median], potholes in a cell = most tracks one drive had there [Assumed], budget {C.BUDGET_CENTRAL:.0%} of the total, crew limit {C.CREW_CENTRAL}  [Demo]")
    print(f"total cost Rs {info['total_cost']:,}, budget Rs {info['budget']:,}, spent Rs {info['spent']:,}, CP-SAT {info['status']}, "
          f"score {info['objective']} (ranked list {info['ranked_objective']}, greedy {info['greedy_objective']})")
    if len(rep):
        print(rep.loc[rep["selected"], ["cell", "potholes", "road_class", "band", "cost_rs"]].to_string(index=False) if rep["selected"].any() else "no cell selected")

    D.write_json(C.DEMO_RESULTS_45 / "summary_45.json", dict(
        script="45", labels=labels, drives={str(d): dict(frames=len(r["positions"]), pothole_boxes=r["pothole_boxes"], tracks=int(len(r["tracks"])),
                                                         tracks_placed=int(r["tracks"]["in_span"].sum()), cells=int(len(r["km"])), km=r["polyline_km"],
                                                         shift_s=r["shift"], fps_by_third=[float(x) for x in r["fps_parts"]],
                                                         frames_outside_gps=r["frames_out"], frames_in_long_gap=r["frames_gap"]) for d, r in runs.items()},
        settings=dict(conf=C.YOLO_CONF, max_lost=C.DEMO_TRACK_MAX_LOST, inside=C.DEMO_TRACK_INSIDE, pos_rule=C.DEMO_POS_RULE, d=C.SIM_DETECT_PER_PASS,
                      fa_per_km=C.SIM_FA_PER_KM, prior=C.MAP_PRIOR, flag=C.MATCH_FA_THRESHOLD, s_grade=C.DEMO_S_GRADE, cost_rs=C.DEMO_COST_RS,
                      budget_share=C.BUDGET_CENTRAL, crew=C.CREW_CENTRAL, snap_m=C.TIER4_SNAP_MAX_M, h3=C.H3_RESOLUTION),
        route_cells=len(cells), flagged_after={str(d): int((post[f"d{d}"] >= C.MATCH_FA_THRESHOLD).sum()) for d in DRIVES},
        priority_rows=int(len(prio)), repair=info, problems=problems))
    print(f"\nsaved to {short(C.DEMO_RESULTS_45)} and {short(C.DEMO_DIR)}\\frames_45_drive*.csv.gz")
    print(f"minutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

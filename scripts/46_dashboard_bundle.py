import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import bundle as B
from irat import config as C
from irat import sim_eval as E
from irat import sim_run as R

SAVED = C.RESULTS / "phase4_22_test"
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def stop(text):
    print("PROBLEM  " + text)
    print("STOP: the bundle was not finished")
    sys.exit(1)


def short(p):
    try:
        return str(Path(p).relative_to(ROOT))
    except ValueError:
        return str(p)


def as_json(obj):
    return json.loads(json.dumps(obj, sort_keys=True, default=float))


def write_json(path, obj, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")) if compact else json.dumps(obj, indent=2, sort_keys=True, default=float))


def file_row(path, kind, label="", rows=None):
    p = Path(path)
    row = dict(path=short(p), kind=kind, bytes=p.stat().st_size, sha256=B.sha256_file(p))
    if label:
        row["label"] = label
    if rows is not None:
        row["rows"] = int(rows)
    return row


def main():
    t_all = time.time()
    rd = B.Reader()
    specs = B.table_specs()
    jsons = B.json_sources()

    needed = [C.ROOT / s["src"] for s in specs] + [C.ROOT / j[1] for j in jsons]
    needed += [SAVED / "runs" / "central.csv", SAVED / "runs" / "central.json", SAVED / "lock_22.json", C.WARD_MAP, C.PROCESSED / "osm" / "osm_roads.gpkg",
               C.PROCESSED / "osm" / "road_pieces.csv.gz", C.DEMO_ROADS_META]
    missing = [short(p) for p in needed if not Path(p).exists()]
    if missing:
        stop("files missing: " + "; ".join(missing))
    check(not [p for p in needed if B.forbidden_path(p)], f"{len(needed)} source files, none of them a forbidden file (Fix My Street KML, by-ward work orders, raw grievances)")

    print("\nPHASE 4 RE-RUN  central run, test seed " + str(C.DASH_SEED) + f", placement {C.DASH_PLACEMENT}  [Simulated]")
    saved_cfg = rd.json(SAVED / "runs" / "central.json")
    saved_lock = rd.json(SAVED / "lock_22.json")
    cfg = R.default_cfg(mode=C.DASH_PLACEMENT)
    if as_json(cfg) != saved_cfg["cfg"]:
        stop("the central settings differ from the ones script 22 saved in runs/central.json")
    check(C.DASH_SEED in saved_lock["seeds"], f"seed {C.DASH_SEED} is one of the 20 test seeds script 22 scored")
    check(C.DASH_SEED not in C.SIM_SEEDS_TUNE, "the seed is not a tuning seed")
    grid = {"map": [float(x) for x in saved_cfg["grid"]["map"]]}
    for p in (C.PROCESSED / "osm" / "road_pieces.csv.gz", C.FIX_MY_STREET, C.PROCESSED / "sim" / "piece_trips.csv.gz",
              C.PROCESSED / "sim" / "cover_cells_res9.csv.gz", C.PROCESSED / "sim" / "jitter_res9_sd5.csv.gz"):
        rd.note(p)
    inp = R.Inputs()
    t0 = time.time()
    rows = pd.DataFrame(R.run_seed(C.DASH_SEED, cfg, inp, grid))
    new = E.label_methods(rows)
    saved = rd.csv(SAVED / "runs" / "central.csv", dtype={"param": str})
    diff = B.compare_saved(new, saved, C.DASH_SEED)
    if diff:
        for d in diff:
            print("PROBLEM  " + d)
        stop("the re-run does not reproduce script 22's saved seed " + str(C.DASH_SEED) + " numbers")
    mrow = new[new["method"] == "map"].iloc[0]
    check(True, f"map and flag-all rows equal script 22's saved seed {C.DASH_SEED} rows in every column ({time.time() - t0:.1f} s)")
    arr = B.seed_arrays(C.DASH_SEED, cfg, inp)
    fs = B.flags_summary(arr)
    check(fs["fa_cell_days"] == int(mrow["fa_cell_days"]) and fs["flagged_cell_days"] == int(mrow["flagged_cell_days"]),
          f"the saved posterior gives the same flags as the run: {fs['fa_cell_days']:,} false alarm cell-days, {fs['flagged_cell_days']:,} flagged cell-days")
    check(bool(np.isfinite(arr["post"]).all()) and float(arr["post"].min()) >= 0 and float(arr["post"].max()) <= 1, "every posterior lies between 0 and 1")

    out = C.DASH_DIR
    if out.exists():
        if out.name != "dashboard":
            stop("refusing to clear " + str(out))
        shutil.rmtree(out)
    (out / "city").mkdir(parents=True)
    (out / "tables").mkdir()
    (out / "geo").mkdir()
    outputs, label_rows, spec_bad = [], [], []

    pieces = rd.csv(C.PROCESSED / "osm" / "road_pieces.csv.gz")
    cov_tables = rd.csv(C.PROCESSED / "sim" / "cover_cells_res9.csv.gz")
    ctab = B.route_cell_table(arr, pieces, cov_tables)
    roadless = ctab["road_km"] == 0
    check(bool((ctab.loc[~roadless, "ward_no"] > 0).all()) and bool((ctab.loc[~roadless, "road_class"] != "none").all()) and bool((ctab.loc[roadless, "ward_no"] == -1).all()),
          f"{int((~roadless).sum()):,} route cells hold road in the wards (ward and road class set); {int(roadless.sum())} hold none (ward -1, never a pothole, {int(ctab.loc[roadless, 'false_alarm_days'].sum()):,} false alarm cell-days)")
    city_specs = {s["out"]: s for s in B.city_specs()}
    sp = city_specs["map_cells_101_P2.csv"]
    spec_bad += B.spec_problems(sp, ctab)
    ctab.to_csv(out / "city" / sp["out"], index=False)
    label_rows += B.column_rows(sp, ctab.columns)
    outputs.append(file_row(out / "city" / sp["out"], "city table", "Simulated", len(ctab)))

    sp = city_specs["seed101_metrics.csv"]
    mtab = new.copy()
    mtab["param"] = mtab["param"].astype(str)
    spec_bad += B.spec_problems(sp, mtab)
    mtab.to_csv(out / "city" / sp["out"], index=False)
    label_rows += B.column_rows(sp, mtab.columns)
    outputs.append(file_row(out / "city" / sp["out"], "city table", "Simulated", len(mtab)))

    for name, values, dec, what in (("posterior_101_P2.csv.gz", arr["post"], C.DASH_POST_DECIMALS, "posterior chance of a pothole per route cell and day"),
                                    ("potholes_101_P2.csv.gz", arr["count"], None, "simulated potholes standing per route cell and day")):
        wide = B.wide_table(arr, values, C.SIM_START_DATE, dec)
        wide.to_csv(out / "city" / name, index=False)
        label_rows.append(dict(file=name, column="*", role="metric", label="Simulated", note=what + "; one column per route cell, one row per day"))
        label_rows.append(dict(file=name, column="day", role="key", label="", note=""))
        label_rows.append(dict(file=name, column="date", role="key", label="", note=""))
        outputs.append(file_row(out / "city" / name, "city matrix", "Simulated", len(wide)))
        check(wide.shape[1] - 2 == int(arr["route"].sum()) and len(wide) == C.SIM_DAYS, f"{name}: {len(wide)} days x {wide.shape[1] - 2} route cells")

    print("\nGEOMETRY  from the saved script 17 roads and the ward map  [Measured; road class mapping Assumed]")
    wards = rd.geo(C.WARD_MAP)
    wf = B.ward_features(wards)
    fc_w = B.collection(wf)
    roads = rd.geo(C.PROCESSED / "osm" / "osm_roads.gpkg")
    rf = B.road_features(roads, ("arterial", "sub_arterial"))
    fc_r = B.collection(rf)
    write_json(out / "geo" / "wards.geojson", fc_w, compact=True)
    write_json(out / "geo" / "roads_main.geojson", fc_r, compact=True)
    outputs.append(file_row(out / "geo" / "wards.geojson", "geometry", "Measured", len(wf)))
    outputs.append(file_row(out / "geo" / "roads_main.geojson", "geometry", "Measured", len(rf)))
    wards_ref = rd.csv(C.FAIR_DIR / "wards_35.csv")
    check(sorted(int(f["properties"]["ward_no"]) for f in wf) == sorted(int(x) for x in wards_ref["ward_no"]), f"{len(wf)} ward polygons, the same ward numbers as wards_35.csv")
    km = {f["properties"]["road_class"]: f["properties"]["km_osm"] for f in rf}
    print(f"  ward polygons simplified at {C.DASH_SIMPLIFY_DEG} degrees; road lines for arterial and sub-arterial roads only ({km['arterial']:,.0f} and {km['sub_arterial']:,.0f} km); other roads are not drawn")
    check(all(f["geometry"]["coordinates"] for f in wf + rf), "no empty geometry")

    print("\nTABLES  copied from the saved results, one label per column")
    tables_meta = []
    for sp in specs:
        src = C.ROOT / sp["src"]
        dst = out / "tables" / sp["out"]
        df = rd.csv(src)
        bad = B.spec_problems(sp, df)
        spec_bad += bad
        rd.copy(src, dst)
        same = B.sha256_file(src) == B.sha256_file(dst)
        if not same:
            spec_bad.append(f"{sp['out']}: the copy differs from the source")
        label_rows += B.column_rows(sp, df.columns)
        outputs.append(file_row(dst, "table", sp["label"], len(df)))
        tables_meta.append(dict(out=sp["out"], src=sp["src"], rows=int(len(df)), columns=int(df.shape[1]), geo=sp["geo"]))
        used = sorted({r["label"] for r in B.column_rows(sp, df.columns) if r["role"] == "metric"})
        print(f"  {sp['out']:<42} {len(df):>6} rows {df.shape[1]:>3} columns  {used[0] if len(used) == 1 else 'mixed: ' + ', '.join(used)}")
    check(not spec_bad, f"{len(specs)} copied tables and 2 city tables: every column declared, no personal-looking column or value, copies equal their sources" + ("" if not spec_bad else ": " + "; ".join(spec_bad)))

    print("\nSUMMARY FILES  copied")
    json_rows = []
    for name, src, label in B.json_sources():
        dst = out / "tables" / name
        rd.copy(C.ROOT / src, dst)
        outputs.append(file_row(dst, "summary", label))
        json_rows.append(dict(file=name, label=label))
    lic = B.licence_rows()
    lsp = city_specs["licences.csv"]
    spec_bad_l = B.spec_problems(lsp, lic)
    lic.to_csv(out / "tables" / "licences.csv", index=False)
    label_rows += B.column_rows(lsp, lic.columns)
    outputs.append(file_row(out / "tables" / "licences.csv", "table", "Measured", len(lic)))
    check(not spec_bad_l and len(lic) >= 10, f"licences.csv: {len(lic)} datasets, {int((lic['status'] == 'Open').sum())} licence question(s) still open")

    labels = pd.DataFrame(label_rows)
    labels.to_csv(out / "labels.csv", index=False)
    lbad = B.labels_problems(labels)
    check(not lbad, f"labels.csv: {len(labels)} columns, {int((labels['role'] == 'metric').sum())} metric columns, each with one of {B.LABELS}" + ("" if not lbad else ": " + "; ".join(lbad)))
    by_label = labels[labels["role"] == "metric"].groupby("label").size().to_dict()
    print("  metric columns by label: " + ", ".join(f"{k} {v}" for k, v in sorted(by_label.items())))

    print("\nEXPECTED NUMBERS  saved summaries against the numbers in the context file")
    s33 = rd.json(C.ROOT / "results/phase6_33_schedule/summary_33.json")
    t39 = rd.csv(C.ROOT / "results/phase7_39_test/tests_39.csv")
    ebad = B.expected_problems(s33, t39)
    check(not ebad, "Phase 6 central repairs 1,536 / 2,000 / 2,000 and the eight Phase 7 rho values equal the saved summaries" + ("" if not ebad else ": " + "; ".join(ebad)))
    summ39 = rd.json(C.ROOT / "results/phase7_39_test/summary_39.json")
    check(summ39["overall"]["F3 against F0"] == "FIRM HELPS" and summ39["overall"]["F1 against F0"] == "FIRM HARMS", "Phase 7 fix verdicts: F3 FIRM HELPS, F1 FIRM HARMS")

    print("\nCOORDINATES  every map point inside the Bengaluru ward box or the PVS drive box")
    wb = wards.total_bounds
    bbox = B.box_from(wb, C.DASH_BOX_MARGIN_DEG)
    meta = rd.json(C.DEMO_ROADS_META)
    pbox = tuple(float(x) for x in meta["box"])
    check(not B.boxes_overlap(bbox, pbox), "the Bengaluru box and the PVS box do not overlap")
    for fc, name in ((fc_w, "wards.geojson"), (fc_r, "roads_main.geojson")):
        pts = B.collection_points(fc)
        check(bool(B.inside_box(bbox, pts[:, 0], pts[:, 1]).all()), f"{name}: {len(pts):,} points inside the Bengaluru box")
    check(bool(B.inside_box(bbox, ctab["lon"], ctab["lat"]).all()), f"map_cells_101_P2.csv: {len(ctab):,} cell centres inside the Bengaluru box")
    import h3
    centre = np.array([h3.cell_to_latlng(c) for c in ctab["cell"]], float).reshape(-1, 2)
    check(bool(np.allclose(centre[:, 0], ctab["lat"]) and np.allclose(centre[:, 1], ctab["lon"])), "each cell's lat and lon is its H3 centre")
    for t in tables_meta:
        if t["geo"] is None:
            continue
        df = rd.csv(out / "tables" / t["out"])
        if "lat" in df.columns and "lon" in df.columns:
            ok_pvs = B.inside_box(pbox, df["lon"], df["lat"]).all()
            in_blr = B.inside_box(bbox, df["lon"], df["lat"]).any()
            check(bool(ok_pvs) and not bool(in_blr), f"{t['out']}: {len(df)} points inside the PVS box and none on Bengaluru")
    other = [t["out"] for t in tables_meta if t["geo"] is None and any(c in rd.csv(out / "tables" / t["out"], nrows=1).columns for c in ("lat", "lon"))]
    check(not other, "no other table carries coordinates" + ("" if not other else ": " + ", ".join(other)))

    print("\nPRIVACY  names, phone numbers and forbidden files")
    names = [f for f in out.rglob("*") if f.is_file() and B.forbidden_path(f)]
    check(not names, "no forbidden file name in the bundle")
    check(not [p for p in rd.opened if B.forbidden_path(p)], f"{len(rd.opened)} files opened by this script, none forbidden")

    code = [C.ROOT / "irat" / n for n in ("sim_run.py", "sim_passes.py", "sim_map.py", "sim_truth.py", "bundle.py", "config.py")] + [Path(__file__)]
    sources = [dict(path=short(C.ROOT / s["src"]), sha256=B.sha256_file(C.ROOT / s["src"]), bytes=(C.ROOT / s["src"]).stat().st_size) for s in specs]
    sources += [dict(path=short(C.ROOT / j[1]), sha256=B.sha256_file(C.ROOT / j[1]), bytes=(C.ROOT / j[1]).stat().st_size) for j in jsons]
    for p in (C.WARD_MAP, C.PROCESSED / "osm" / "osm_roads.gpkg", C.PROCESSED / "osm" / "road_pieces.csv.gz", C.PROCESSED / "sim" / "piece_trips.csv.gz",
              C.PROCESSED / "sim" / "cover_cells_res9.csv.gz", C.PROCESSED / "sim" / "jitter_res9_sd5.csv.gz", Path(C.FIX_MY_STREET), SAVED / "runs" / "central.csv",
              SAVED / "runs" / "central.json", SAVED / "lock_22.json", C.DEMO_ROADS_META):
        sources.append(dict(path=short(p), sha256=B.sha256_file(p), bytes=Path(p).stat().st_size))
    manifest = dict(
        script="46", seed=C.DASH_SEED, placement=C.DASH_PLACEMENT, start_date=C.SIM_START_DATE, days=C.SIM_DAYS, settings=as_json(cfg),
        boxes=dict(bengaluru=list(bbox), pvs=list(pbox)), sources=sources, outputs=outputs, code=[dict(path=short(p), sha256=B.sha256_file(p)) for p in code],
        labels_file="labels.csv", problems=problems, label_set=list(B.LABELS),
        meaning=dict(Measured="computed on public data", Simulated="computed from public inputs and a model", Assumed="a setting chosen with a stated range", Demo="the demo pipeline's priority and repair output"))
    write_json(out / "manifest.json", manifest)

    C.DASH_RESULTS.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out / "manifest.json", C.DASH_RESULTS / "manifest_46.json")
    labels.to_csv(C.DASH_RESULTS / "labels_46.csv", index=False)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    write_json(C.DASH_RESULTS / "summary_46.json", dict(
        script="46", seed=C.DASH_SEED, placement=C.DASH_PLACEMENT, route_cells=int(len(ctab)), flagged_cell_days=fs["flagged_cell_days"], fa_cell_days=fs["fa_cell_days"],
        map_row={k: (None if pd.isna(v) else float(v)) for k, v in mrow.items() if k not in ("method", "param")}, tables=len(specs) + 3, summaries=len(jsons),
        wards=len(wf), road_features=len(rf), metric_columns_by_label=by_label, bundle_bytes=int(size), problems=problems,
        labels="Simulated city run (test seed 101, placement P2); copied tables keep the label of their phase"))

    print("\nSUMMARY (46)  dashboard bundle for the Bengaluru pages  [labels per column in labels.csv]")
    print(f"re-run of test seed {C.DASH_SEED}, placement {C.DASH_PLACEMENT}: equal to script 22's saved numbers  [Simulated]")
    print(f"  map at posterior {C.MATCH_FA_THRESHOLD}: {fs['fa_cell_days']:,} false alarm cell-days, {fs['flagged_cell_days']:,} flagged cell-days, "
          f"{float(mrow['detect_route_never']):.3f} of covered potholes never flagged, {float(mrow['repair_never']):.3f} of repairs never cleared")
    print(f"  {len(ctab):,} route cells, {C.SIM_DAYS} days from {C.SIM_START_DATE}; flagged at the end: {int((ctab['posterior_end'] >= C.MATCH_FA_THRESHOLD).sum()):,} cells; "
          f"never flagged: {int((ctab['first_flag_day'] < 0).sum()):,} cells")
    print(f"bundle: {len(specs) + 3} tables, {len(jsons)} summaries, 2 matrices, 2 geometry files, labels.csv, manifest.json; {size / 1e6:.1f} MB in {short(out)}")
    print(f"  sources hashed: {len(sources)}; code hashed: {len(code)}")
    print(f"minutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

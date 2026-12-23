import hashlib
import json
import re
import shutil
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from irat import config as C
from irat import sim_map as M
from irat import sim_passes as P
from irat import sim_truth as S

LABELS = ("Measured", "Simulated", "Assumed", "Demo")
NAME_WORDS = ("name", "phone", "mobile", "email", "address", "contact")
NAME_OK = ("ward_name",)
FORBIDDEN_PATH_PARTS = (".kml", "ward 24", "ward 98", "by_ward_work", "citizen-grievances", "work_orders_by_ward")
PHONE_VALUE = re.compile(r"^\+?[\d\s\-()]{10,16}$")
DATE_VALUE = re.compile(r"^\d{4}-\d{2}-\d{2}")
WEAKEST = ("Measured", "Simulated", "Demo", "Assumed")


def sha256_file(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def forbidden_path(path):
    low = str(path).lower().replace("\\", "/")
    return any(part in low for part in FORBIDDEN_PATH_PARTS)


def forbidden_columns(columns):
    return [c for c in columns if any(w in str(c).lower() for w in NAME_WORDS) and str(c) not in NAME_OK]


def phone_like(values):
    out = []
    for v in pd.Series(values).dropna().astype(str).unique():
        digits = sum(ch.isdigit() for ch in v)
        if digits >= 10 and PHONE_VALUE.match(v) and not DATE_VALUE.match(v):
            out.append(v)
    return out


def weakest(labels):
    labels = [x for x in labels if x]
    return max(labels, key=WEAKEST.index) if labels else ""


class Reader:
    def __init__(self):
        self.opened = []

    def note(self, path):
        p = Path(path)
        if forbidden_path(p):
            raise PermissionError(f"forbidden file: {p}")
        self.opened.append(str(p))

    def csv(self, path, **kw):
        self.note(path)
        return pd.read_csv(path, **kw)

    def json(self, path):
        self.note(path)
        return json.loads(Path(path).read_text())

    def geo(self, path):
        import geopandas as gpd
        self.note(path)
        return gpd.read_file(path)

    def copy(self, src, dst):
        self.note(src)
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


def spec(out, src, label, keys=(), cats=(), over=None, note="", geo=None):
    return dict(out=out, src=src, label=label, keys=tuple(keys), cats=tuple(cats), over=dict(over or {}), note=note, geo=geo)


def column_rows(sp, columns):
    rows = []
    for c in columns:
        if c in sp["keys"]:
            rows.append(dict(file=sp["out"], column=c, role="key", label="", note=""))
        else:
            rows.append(dict(file=sp["out"], column=c, role="metric", label=sp["over"].get(c, sp["label"]), note=sp["note"]))
    return rows


def spec_problems(sp, df):
    bad = []
    cols = list(df.columns)
    missing = [c for c in list(sp["keys"]) + list(sp["cats"]) + list(sp["over"]) if c not in cols]
    if missing:
        bad.append(f"{sp['out']}: columns not in the file: {missing}")
    names = forbidden_columns(cols)
    if names:
        bad.append(f"{sp['out']}: column names that look personal: {names}")
    for c in cols:
        text = not (pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]))
        if text and c not in sp["keys"] and c not in sp["cats"]:
            bad.append(f"{sp['out']}: text column {c} is not declared as a key or a category")
        if text:
            ph = phone_like(df[c])
            if ph:
                bad.append(f"{sp['out']}: {c} holds phone-like values ({len(ph)})")
    for c, lab in sp["over"].items():
        if lab not in LABELS:
            bad.append(f"{sp['out']}: label {lab} for {c} is not one of {LABELS}")
    if sp["label"] not in LABELS:
        bad.append(f"{sp['out']}: label {sp['label']} is not one of {LABELS}")
    return bad


def labels_problems(labels):
    bad = []
    metric = labels[labels["role"] == "metric"]
    off = metric[~metric["label"].isin(LABELS)]
    if len(off):
        bad.append(f"{len(off)} metric column(s) without a valid label: {sorted(set(off['file']))}")
    keyed = labels[(labels["role"] == "key") & (labels["label"] != "")]
    if len(keyed):
        bad.append("a key column carries a label")
    return bad


def box_from(bounds, margin):
    w, s, e, n = (float(x) for x in bounds)
    return (w - margin, s - margin, e + margin, n + margin)


def inside_box(box, lon, lat):
    w, s, e, n = box
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    return (lon >= w) & (lon <= e) & (lat >= s) & (lat <= n)


def boxes_overlap(a, b):
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def geometry_points(geom):
    kind = geom["type"]
    if kind == "Point":
        return [geom["coordinates"]]
    if kind in ("LineString", "MultiPoint"):
        return list(geom["coordinates"])
    if kind in ("Polygon", "MultiLineString"):
        return [p for part in geom["coordinates"] for p in part]
    if kind == "MultiPolygon":
        return [p for poly in geom["coordinates"] for part in poly for p in part]
    raise ValueError(kind)


def round_nested(obj, nd):
    if isinstance(obj, (list, tuple)):
        return [round_nested(x, nd) for x in obj]
    if isinstance(obj, float):
        return round(obj, nd)
    return obj


def feature(geom, props, nd=C.DASH_COORD_DECIMALS):
    from shapely.geometry import mapping
    g = mapping(geom)
    return dict(type="Feature", properties=props, geometry=dict(type=g["type"], coordinates=round_nested(g["coordinates"], nd)))


def collection(features):
    return dict(type="FeatureCollection", features=features)


def collection_points(fc):
    pts = []
    for f in fc["features"]:
        pts.extend(geometry_points(f["geometry"]))
    return np.asarray(pts, float)


def ward_features(wards, tol=C.DASH_SIMPLIFY_DEG):
    out = []
    for r in wards.itertuples():
        g = r.geometry.simplify(tol, preserve_topology=True)
        if g.is_empty:
            g = r.geometry
        out.append(feature(g, dict(ward_no=int(r.WARD_NO), ward_name=str(r.WARD_NAME))))
    return out


def road_features(roads, classes, tol=C.DASH_SIMPLIFY_DEG / 2):
    from shapely.geometry import MultiLineString
    out = []
    for cls in classes:
        sub = roads[roads["road_class"] == cls]
        lines = []
        for g in sub.geometry:
            s = g.simplify(tol, preserve_topology=False)
            if s.is_empty or s.length == 0:
                continue
            lines.extend(list(s.geoms) if s.geom_type == "MultiLineString" else [s])
        out.append(feature(MultiLineString(lines), dict(road_class=cls, edges=int(len(sub)), km_osm=round(float(sub["osm_length_m"].sum()) / 1000.0, 1))))
    return out


def seed_arrays(seed, cfg, inp):
    cov, _ = inp.cov(cfg["res"], cfg["gps_sd"])
    days = C.SIM_DAYS
    mean = S.mean_from_median(cfg["repair_median"])
    months = S.day_months(C.SIM_START_DATE, days)
    rates = S.arrival_rates(inp.standing, mean, cfg["arrival_scale"], months, C.SIM_MONSOON_MONTHS, cfg["monsoon_mult"])
    truth = S.make_truth(seed, inp.probs(cfg["mode"]), inp.standing, mean, rates, cfg["arrival_scale"])
    ps = P.simulate_passes(seed, truth, cov, share=cfg["share"], d=cfg["d"], fa_per_km=cfg["fa"], repeat_share=cfg["repeat_share"], repeat_p=cfg["repeat_p"])
    ncell = len(cov["cells"])
    route = cov["N"].sum(axis=0) > 0
    pidx = truth["piece_idx"].to_numpy()
    cell_idx = cov["piece_cell"][pidx]
    appear, repair = truth["appear_day"].to_numpy(), truth["repair_day"].to_numpy()
    count = M.cell_counts(appear, repair, cell_idx, days, ncell)
    map_fa = cfg["fa"] if cfg["map_fa"] is None else cfg["map_fa"]
    q_map = 1.0 - np.exp(-map_fa * cov["Lbar_m"] / 1000.0)
    post = M.map_posterior(ps["n_pass"], ps["n_seen"], q_map, cfg["d"] if cfg["map_d"] is None else cfg["map_d"], cfg["prior"], C.MAP_Q_FLOOR, C.MAP_ODDS_CLIP)
    flags = M.map_flags(post, C.MATCH_FA_THRESHOLD, route)
    return dict(cells=list(cov["cells"]), route=route, post=post, count=count, flags=flags, n_pass=ps["n_pass"], n_seen=ps["n_seen"], days=days)


def flags_summary(arr):
    flags, count = arr["flags"], arr["count"]
    return dict(fa_cell_days=int((flags & (count == 0)).sum()), flagged_cell_days=int(flags.sum()))


def compare_saved(new, saved, seed, methods=("map", "flag_all")):
    bad = []
    ignore = {"seed", "method", "param"}
    for m in methods:
        a = new[new["method"] == m]
        b = saved[(saved["seed"] == seed) & (saved["method"] == m)]
        if len(a) != 1 or len(b) != 1:
            bad.append(f"{m}: {len(a)} new row(s), {len(b)} saved row(s) for seed {seed}")
            continue
        a, b = a.iloc[0], b.iloc[0]
        for c in b.index:
            if c in ignore or c not in a.index:
                continue
            x, y = a[c], b[c]
            both_nan = pd.isna(x) and pd.isna(y)
            if both_nan:
                continue
            if pd.isna(x) or pd.isna(y) or not np.isclose(float(x), float(y), rtol=1e-9, atol=1e-12):
                bad.append(f"{m} {c}: new {x} saved {y}")
    return bad


def route_cell_table(arr, pieces, cov_tables, res=9):
    cells = np.asarray(arr["cells"], dtype=object)
    keep = np.nonzero(arr["route"])[0]
    ids = cells[keep]
    col = f"cell_res{res}"
    pc = pieces[pieces[col].isin(set(ids))]
    km = pc.groupby(col)["length_m"].sum() / 1000.0
    ward = pc.groupby(col)["ward_no"].agg(lambda s: int(s.value_counts().idxmax()))
    cls = pc.groupby([col, "road_class"])["length_m"].sum().reset_index().sort_values([col, "length_m"], ascending=[True, False]).drop_duplicates(col).set_index(col)["road_class"]
    ll = np.array([h3.cell_to_latlng(c) for c in ids], float).reshape(-1, 2)
    post, count, flags = arr["post"][:, keep], arr["count"][:, keep], arr["flags"][:, keep]
    first = np.where(flags.any(axis=0), flags.argmax(axis=0), -1)
    ct = cov_tables.set_index("cell").reindex(ids)
    return pd.DataFrame(dict(
        cell=ids, lat=ll[:, 0], lon=ll[:, 1], ward_no=ward.reindex(ids).fillna(-1).astype(int).to_numpy(),
        road_class=cls.reindex(ids).fillna("none").to_numpy(), road_km=km.reindex(ids).fillna(0.0).to_numpy(),
        trips_wd=ct["N_wd"].to_numpy(), trips_sat=ct["N_sat"].to_numpy(), trips_sun=ct["N_sun"].to_numpy(), mean_route_m=ct["Lbar_m"].to_numpy(),
        potholes_day0=count[0], potholes_end=count[-1], posterior_end=post[-1].astype(float), flagged_days=flags.sum(axis=0),
        false_alarm_days=(flags & (count == 0)).sum(axis=0), first_flag_day=first))


def wide_table(arr, values, start_date, decimals=None):
    keep = np.nonzero(arr["route"])[0]
    cells = np.asarray(arr["cells"], dtype=object)[keep]
    m = values[:, keep]
    if decimals is not None:
        m = np.round(m.astype(float), decimals)
    out = pd.DataFrame(m, columns=list(cells))
    dates = pd.date_range(start_date, periods=len(out), freq="D").strftime("%Y-%m-%d")
    out.insert(0, "date", dates)
    out.insert(0, "day", np.arange(len(out)))
    return out


def expected_problems(summary33, tests39):
    bad = []
    got = {k: int(v["repaired"]) for k, v in summary33["central"].items()}
    want = {"ranked list": 1536, "greedy per rupee": 2000, "OR-Tools CP-SAT": 2000}
    if got != want:
        bad.append(f"Phase 6 central repairs {got}, expected {want}")
    t = tests39.set_index(["placement", "test"])["est"]
    want7 = {("P2", "T1 rho C0"): -0.16, ("P2", "T1 rho F0"): 0.01, ("P2", "T1 F0 minus C0"): 0.17, ("P2", "T2 rho C0 vs F0"): 0.04,
             ("P1", "T1 rho C0"): -0.24, ("P1", "T1 rho F0"): 0.08, ("P1", "T1 F0 minus C0"): 0.32, ("P1", "T2 rho C0 vs F0"): -0.50}
    for k, v in want7.items():
        if k not in t.index or round(float(t[k]), 2) != v:
            bad.append(f"Phase 7 {k[0]} {k[1]}: {t.get(k, 'missing')}, expected {v}")
    return bad


def licence_rows():
    rows = [
        ("OpenStreetMap (Bengaluru, Chicago, Rajshahi, PVS drive area)", "ODbL", "road lines, road class, cells", "Checked"),
        ("BMTC bus routes (Vonter/bmtc-gtfs)", "ODbL 1.0", "bus coverage; a timetable, not real runs", "Checked"),
        ("BBMP citizen grievances, Sahaaya (Vonter)", "ODbL", "complaints per ward", "Checked"),
        ("BBMP Fix My Street (cleaned copy)", "Public domain (OpenCity)", "pothole sizes, costs, ward counts", "Checked"),
        ("Bengaluru ward census 2011 and ward map", "CC BY-SA 3.0", "population, SC/ST share, literacy, polygons", "Checked"),
        ("BBMP work orders, categorised 2018 to 2023", "Public domain (OpenCity)", "road spending per ward", "Checked"),
        ("Bengaluru Traffic Police crash data", "Public domain (OpenCity)", "harm score", "Checked"),
        ("Open-Meteo (Chicago)", "CC BY 4.0", "rain features", "Checked"),
        ("RoadSens-4M", "CC BY 4.0 (dataset record); videos hosted separately by the authors", "tracking and fusion tests, both demo pages", "Checked"),
        ("PVS drives 3, 6 and 9", "CC BY-NC-ND 4.0", "early software test, not shown on this site", "Reported"),
        ("Chicago Potholes Patched and 311", "City of Chicago Data Terms of Use", "training and testing the prediction", "Checked"),
        ("IMD gridded rainfall (0.25 degree)", "Free download from IMD Pune; research use, cite Pai et al. 2014", "Bengaluru ward rain", "Reported"),
        ("Chennai MTC GTFS (ungalsoththu)", "ODbL / PDDL (README), MIT (LICENSE file)", "second city bus coverage", "Open"),
    ]
    return pd.DataFrame(rows, columns=["dataset", "licence", "used_for", "status"])


def city_specs():
    return [
        spec("map_cells_101_P2.csv", None, "Simulated", keys=("cell", "ward_no"), cats=("road_class",),
             over={"lat": "Measured", "lon": "Measured", "road_class": "Assumed", "road_km": "Measured", "trips_wd": "Measured", "trips_sat": "Measured",
                   "trips_sun": "Measured", "mean_route_m": "Measured"}, note="Phase 4 central run, test seed 101, placement P2", geo="bengaluru"),
        spec("seed101_metrics.csv", None, "Simulated", keys=("seed", "method", "param"), note="re-run of script 22's seed 101"),
        spec("licences.csv", None, "Measured", keys=("dataset", "licence", "used_for", "status"))]


def table_specs():
    sim, mea = "Simulated", "Measured"
    r4, r5, r6, r7, r8 = "results/phase4_22_test/", "results/phase5_", "results/phase6_", "results/phase7_", "results/phase8_45_demo/"
    wards_over = {k: sim for k in ("repaired_ranked_list", "repaired_greedy_per_rupee", "repaired_OR_Tools_CP_SAT", "repaired_share_ranked_list",
                                   "repaired_share_greedy_per_rupee", "repaired_share_OR_Tools_CP_SAT")}
    wards_over.update({k: "Assumed" for k in ("p1_share", "p2_share", "p1_standing_per_km", "p2_standing_per_km")})
    sens_cats = ("T1", "T2", "label") + tuple(f"F{i}_{k}" for i in range(1, 5) for k in ("verdict", "why"))
    return [
        spec("phase4_methods_22.csv", r4 + "methods_22.csv", sim, keys=("method", "metric", "variant", "seeds")),
        spec("phase4_compare_22.csv", r4 + "compare_22.csv", sim, keys=("baseline", "metric", "variant"), cats=("verdict",)),
        spec("phase4_breakeven_22.csv", r4 + "breakeven_22.csv", sim, keys=("map_belief", "baseline", "metric"), cats=("kind",)),
        spec("phase5_metrics_29.csv", r5 + "29_test/metrics_29.csv", mea, keys=("model",)),
        spec("phase5_differences_29.csv", r5 + "29_test/differences_29.csv", mea, keys=("model", "versus", "metric")),
        spec("phase5_metrics_30.csv", r5 + "30_transfer/metrics_30.csv", mea, keys=("model",)),
        spec("phase5_differences_30.csv", r5 + "30_transfer/differences_30.csv", mea, keys=("model", "versus", "metric")),
        spec("phase5_transfer_predictions_30.csv.gz", "data/processed/bengaluru/transfer_predictions_30.csv.gz", mea, keys=("ward_no", "target_month"),
             note="model output scored against real complaints (script 30)"),
        spec("phase6_comparison_32.csv", r6 + "32_rankings/comparison_32.csv", sim, keys=("method",), cats=("verdict", "compared_on")),
        spec("phase6_bands_32.csv", r6 + "32_rankings/bands_32.csv", sim, keys=("method",)),
        spec("phase6_ward_top_32.csv", r6 + "32_rankings/ward_top_32.csv", sim, keys=("ward_no",), over={"potholes": mea}),
        spec("phase6_grid_33.csv", r6 + "33_schedule/grid_33.csv", sim, keys=("budget_share", "crew", "scheduler", "central"), cats=("binding",)),
        spec("phase6_zone_share_33.csv", r6 + "33_schedule/zone_share_33.csv", sim, keys=("scheduler", "zone")),
        spec("phase6_solver_33.csv", r6 + "33_schedule/solver_33.csv", sim, keys=("budget_share", "crew"), cats=("status",)),
        spec("phase6_side_33.csv", r6 + "33_schedule/side_33.csv", sim, keys=("objective",), cats=("status",)),
        spec("phase6_seeds_33.csv", r6 + "33_schedule/seeds_33.csv", sim, keys=("seed",), cats=("status", "verdict")),
        spec("phase6_schedule_summary_34.csv", r6 + "34_sensitivity/schedule_summary_34.csv", sim, keys=("variant",), cats=("verdict", "solver_status")),
        spec("phase6_ranking_34.csv", r6 + "34_sensitivity/ranking_34.csv", sim, keys=("variant", "method"), cats=("compared_on",)),
        spec("phase6_selected_33.csv.gz", "data/processed/decide/selected_33.csv.gz", sim, keys=("fms_row", "ward_no", "zone"), cats=("road_class",),
             over={"repair_mm": mea, "cost_int": mea, "road_class": mea}),
        spec("phase7_wards_35.csv", "data/processed/fairness/wards_35.csv", mea, keys=("ward_no", "ward_name"), over=wards_over),
        spec("phase7_gaps_36.csv", r7 + "36_measured/gaps_36.csv", mea, keys=("trait", "measure", "group"), cats=("verdict",)),
        spec("phase7_moran_36.csv", r7 + "36_measured/moran_36.csv", mea, keys=("variable", "kind")),
        spec("phase7_fixes_39.csv", r7 + "39_test/fixes_39.csv", sim, keys=("placement", "mode"), cats=("verdict", "why")),
        spec("phase7_modes_39.csv", r7 + "39_test/modes_39.csv", sim, keys=("placement", "mode"), cats=("rho_label",)),
        spec("phase7_tests_39.csv", r7 + "39_test/tests_39.csv", sim, keys=("placement", "test"), cats=("verdict",)),
        spec("phase7_wards_39.csv", r7 + "39_test/wards_39.csv", sim, keys=("ward_no", "placement"), over={"trait": mea}),
        spec("phase7_sensitivity_40.csv", r7 + "40_sensitivity/sensitivity_40.csv", sim, keys=("variant", "placement"), cats=sens_cats),
        spec("phase7_coverage_41.csv", r7 + "41_chennai/coverage_41.csv", "Assumed", keys=("city", "variant", "group"), over={"road_km": mea},
             note="Bengaluru rows are Measured on BMTC shapes; Chennai routes are Assumed; the weaker label holds for the column"),
        spec("phase7_contrasts_41.csv", r7 + "41_chennai/contrasts_41.csv", "Assumed", keys=("city", "variant", "contrast"),
             note="Bengaluru rows are Measured on BMTC shapes; Chennai routes are Assumed; the weaker label holds for the column"),
        spec("phase4_road_km_by_ward.csv", "results/phase4_17_osm/road_km_by_ward.csv", mea, keys=("ward_no",)),
        spec("demo_tracks_45.csv", r8 + "tracks.csv", mea, keys=("drive", "track", "cell"), cats=("surface",), geo="pvs",
             over={"gps_ok": mea}, note="position rule Assumed; drive 9 time shift Assumed"),
        spec("demo_cells_45.csv", r8 + "cells.csv", mea, keys=("cell",), cats=("road_class",), geo="pvs",
             over={"post_after_d3": sim, "post_after_d6": sim, "post_after_d9": sim, "flagged": sim, "road_class": "Assumed"}),
        spec("demo_priority_45.csv", r8 + "priority.csv", "Demo", keys=("cell",), cats=("surface", "road_class", "severity_grade", "band"),
             over={"tracks": mea, "surface": mea, "potholes": "Assumed", "road_class": "Assumed", "road_matched": "Assumed", "severity_grade": "Assumed",
                   "S": "Assumed", "T": "Assumed", "C": sim}),
        spec("demo_repairs_45.csv", r8 + "repairs.csv", "Demo", keys=("cell",), cats=("surface", "road_class", "severity_grade", "band"),
             over={"tracks": mea, "surface": mea, "potholes": "Assumed", "road_class": "Assumed", "road_matched": "Assumed", "severity_grade": "Assumed",
                   "S": "Assumed", "T": "Assumed", "C": sim})]


def json_sources():
    return [("phase4_summary_22.json", "results/phase4_22_test/summary_22.json", "Simulated"),
            ("phase5_summary_29.json", "results/phase5_29_test/summary_29.json", "Measured"),
            ("phase5_summary_30.json", "results/phase5_30_transfer/summary_30.json", "Measured"),
            ("phase6_summary_32.json", "results/phase6_32_rankings/summary_32.json", "Simulated"),
            ("phase6_summary_33.json", "results/phase6_33_schedule/summary_33.json", "Simulated"),
            ("phase7_summary_36.json", "results/phase7_36_measured/summary_36.json", "Measured"),
            ("phase7_summary_39.json", "results/phase7_39_test/summary_39.json", "Simulated"),
            ("phase7_summary_41.json", "results/phase7_41_chennai/summary_41.json", "Assumed"),
            ("demo_summary_45.json", "results/phase8_45_demo/summary_45.json", "Demo")]

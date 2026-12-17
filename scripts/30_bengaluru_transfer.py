# ---------------------------------------------------------------------------
# IRAT major project | Phase 5 (prediction) | Tier 3 | script 30
#
# WHAT IT DOES
#   The transfer test of the Phase 5 design (section 8): does a model trained only on Chicago rank Bengaluru's
#   198 wards by next month's pothole complaints?
#     1. Chicago, H3 cells of config.TRANSFER_H3_RES (about 5.2 sq km) x month: boosted trees (LightGBM, the B3
#        type; the graph model gave no gain on the test years) on the features both cities have. Training and
#        validation months as in scripts 26 and 27.
#     2. Bengaluru, ward x month: citizen pothole complaints (Sahaaya), IMD rain, OSM road km per class.
#     3. History and rain are standardised inside each city (mean and standard deviation of that city's
#        training months), so the two cities are on one scale.
#   Compared on Bengaluru 2023 and 2024:
#     B0             last month's complaints          B1  same month last year, and the 12-month mean
#     Chicago        the Chicago model, no Bengaluru training (zero-shot)
#     Bengaluru      the same trees trained on Bengaluru up to 2022 (settings chosen holding out 2022)
#   Per month: Spearman rank correlation of the wards and the share of complaints in the 20 wards ranked
#   highest; over all rows: average precision (PR-AUC) of "at least one complaint". 95% intervals by resampling
#   months (config.BOOTSTRAP_N).
#   Exit rule, fixed before testing: "transfers" if the Chicago model beats B0 on Spearman AND top-20 share,
#   both intervals above zero; otherwise "did not transfer".
#   Complaints are where potholes were reported, not where they are. Only four columns of the complaint file are
#   read (irat/wards.py): no staff names.
#   Writes results/phase5_30_transfer/: metrics_30.csv, monthly_30.csv, differences_30.csv, summary_30.json,
#   lock_30.json, and data/processed/bengaluru/transfer_predictions_30.csv.gz (not in Git).
#
# NEEDS  the outputs of scripts 02, 17, 23 (raw files), 24 and 25.
#
# HOW TO RUN (laptop, D:\irat-major, inside .venv)
#   python -m pytest tests\test_bengaluru_transfer.py -q
#   python scripts\30_bengaluru_transfer.py --rehearsal   first: 2022 stands in for 2023-2024, no complaint from
#                                                         2023 or later is used; output not in Git
#   python scripts\30_bengaluru_transfer.py               the real run, once. About 5 minutes [Assumed]
#
# EXPECTED  both end with ALL CHECKS PASSED; 198 wards. No score is expected in advance.
#
# PASTE BACK
#   Everything from "SUMMARY (30)" to the end (rehearsal first).
# ---------------------------------------------------------------------------
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C  # noqa: E402


def load_script(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


b = load_script("base27_for30", "27_chicago_baselines.py")
t29 = load_script("test29_for30", "29_chicago_test.py")
m26 = b.m26

SHARED_RAIN = ("rain_mm", "heavy_rain_days")             # freeze-thaw has no meaning in Bengaluru
FEATURES = list(m26.HISTORY + m26.NEIGHBOUR + SHARED_RAIN + m26.ROAD + ("month_of_year",))
SCALED = list(m26.HISTORY + m26.NEIGHBOUR + SHARED_RAIN)  # standardised inside each city
TOP_WARDS = 20                                           # design section 8
FIRST_COMPLAINT_MONTH = "2020-02"                        # the complaint file starts here
EVAL_YEARS = (2023, 2024)                                # design section 8
REHEARSAL_YEARS = (2022, 2022)
TOUCH_M = 10.0                                           # [Assumed] wards closer than 2 x this are neighbours
RULES = {"B0": "n_t", "B1_same_month": "same_month_ly", "B1_mean12": "mean12"}
MODELS = tuple(RULES) + ("Chicago", "Bengaluru")
COMPARE = (tuple(("Chicago", v) for v in tuple(RULES) + ("Bengaluru",))
           + tuple(("Bengaluru", v) for v in RULES))

RES_DIR = C.RESULTS / "phase5_30_transfer"
OUT_DIR = C.PROCESSED / "bengaluru"
REHEARSAL_DIR = C.PROCESSED / "transfer_rehearsal_30"
CHICAGO_PIECES = C.PROCESSED / "chicago" / "road_pieces_chicago.csv.gz"
WARD_PIECES = C.PROCESSED / "osm" / "road_pieces.csv.gz"
WARD_ROADS = C.PROCESSED / "osm" / "osm_roads.gpkg"
WARD_RAIN = C.PROCESSED / "weather" / "bengaluru_ward_rain_monthly.csv.gz"
CHICAGO_WEATHER = C.PROCESSED / "weather" / "chicago_weather_monthly.csv"
WARD_KM = C.RESULTS / "phase4_17_osm" / "road_km_by_ward.csv"
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text, flush=True)
    if not ok:
        problems.append(text)
    return ok


# ---------------- pure functions (tested in tests/test_bengaluru_transfer.py) ----------------
def month_range(first, last):
    return [str(p) for p in pd.period_range(first, last, freq="M")]


def table(M, rain, road_km, months, A, units):
    """One row per unit and month t with a target month t+1 that has a count. M: counts, units x months (NaN in
    gap months); rain: units x months x 2 (rain_mm, heavy_rain_days); road_km: units x 6; A: neighbour matrix.
    Every feature uses data up to month t only."""
    shape = M.shape
    F = m26.history_features(M)
    F.update({f"nb_{h}": m26.neighbour_mean(A, F[h]) for h in m26.HISTORY})
    for k, name in enumerate(SHARED_RAIN):
        F[name] = rain[:, :, k]
    for k, name in enumerate(m26.ROAD):
        F[name] = np.broadcast_to(road_km[:, k][:, None], shape)
    F["month_of_year"] = np.broadcast_to(np.array([int(m[5:]) for m in months]), shape)
    t = [j for j in range(len(months) - 1) if np.isfinite(M[:, j + 1]).all()]
    data = {"unit": np.tile(np.asarray(units), len(t)),
            "target_month": np.repeat([months[j + 1] for j in t], len(units))}
    for name in FEATURES:
        data[name] = F[name][:, t].T.ravel()
    y = M[:, [j + 1 for j in t]].T.ravel()
    data["y_count"], data["y_any"] = y, (y >= 1).astype(int)
    return pd.DataFrame(data)


def standardise(d, fit_rows):
    """A copy of d with the SCALED columns as (x - mean) / sd, mean and sd from fit_rows only. A column with no
    spread is only centred. Missing values stay missing."""
    mean = fit_rows[SCALED].mean()
    sd = fit_rows[SCALED].std(ddof=0).replace(0.0, 1.0).fillna(1.0)
    out = d.copy()
    out[SCALED] = (d[SCALED] - mean) / sd
    return out


def spearman(a, b_):
    """Rank correlation; NaN when one side does not vary."""
    x, y = rankdata(a), rankdata(b_)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def per_month(months, y_count, y_any, preds, k):
    rows = []
    months = np.asarray(months)
    for name, (score, count) in preds.items():
        for m in sorted(set(months)):
            i = months == m
            rows.append(dict(model=name, month=m, spearman=spearman(count[i], y_count[i]),
                             top_share=b.top_share(y_count[i], count[i], k), ap=b.Ranked(y_any[i], score[i]).ap(),
                             base_rate=float(y_any[i].mean())))
    return pd.DataFrame(rows)


def compare(rows, preds, k=TOP_WARDS, n_draws=C.BOOTSTRAP_N):
    """Metrics, per month and differences with 95% intervals over months."""
    y_any, y_count = rows["y_any"].to_numpy(float), rows["y_count"].to_numpy(float)
    months = rows["target_month"].to_numpy()
    index = pd.factorize(months, sort=True)[0]
    draws = b.month_draws(index.max() + 1, n_draws)
    monthly = per_month(months, y_count, y_any, preds, k)
    ranked = {n: b.Ranked(y_any, s) for n, (s, _) in preds.items()}
    values = {n: {m: monthly[monthly["model"] == n].sort_values("month")[m].to_numpy() for m in ("spearman", "top_share")}
              for n in preds}
    boot = {n: {m: v[draws].mean(axis=1) for m, v in values[n].items()} for n in preds}
    point = {n: {m: float(v.mean()) for m, v in values[n].items()} for n in preds}
    for n in preds:
        boot[n]["ap"] = b.bootstrap_ap(ranked[n], index, draws)
        point[n]["ap"] = ranked[n].ap()
    metrics = []
    for n in preds:
        r = dict(model=n)
        for m in ("spearman", "top_share", "ap"):
            r[m] = point[n][m]
            r[m + "_low"], r[m + "_high"] = b.interval(boot[n][m])
        metrics.append(r)
    diffs = []
    for model, versus in COMPARE:
        for m in ("spearman", "top_share", "ap"):
            lo, hi = b.interval(boot[model][m] - boot[versus][m])
            diffs.append(dict(model=model, versus=versus, metric=m, difference=point[model][m] - point[versus][m],
                              low=lo, high=hi))
    return pd.DataFrame(metrics), monthly, pd.DataFrame(diffs)


def transfers(diffs):
    d = diffs[(diffs["model"] == "Chicago") & (diffs["versus"] == "B0") & (diffs["metric"].isin(["spearman", "top_share"]))]
    if len(d) != 2:
        raise ValueError("missing the differences against B0")
    return bool((d["low"] > 0).all())


def fit_trees(train, valid):
    """Yes/no and count trees, settings and rounds chosen on valid (grid of script 27)."""
    import lightgbm as lgb
    out = {}
    for objective, label in (("binary", "y_any"), ("poisson", "y_count")):
        best = None
        for extra in b.TREE_GRID:
            params = dict(objective=objective, metric="average_precision" if objective == "binary" else "poisson",
                          learning_rate=b.TREE_RATE, seed=b.SEED, deterministic=True, force_row_wise=True,
                          verbosity=-1, **extra)
            dtrain = lgb.Dataset(train[FEATURES], label=train[label])
            model = lgb.train(params, dtrain, num_boost_round=b.TREE_MAX_ROUNDS,
                              valid_sets=[lgb.Dataset(valid[FEATURES], label=valid[label], reference=dtrain)],
                              callbacks=[lgb.early_stopping(b.TREE_STOP, verbose=False)])
            pred = model.predict(valid[FEATURES], num_iteration=model.best_iteration)
            score = (-b.Ranked(valid["y_any"], pred).ap() if objective == "binary"
                     else b.poisson_deviance(valid["y_count"], pred))
            if best is None or score < best[0]:
                best = (score, params, model, int(model.best_iteration))
        out[objective] = dict(params=best[1], model=best[2], rounds=best[3])
    return out


def refit(chosen, train):
    """The chosen settings and rounds on more rows."""
    import lightgbm as lgb
    out = {}
    for objective, label in (("binary", "y_any"), ("poisson", "y_count")):
        c = chosen[objective]
        model = lgb.train(c["params"], lgb.Dataset(train[FEATURES], label=train[label]), num_boost_round=c["rounds"])
        out[objective] = dict(model=model, rounds=c["rounds"])
    return out


def predict_trees(fit, rows):
    return tuple(fit[o]["model"].predict(rows[FEATURES], num_iteration=fit[o]["rounds"]) for o in ("binary", "poisson"))


# ---------------- Chicago at the transfer resolution ----------------
def chicago_table():
    """Road cells of resolution config.TRANSFER_H3_RES x month, through the validation year."""
    import h3
    m26.problems.clear()
    months = m26.m23.month_list(C.CHICAGO_PANEL_FIRST_MONTH, f"{C.VAL_YEAR}-12")
    pts = m26.load_reports()[0]
    problems.extend(m26.problems)
    pieces = pd.read_csv(CHICAGO_PIECES, usecols=["lat", "lon", "feature_class", "length_m"])
    pieces["unit"] = m26.hex_cells(pieces["lat"], pieces["lon"], C.TRANSFER_H3_RES)
    km = pieces.pivot_table(index="unit", columns="feature_class", values="length_m", aggfunc="sum", fill_value=0.0)
    km = km.reindex(columns=list(m26.ROAD_CLASSES), fill_value=0.0) / 1000.0
    cells = km.index.to_numpy()
    at = {c: i for i, c in enumerate(cells)}
    pairs = [(i, at[n]) for c, i in at.items() for n in h3.grid_disk(c, 1) if n != c and n in at]
    row, col = np.array(pairs).T
    A = sparse.coo_matrix((np.ones(len(row)), (row, col)), shape=(len(cells), len(cells))).tocsr()
    report_cells = m26.hex_cells(pts["lat"], pts["lon"], C.TRANSFER_H3_RES)
    M = m26.count_matrix(report_cells, pts["ym"], cells, months)
    weather = pd.read_csv(CHICAGO_WEATHER, dtype={"month": str}).set_index("month").reindex(months)[list(SHARED_RAIN)]
    check(weather.notna().all().all(), f"Chicago rain for every month {months[0]} to {months[-1]}")
    rain = np.broadcast_to(weather.to_numpy(float), (len(cells), len(months), 2))
    want = sum(json.loads((C.RESULTS / "phase5_24_chicago_roads" / "summary_24.json").read_text())["km_by_feature_class"][c]
               for c in m26.ROAD_CLASSES)
    inside = float(np.isin(report_cells, cells).mean())
    check(abs(km.to_numpy().sum() - want) < 1.0, f"Chicago: {len(cells):,} cells, {km.to_numpy().sum():,.0f} road km as script 24")
    check(inside > 0.999, f"Chicago reports falling in a road cell: {inside:.4%}")
    d = table(M, rain, km.to_numpy(), months, A, cells)
    d = d[d["target_month"] >= f"{C.CHICAGO_UNIVERSE_YEARS[0]}-01"]
    train = d[d["target_month"] <= C.TRAIN_END]
    val = d[d["target_month"].str[:4] == str(C.VAL_YEAR)]
    return standardise(train, train).reset_index(drop=True), standardise(val, train).reset_index(drop=True)


# ---------------- Bengaluru wards ----------------
def ward_neighbours(wards_ll):
    """Wards whose outlines touch (or come within 2 x TOUCH_M)."""
    import geopandas as gpd
    g = wards_ll[["ward_no", "geometry"]].to_crs(C.UTM_BENGALURU).reset_index(drop=True)
    wide = gpd.GeoDataFrame(geometry=g.geometry.buffer(TOUCH_M), crs=g.crs)
    hit = gpd.sjoin(wide, wide, predicate="intersects")
    pairs = [(int(i), int(j)) for i, j in zip(hit.index, hit["index_right"]) if i != j]
    row, col = np.array(pairs).T
    return sparse.coo_matrix((np.ones(len(row)), (row, col)), shape=(len(g), len(g))).tocsr()


def ward_road_km(wards):
    """OSM km per ward and class, with the six classes used for Chicago."""
    import geopandas as gpd
    roads = gpd.read_file(WARD_ROADS, ignore_geometry=True)
    cls = dict(zip(roads["edge_id"], (m26.m24.feature_class(h) for h in roads["highway"])))
    pieces = pd.read_csv(WARD_PIECES, usecols=["edge_id", "ward_no", "length_m"])
    pieces["fc"] = pieces["edge_id"].map(cls)
    check(pieces["fc"].notna().all(), f"every one of {len(pieces):,} road pieces has its OSM class")
    km = pieces.pivot_table(index="ward_no", columns="fc", values="length_m", aggfunc="sum", fill_value=0.0)
    km = km.reindex(index=wards, columns=list(m26.ROAD_CLASSES), fill_value=0.0) / 1000.0
    old = pd.read_csv(WARD_KM).set_index("ward_no")["road_km"].reindex(wards)
    gap = float((km.sum(axis=1) - old).abs().max())
    check(gap < 0.05, f"road km per ward equal script 17 (largest gap {gap:.3f} km; {km.to_numpy().sum():,.0f} km)")
    return km.to_numpy()


def bengaluru_table(last_year):
    """Ward x month up to December of last_year. Later complaints are dropped before anything is counted."""
    from irat.wards import load_complaints, load_wards
    wards_ll = load_wards()
    wards = wards_ll["ward_no"].to_numpy()
    check(len(wards) == 198 and len(set(wards)) == 198, f"{len(wards)} wards, each once")
    months = month_range(FIRST_COMPLAINT_MONTH, f"{last_year}-12")
    comp = load_complaints()
    comp = comp[comp["citizen"] & (comp["date"].dt.year <= last_year)]
    check(comp["ward_no"].notna().all(), f"{len(comp):,} citizen pothole complaints up to {last_year}, all with a ward number")
    ym = comp["date"].dt.strftime("%Y-%m")
    M = m26.count_matrix(comp["ward_no"].astype(int), ym, wards, months, gap=())
    old = pd.read_csv(C.WARD_TABLE).set_index("ward_no").reindex(wards)
    y22 = M[:, [i for i, m in enumerate(months) if m.startswith("2022")]].sum(axis=1)
    check(np.array_equal(y22, old["complaints_2022"].to_numpy(float)), "2022 complaints per ward equal the ward table (script 02)")
    check(M.sum() == len(comp), f"no complaint lost: {int(M.sum()):,} counted from {months[0]}")
    rain = pd.read_csv(WARD_RAIN, dtype={"month": str}).set_index(["ward_no", "month"])
    rain = rain.reindex(pd.MultiIndex.from_product([wards, months]))[list(SHARED_RAIN)]
    check(rain.notna().all().all(), f"rain for every ward and month {months[0]} to {months[-1]}")
    A = ward_neighbours(wards_ll)
    degree = np.asarray((A > 0).sum(axis=1)).ravel()
    check(degree.min() >= 1, f"neighbour wards: {degree.mean():.1f} on average, at least {degree.min()}")
    d = table(M, rain.to_numpy(float).reshape(len(wards), len(months), 2), ward_road_km(wards), months, A, wards)
    return d


# ---------------- main ----------------
def fingerprint():
    files = [C.GRIEVANCES, C.WARD_MAP, C.WARD_NAMES, WARD_PIECES, WARD_ROADS, WARD_RAIN, CHICAGO_PIECES,
             CHICAGO_WEATHER, C.CHICAGO_RAW / "manifest_23.csv"]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def main(argv=None):
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--rehearsal", action="store_true")
    args = ap_.parse_args(argv)
    t0 = time.time()
    problems.clear()
    first, last = REHEARSAL_YEARS if args.rehearsal else EVAL_YEARS
    fit_end = f"{first - 1}-12"
    out_dir = REHEARSAL_DIR if args.rehearsal else RES_DIR
    if args.rehearsal:
        print(f"REHEARSAL: {first} stands in for {EVAL_YEARS[0]}-{EVAL_YEARS[1]}; no later complaint is used")
    check(hashlib.sha256(C.GRIEVANCES.read_bytes()).hexdigest() == C.GRIEVANCES_SHA256, "complaint file is the pinned one")

    c_train, c_val = chicago_table()
    print(f"fitting the Chicago trees on {len(c_train):,} rows ...", flush=True)
    chicago = fit_trees(c_train, c_val)
    cp, cc = predict_trees(chicago, c_val)
    home = dict(ap=b.Ranked(c_val["y_any"], cp).ap(), base_rate=float(c_val["y_any"].mean()),
                spearman=float(np.mean([spearman(cc[(c_val["target_month"] == m).to_numpy()],
                                                 c_val.loc[c_val["target_month"] == m, "y_count"])
                                        for m in sorted(c_val["target_month"].unique())])))
    check(home["ap"] > home["base_rate"], f"at home ({C.VAL_YEAR}) the Chicago model has AP {home['ap']:.4f} over base "
          f"{home['base_rate']:.4f}, Spearman {home['spearman']:.3f}")

    raw = bengaluru_table(last)
    known = raw[raw["target_month"] <= fit_end]
    ben = standardise(raw, known)
    rows = ben[ben["target_month"] >= f"{first}-01"].reset_index(drop=True)
    plain = raw[raw["target_month"] >= f"{first}-01"].reset_index(drop=True)
    past = ben[ben["target_month"] <= fit_end].reset_index(drop=True)
    check(past["target_month"].max() == fit_end and rows["target_month"].min() == f"{first}-01",
          f"Bengaluru: trained up to {fit_end}, compared on {rows['target_month'].nunique()} months from {first}-01")
    held = past["target_month"].str[:4] == str(first - 1)
    local = refit(fit_trees(past[~held], past[held]), past)

    preds = {n: (plain[col].to_numpy(float),) * 2 for n, col in RULES.items()}
    preds["Chicago"] = predict_trees(chicago, rows)
    preds["Bengaluru"] = predict_trees(local, rows)
    check(all(np.isfinite(s).all() and np.isfinite(c).all() for s, c in preds.values()), "every prediction is a number")

    if not args.rehearsal:
        if problems:
            print("STOP: a check failed before scoring. " + "; ".join(problems))
            sys.exit(1)
        lock = dict(rule="Chicago model beats B0 on Spearman and top-20 share", inputs=fingerprint())
        try:
            fresh = t29.write_or_check_lock(out_dir / "lock_30.json", lock)
        except ValueError as e:
            print(f"STOP: {e}".replace("the test years", "the transfer years"))
            sys.exit(1)
        check(True, "lock written" if fresh else "same inputs as the locked run: repeating it")

    print(f"scoring and resampling months {C.BOOTSTRAP_N:,} times ...", flush=True)
    metrics, monthly, diffs = compare(rows, preds)
    check(monthly[["spearman", "top_share"]].notna().all().all(), "every model ranks the wards in every month")
    verdict = "the Chicago model transfers" if transfers(diffs) else "did not transfer"

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / "metrics_30.csv", index=False)
    monthly.to_csv(out_dir / "monthly_30.csv", index=False)
    diffs.to_csv(out_dir / "differences_30.csv", index=False)
    pred_dir = out_dir if args.rehearsal else OUT_DIR
    pred_dir.mkdir(parents=True, exist_ok=True)
    out = rows[["unit", "target_month", "y_count", "y_any"]].rename(columns={"unit": "ward_no"})
    for n, (s, c) in preds.items():
        out[f"{n}_score"], out[f"{n}_count"] = s, c
    out.to_csv(pred_dir / "transfer_predictions_30.csv.gz", index=False, float_format="%.6g")
    base, total = float(rows["y_any"].mean()), int(rows["y_count"].sum())
    (out_dir / "summary_30.json").write_text(json.dumps(dict(
        script="30", rehearsal=args.rehearsal, months=[f"{first}-01", f"{last}-12"], rows=len(rows), complaints=total,
        base_rate=base, chicago_at_home=home, chicago_train_rows=len(c_train), verdict=verdict,
        rounds={k: {o: v[o]["rounds"] for o in v} for k, v in (("Chicago", chicago), ("Bengaluru", local))},
        metrics=metrics.to_dict(orient="records"), differences=diffs.to_dict(orient="records"),
        top_wards=TOP_WARDS, bootstrap=C.BOOTSTRAP_N, problems=problems,
        labels="scores Measured (Chicago 311, Bengaluru complaints); neighbour distance and tree grid [Assumed]"), indent=2))

    name = f"REHEARSAL on {first}" if args.rehearsal else f"Bengaluru {first} to {last}"
    print(f"\nSUMMARY (30)  Chicago to Bengaluru, {name}  [Measured]")
    print(f"198 wards; {len(rows):,} ward-months; {total:,} complaints; share of ward-months with one {base:.4f}; "
          f"a random 20 wards would hold about {TOP_WARDS / 198:.3f} of them")
    print("model            Spearman  [95% interval]     top20 share  [95% interval]      PR_AUC  [95% interval]")
    for r in metrics.itertuples():
        print(f"{r.model:<14}  {r.spearman:>8.4f}  [{r.spearman_low:.4f}, {r.spearman_high:.4f}]  {r.top_share:>11.4f}  "
              f"[{r.top_share_low:.4f}, {r.top_share_high:.4f}]  {r.ap:>8.4f}  [{r.ap_low:.4f}, {r.ap_high:.4f}]")
    print("differences, 95% interval over months:")
    for r in diffs.itertuples():
        print(f"  {r.model:<9} vs {r.versus:<14} {r.metric:<9} {r.difference:+.4f}  [{r.low:+.4f}, {r.high:+.4f}]")
    print(f"EXIT RULE  transfer: {verdict}")
    print(f"minutes {(time.time() - t0) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

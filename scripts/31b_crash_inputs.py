import hashlib
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C

IN_POTHOLES = C.TIER4_DIR / "potholes_31.csv.gz"
OUT_POTHOLES = C.TIER4_DIR / "potholes_31b.csv.gz"
RES_DIR = C.RESULTS / "phase6_31b_crashes"
PIECES = C.PROCESSED / "osm" / "road_pieces.csv.gz"
KML_NS = "{http://www.opengis.net/kml/2.2}"
EXPECTED_STATIONS = 44
EXPECTED_KML_PLACEMARKS = 45
MAX_PIECES_OUTSIDE = 0.05
MAX_POTHOLES_OUTSIDE = 0.01
MIN_ELIGIBLE_STATIONS = 20
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def clean_station(name):
    return re.sub(r"\s+", " ", str(name)).strip()


def read_crashes(path):
    d = pd.read_csv(path)
    d.columns = [str(c).strip() for c in d.columns]
    d["Station"] = d["Station"].map(clean_station)
    grand = d[d["Station"] == "Grand Total"]
    d = d[(d["Station"] != "Grand Total") & d["Zone"].notna()]
    long = []
    for col in d.columns:
        m = re.fullmatch(r"(\d{4}) - (.+)", col)
        if m:
            part = d[["Station", col]].rename(columns={col: "value"})
            part["year"] = int(m.group(1))
            part["measure"] = m.group(2).strip()
            long.append(part)
    long = pd.concat(long, ignore_index=True)
    grand_long = []
    for col in grand.columns:
        m = re.fullmatch(r"(\d{4}) - (.+)", col)
        if m and len(grand):
            grand_long.append({"year": int(m.group(1)), "measure": m.group(2).strip(), "value": float(grand[col].iloc[0])})
    return long, pd.DataFrame(grand_long, columns=["year", "measure", "value"])


def station_totals(long, years, measure):
    lo, hi = years
    sel = long[(long["measure"] == measure) & long["year"].between(lo, hi)]
    return sel.groupby("Station")["value"].sum()


def totals_agree(long, grand):
    out = []
    for (year, measure), g in long.groupby(["year", "measure"]):
        want = grand[(grand["year"] == year) & (grand["measure"] == measure)]["value"]
        out.append((year, measure, float(g["value"].sum()), float(want.iloc[0]) if len(want) else float("nan")))
    return pd.DataFrame(out, columns=["year", "measure", "sum_of_stations", "grand_total"])


def _ring(text):
    pts = []
    for tok in text.split():
        parts = tok.split(",")
        if len(parts) >= 2:
            pts.append((float(parts[0]), float(parts[1])))
    return pts


def parse_kml(path):
    import geopandas as gpd
    from shapely.geometry import MultiPolygon, Polygon
    from shapely.ops import unary_union
    root = ET.parse(path).getroot()
    rows = []
    for pm in root.iter(KML_NS + "Placemark"):
        data = {sd.get("name"): (sd.text or "") for sd in pm.iter(KML_NS + "SimpleData")}
        polys = []
        for poly in pm.iter(KML_NS + "Polygon"):
            shell = poly.find(f"{KML_NS}outerBoundaryIs/{KML_NS}LinearRing/{KML_NS}coordinates")
            if shell is None:
                continue
            holes = [_ring(h.text) for h in poly.findall(f"{KML_NS}innerBoundaryIs/{KML_NS}LinearRing/{KML_NS}coordinates")]
            polys.append(Polygon(_ring(shell.text), [h for h in holes if len(h) >= 3]))
        if polys:
            geom = unary_union([p if p.is_valid else p.buffer(0) for p in polys])
            rows.append({"traffic_ps": clean_station(data.get("Traffic_PS", "")), "police_station": clean_station(data.get("PS_BOUNDName", "")),
                         "geometry": geom})
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=4326)


def dissolve_stations(g):
    import geopandas as gpd
    from shapely.ops import unary_union
    rows = [{"traffic_ps": k, "geometry": unary_union(list(v.geometry))} for k, v in g.groupby("traffic_ps")]
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=g.crs)


def load_station_map(path, crash_names, kml_names):
    m = pd.read_csv(path, dtype=str)
    m["crash_station"] = m["crash_station"].map(clean_station)
    m["traffic_ps"] = m["traffic_ps"].map(clean_station)
    if m["crash_station"].duplicated().any() or m["traffic_ps"].duplicated().any():
        raise ValueError("station map is not one to one")
    if set(m["crash_station"]) != set(crash_names):
        raise ValueError(f"station map and crash files differ: {sorted(set(m['crash_station']) ^ set(crash_names))}")
    if not set(m["traffic_ps"]) <= set(kml_names):
        raise ValueError(f"station map names not in the KML: {sorted(set(m['traffic_ps']) - set(kml_names))}")
    return m


def inside_share(stations, union_geom, epsg):
    s = stations.to_crs(epsg)
    area = s.geometry.area.to_numpy()
    inside = np.array([g.intersection(union_geom).area for g in s.geometry])
    return np.divide(inside, area, out=np.zeros_like(inside), where=area > 0)


def assign_station(lat, lon, stations):
    import geopandas as gpd
    pts = gpd.GeoDataFrame({"i": np.arange(len(lat))}, geometry=gpd.points_from_xy(lon, lat), crs=4326)
    hit = gpd.sjoin(pts, stations[["traffic_ps", "geometry"]], how="left", predicate="within")
    n_multi = int(hit.index.duplicated().sum())
    hit = hit[~hit.index.duplicated()]
    return hit["traffic_ps"].to_numpy(dtype=object), n_multi


def road_km_by_station(lat, lon, length_m, stations):
    names, _ = assign_station(lat, lon, stations)
    d = pd.DataFrame({"traffic_ps": names, "length_m": np.asarray(length_m, float)})
    outside = float(d.loc[d["traffic_ps"].isna(), "length_m"].sum() / d["length_m"].sum()) if len(d) and d["length_m"].sum() > 0 else float("nan")
    km = d.dropna(subset=["traffic_ps"]).groupby("traffic_ps")["length_m"].sum() / 1000.0
    return km, outside


def per_km(count, km):
    c, k = np.asarray(count, float), np.asarray(km, float)
    return np.divide(c, k, out=np.full(c.shape, np.nan), where=np.isfinite(k) & (k > 0))


def percentile_rank(values):
    from scipy.stats import rankdata
    v = np.asarray(values, float)
    out = np.full(v.shape, np.nan)
    ok = np.isfinite(v)
    if ok.any():
        out[ok] = rankdata(v[ok], method="average") / ok.sum()
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    t_all = time.time()
    import geopandas as gpd
    from irat.wards import load_wards

    crash_paths = [C.BTP_DIR / f for f in C.BTP_CRASH_FILES]
    kml_path = C.BTP_DIR / C.BTP_KML
    for p in crash_paths + [kml_path, C.BTP_STATION_MAP, IN_POTHOLES, PIECES]:
        check(p.exists(), f"found {p.name}")
    if problems:
        print("PROBLEMS: " + "; ".join(problems))
        print("RESULT: look at the PROBLEM lines")
        return

    parts = [read_crashes(p) for p in crash_paths]
    long = pd.concat([p[0] for p in parts], ignore_index=True)
    grand = pd.concat([p[1] for p in parts], ignore_index=True)
    years = sorted(int(y) for y in long["year"].unique())
    check(years == [2018, 2019, 2020, 2021, 2022], f"crash years found: {years}")
    names_by_file = [set(p[0]["Station"]) for p in parts]
    check(names_by_file[0] == names_by_file[1] and len(names_by_file[0]) == EXPECTED_STATIONS,
          f"both crash files list the same {len(names_by_file[0])} stations")
    tot = totals_agree(long, grand)
    off = tot[(tot["sum_of_stations"] - tot["grand_total"]).abs() > 0.5]
    check(off.empty, f"station rows add up to the file's Grand Total row for every year and measure ({len(tot)} comparisons; off: {len(off)})")
    fatal_plus = (station_totals(long, (2018, 2022), "Fatal") + station_totals(long, (2018, 2022), "Non-Fatal"))
    cases = station_totals(long, (2018, 2022), "Total Cases")
    mism = int((fatal_plus != cases).sum())
    print(f"         info: stations where Fatal + Non-Fatal differs from Total Cases over 2018 to 2022: {mism} of {len(cases)}")

    crashes = station_totals(long, C.CRASH_YEARS, "Total Cases")
    killed = station_totals(long, C.CRASH_YEARS, "Killed")

    kml = parse_kml(kml_path)
    check(len(kml) == EXPECTED_KML_PLACEMARKS, f"{len(kml)} polygons in the KML (expected {EXPECTED_KML_PLACEMARKS})")
    stations = dissolve_stations(kml)
    check(len(stations) == EXPECTED_STATIONS, f"{len(stations)} traffic stations after joining polygons with the same Traffic_PS")
    smap = load_station_map(C.BTP_STATION_MAP, crashes.index, stations["traffic_ps"])
    check(len(smap) == EXPECTED_STATIONS and set(smap["traffic_ps"]) == set(stations["traffic_ps"]),
          "every crash station maps to one KML station and every KML station is used once")
    crash_by_ps = pd.DataFrame({"traffic_ps": smap["traffic_ps"].to_numpy(),
                                "crashes": crashes.reindex(smap["crash_station"]).to_numpy(),
                                "killed": killed.reindex(smap["crash_station"]).to_numpy(),
                                "crash_station": smap["crash_station"].to_numpy(), "basis": smap["basis"].to_numpy()})
    matched = float(crash_by_ps["crashes"].sum() / crashes.sum())
    check(matched >= C.CRASH_MATCH_MIN, f"{matched * 100:.1f}% of {int(crashes.sum()):,} crashes {C.CRASH_YEARS[0]} to {C.CRASH_YEARS[1]} sit in matched stations (limit {C.CRASH_MATCH_MIN * 100:.0f}%)")

    wards = load_wards()
    ward_union = wards.to_crs(C.UTM_BENGALURU).geometry.make_valid().union_all()
    st = stations.merge(crash_by_ps, on="traffic_ps", how="left")
    st["inside_share"] = inside_share(st, ward_union, C.UTM_BENGALURU)
    st["area_km2"] = st.to_crs(C.UTM_BENGALURU).geometry.area.to_numpy() / 1e6

    pieces = pd.read_csv(PIECES, usecols=["lat", "lon", "length_m"])
    km, outside = road_km_by_station(pieces["lat"], pieces["lon"], pieces["length_m"], st)
    check(outside <= MAX_PIECES_OUTSIDE, f"{outside * 100:.1f}% of road length lies in no station polygon (limit {MAX_PIECES_OUTSIDE * 100:.0f}%)")
    st["road_km"] = st["traffic_ps"].map(km)
    st["crashes_per_km"] = per_km(st["crashes"], st["road_km"])
    st["killed_per_km"] = per_km(st["killed"], st["road_km"])
    st["eligible"] = (st["inside_share"] >= C.STATION_INSIDE_MIN) & np.isfinite(st["crashes_per_km"])
    st["R"] = percentile_rank(np.where(st["eligible"], st["crashes_per_km"], np.nan))
    st["R_killed"] = percentile_rank(np.where(st["eligible"], st["killed_per_km"], np.nan))
    check(int(st["eligible"].sum()) >= MIN_ELIGIBLE_STATIONS,
          f"{int(st['eligible'].sum())} of {len(st)} stations have at least {C.STATION_INSIDE_MIN * 100:.0f}% of their area inside the wards and get R (need {MIN_ELIGIBLE_STATIONS})")
    check(st["R"].dropna().between(0, 1).all() and st["R"].max() == 1.0, "R lies in (0, 1] and the highest station has R = 1")

    p = pd.read_csv(IN_POTHOLES)
    names, n_multi = assign_station(p["lat"].to_numpy(float), p["lon"].to_numpy(float), st)
    p["traffic_ps"] = names
    out_share = float(p["traffic_ps"].isna().mean())
    check(out_share <= MAX_POTHOLES_OUTSIDE, f"{int(p['traffic_ps'].isna().sum())} potholes lie in no station polygon ({out_share * 100:.2f}%, limit {MAX_POTHOLES_OUTSIDE * 100:.0f}%)")
    print(f"         info: {n_multi} point matches fell in two overlapping station polygons; the first was kept")
    cols = ["traffic_ps", "crashes", "killed", "inside_share", "road_km", "crashes_per_km", "R", "R_killed", "eligible"]
    p = p.merge(st[cols].rename(columns={"crashes": "stn_crashes", "killed": "stn_killed", "inside_share": "stn_inside_share",
                                          "road_km": "stn_road_km", "crashes_per_km": "stn_crashes_per_km", "eligible": "stn_eligible"}),
                on="traffic_ps", how="left")
    p["stn_eligible"] = p["stn_eligible"].fillna(False).astype(bool)
    n_R = int(p["R"].notna().sum())
    print(f"         info: R is set for {n_R:,} of {len(p):,} potholes ({n_R / len(p) * 100:.1f}%); the rest sit in stations that are mostly outside the wards or outside every station")
    check(n_R / len(p) > 0.5, f"more than half of the potholes have R ({n_R / len(p) * 100:.1f}%)")
    check(len(p) == int(pd.read_csv(IN_POTHOLES, usecols=["fms_row"]).shape[0]) and p["fms_row"].is_unique, "no pothole added or lost by the station join")

    C.TIER4_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    p.to_csv(OUT_POTHOLES, index=False)
    out = st.drop(columns="geometry").sort_values("crashes_per_km", ascending=False)
    out.round(4).to_csv(RES_DIR / "stations_31b.csv", index=False)
    tot.to_csv(RES_DIR / "crash_totals_check_31b.csv", index=False)
    per_station_potholes = p.groupby("traffic_ps").size()
    summary = dict(script="31b", crash_years=list(C.CRASH_YEARS), stations=len(st), crashes_total=int(crashes.sum()), killed_total=int(killed.sum()),
                   stations_eligible=int(st["eligible"].sum()), stations_not_eligible=sorted(st.loc[~st["eligible"], "traffic_ps"].tolist()),
                   potholes=len(p), potholes_with_R=n_R, potholes_without_station=int(p["traffic_ps"].isna().sum()),
                   road_km_outside_stations_share=round(outside, 4), station_map_basis=smap["basis"].value_counts().to_dict(),
                   sha256=dict(crash_files=[sha256(x) for x in crash_paths], kml=sha256(kml_path), station_map=sha256(C.BTP_STATION_MAP),
                               potholes_31=sha256(IN_POTHOLES), pieces=sha256(PIECES)),
                   problems=problems,
                   labels="Crashes Measured (Bengaluru Traffic Police records, not caused by potholes); station match, 80% rule and rank form Assumed")
    (RES_DIR / "summary_31b.json").write_text(json.dumps(summary, indent=2))

    print("\nSUMMARY (31b)  crash data and R  [Measured: crashes; Assumed: station match, 80% rule, rank]")
    print(f"crashes {C.CRASH_YEARS[0]} to {C.CRASH_YEARS[1]}: {int(crashes.sum()):,} in {len(st)} stations; killed {int(killed.sum()):,}")
    print(f"station map basis: " + ", ".join(f"{k} {v}" for k, v in smap["basis"].value_counts().items()))
    print("stations without R (under 80% of area inside the wards): " + ", ".join(f"{r.traffic_ps} ({r.inside_share * 100:.0f}%)" for r in st[~st["eligible"]].itertuples()))
    top = out[out["eligible"]].head(5)
    low = out[out["eligible"]].tail(3)
    print("highest crashes per road km: " + "; ".join(f"{r.traffic_ps} {r.crashes_per_km:.2f}" for r in top.itertuples()))
    print("lowest: " + "; ".join(f"{r.traffic_ps} {r.crashes_per_km:.2f}" for r in low.itertuples()))
    print(f"potholes with R: {n_R:,} of {len(p):,}; without a station: {int(p['traffic_ps'].isna().sum())}")
    print(f"minutes {(time.time() - t_all) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

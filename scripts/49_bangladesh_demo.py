import argparse
import importlib.util
import sys
import time
from datetime import date
from pathlib import Path

import h3
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import demo as D
from irat import geo
from irat import route as T

CLASS_ORDER = ("arterial", "sub_arterial", "other")
LABELS = dict(tracks="Measured", drives="Measured", position="Assumed", km="Measured", belief="Simulated", flagged="Simulated", road_class="Assumed",
              priority_score="Demo", cost_rs="Demo", repair_list="Demo")
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def load45a():
    spec = importlib.util.spec_from_file_location("s45a", ROOT / "scripts" / "45a_pvs_osm_roads.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def get_roads(runs, refresh):
    if C.RS_ROUTE_ROADS.exists() and not refresh:
        print(f"saved roads: {C.RS_ROUTE_ROADS.name}")
        return pd.read_csv(C.RS_ROUTE_ROADS), "saved"
    s = load45a()
    fixes = pd.concat([r["fixes"] for r in runs])
    box = s.drive_box(fixes["lat"], fixes["lon"], C.DEMO_OSM_MARGIN_DEG)
    print("downloading the OpenStreetMap roads round the 13 drives, once ...")
    edges, version = s.download_edges(box)
    roads = s.edge_pieces(edges["geometry"], edges["highway"], C.SIM_STEP_M)
    C.RS_ROUTE_ROADS.parent.mkdir(parents=True, exist_ok=True)
    roads.to_csv(C.RS_ROUTE_ROADS, index=False, compression="gzip")
    return roads, f"downloaded {date.today().isoformat()}, osmnx {version}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args(argv)
    start = time.time()
    names = T.sessions()
    need = [T.gps_file(s) for s in names] + [C.RS_ROUTE_TRACKS / "tracks_12.csv", C.RS_ROUTE_TRACKS / "sessions_12.csv"]
    gone = [str(p) for p in need if not p.exists()]
    if gone:
        sys.exit("Missing files:\n  " + "\n  ".join(gone))
    tracks = pd.read_csv(C.RS_ROUTE_TRACKS / "tracks_12.csv")
    saved = pd.read_csv(C.RS_ROUTE_TRACKS / "sessions_12.csv").set_index("session")["tracks"]
    check(set(tracks["session"]) <= set(names) and set(saved.index) == set(names), f"{len(names)} drives, the same as in the tracking of script 12")
    runs = []
    for s in names:
        fixes = T.fixes_from_rows(pd.read_csv(T.gps_file(s), usecols=T.FIX_COLUMNS))
        runs.append(T.run_drive(s, tracks[tracks["session"] == s], fixes))
    check(all(len(r["tracks"]) == int(saved[r["drive"]]) for r in runs), f"{len(tracks)} pothole tracks, the same number per drive as script 12")
    placed = pd.concat([r["tracks"] for r in runs], ignore_index=True)
    outside = int((~placed["in_span"]).sum())
    check(outside == 0, f"{outside} tracks fall outside their drive's GPS")
    check(max(float(np.diff(r["fixes"]["fix_s"]).max()) for r in runs) <= C.DEMO_GPS_MAX_GAP_S, f"no GPS gap over {C.DEMO_GPS_MAX_GAP_S:g} s")
    check(all(abs(float(r["km"].sum()) - r["length_km"]) < 1e-6 for r in runs), f"km per cell add up to the drives' {sum(r['length_km'] for r in runs):.2f} km")

    cells, belief, n_pass = T.run_map(runs)
    check(bool(((belief > 0) & (belief < 1)).all()) and all(h3.get_resolution(c) == C.H3_RESOLUTION for c in cells), f"{len(cells)} cells at H3 resolution {C.H3_RESOLUTION}, every belief between 0 and 1")
    edge = int((~placed["cell"].dropna().isin(cells)).sum())
    check(edge <= 0.01 * len(placed), f"{edge} tracks fall in a cell the drives have no km in (left out of the map)")

    roads, source = get_roads(runs, args.refresh)
    check(len(roads) > 0 and bool((roads["length_m"] > 0).all()) and set(roads["road_class"]) <= set(C.TIER4_ROAD_VALUE), f"{len(roads):,} road pieces, {source}")
    fixes = pd.concat([r["fixes"] for r in runs])
    near = load45a().share_near(fixes["lat"].to_numpy(), fixes["lon"].to_numpy(), roads["lat"].to_numpy(), roads["lon"].to_numpy(), C.TIER4_SNAP_MAX_M)
    check(near >= C.DEMO_ROUTE_SHARE, f"{near:.1%} of the GPS fixes lie within {C.TIER4_SNAP_MAX_M:g} m of a road (need {C.DEMO_ROUTE_SHARE:.0%})")
    road_class = D.main_road_class(roads["lat"].to_numpy(), roads["lon"].to_numpy(), roads["length_m"].to_numpy(), roads["road_class"].to_numpy(),
                                   np.concatenate([r["pieces"][0] for r in runs]), np.concatenate([r["pieces"][1] for r in runs]),
                                   geo.hex_cells(roads["lat"], roads["lon"], C.H3_RESOLUTION), C.TIER4_SNAP_MAX_M, CLASS_ORDER)

    table = T.cell_table(cells, belief, n_pass, runs, road_class)
    priority = D.priority_table(cells, belief, placed, road_class, C.DEMO_S_GRADE, C.MATCH_FA_THRESHOLD)
    check(set(priority["cell"]) == set(table.loc[table["flagged"], "cell"]), f"the priority list has one row for each of the {int(table['flagged'].sum())} flagged cells")
    repairs, info = D.repair_list(priority, C.BUDGET_CENTRAL, C.DEMO_COST_RS, C.CREW_CENTRAL, C.CPSAT_TIME_S)
    check(info["spent"] <= info["budget"], f"the repair list spends Rs {info['spent']:,} of Rs {info['budget']:,}")
    check(info["status"] != "OPTIMAL" or info["objective"] >= max(info["ranked_objective"], info["greedy_objective"]), f"solver {info['status']}, score {info['objective']} (ranked list {info['ranked_objective']}, score per rupee {info['greedy_objective']})")

    C.RS_ROUTE_RESULTS.mkdir(parents=True, exist_ok=True)
    out = dict(drives=T.drive_table(runs), cells=table, tracks=placed.drop(columns=["surface"]), repairs=repairs.drop(columns=["surface"]), route=T.route_table(runs))
    for name, df in out.items():
        df.to_csv(C.RS_ROUTE_RESULTS / f"{name}.csv", index=False)
    in_flagged = int(table.loc[table["flagged"], "marks"].sum())
    summary = dict(script="49", labels=LABELS, drives=len(runs), km=sum(r["length_km"] for r in runs), minutes=sum(r["minutes"] for r in runs), marks=len(placed), cells=len(cells),
                   flagged=int(table["flagged"].sum()), marks_in_flagged=in_flagged, driven_once=int((table["drives"] == 1).sum()), repair=info, roads=source, problems=problems)
    D.write_json(C.RS_ROUTE_RESULTS / "summary_49.json", summary)

    print("\nSUMMARY (49)  Bangladesh drives, video to repair list  [tracks, GPS, km Measured; map Simulated; repair list Demo]")
    print(f"{summary['drives']} drives, {summary['minutes']:.1f} min, {summary['km']:.1f} km, {summary['marks']} pothole tracks")
    print(f"{summary['cells']} cells ({summary['driven_once']} driven once), {summary['flagged']} flagged, {in_flagged} of {summary['marks']} tracks are in flagged cells")
    print("road types of the cells: " + ", ".join(f"{k} {v}" for k, v in table["road_class"].value_counts().items()))
    print(f"repair list: {int(repairs['selected'].sum())} of {len(repairs)} cells, Rs {info['spent']:,} of Rs {info['budget']:,}")
    print(f"{(time.time() - start) / 60:.1f} min")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

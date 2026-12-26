import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import chennai as H
from irat import config as C
from irat import dash as D

PIECES = C.PROCESSED / "osm" / "road_pieces.csv.gz"
TRIPS = C.PROCESSED / "sim" / "piece_trips.csv.gz"
SAVED = C.RESULTS / "phase4_20_passes" / "summary_20.json"
OUT = C.RESULTS / D.COVERAGE_FILE
SHARE_TOL = 0.00051
KM_TOL = 0.1
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def coverage(pieces, trips, n_boot=C.BOOTSTRAP_N, seed=C.FAIR_BOOT_SEED):
    p = H.bengaluru_pieces(pieces, trips)
    table = H.class_table(p["road_class"], p["length_m"], p["covered"])
    sums = H.cell_bootstrap(H.cell_matrix(p["cell"], p["road_class"], p["length_m"], p["covered"]), n_boot, seed)
    tail = 100 * (1 - C.EVAL_CONF) / 2
    table["lo"], table["hi"] = np.nanpercentile(H.shares_from_sums(sums), [tail, 100 - tail], axis=0)
    return table


def main():
    pieces = pd.read_csv(PIECES, usecols=["piece_id", "road_class", "length_m", "cell_res8"])
    table = coverage(pieces, pd.read_csv(TRIPS))
    rows = table.set_index("group")
    saved = json.loads(SAVED.read_text())
    worst = max(abs(rows.loc[k, "share"] - v) for k, v in saved["share_on_route_by_class"].items())
    check(worst <= SHARE_TOL and abs(rows.loc["all", "covered_km"] - saved["road_km_on_route"]) <= KM_TOL,
          f"{rows.loc['all', 'covered_km']:,.1f} km on a bus route, script 20 saved {saved['road_km_on_route']:,.1f}; largest difference in a share {worst:.5f}")
    classes = rows.loc[list(H.CLASSES)]
    check(np.isclose(classes["road_km"].sum(), rows.loc["all", "road_km"]) and np.isclose(classes["covered_km"].sum(), rows.loc["all", "covered_km"]), "the three road types add up to all roads")
    check(bool((table["lo"] <= table["share"]).all() and (table["share"] <= table["hi"]).all()), "every share lies inside its likely range")
    if not problems:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        table.round(dict(road_km=1, covered_km=1, share=5, lo=5, hi=5)).to_csv(OUT, index=False)
    print("\nSUMMARY (70)  Bengaluru roads within " + f"{C.SIM_ROUTE_BUFFER_M:g} m of a bus route  [Measured on the published routes, not on tracked buses]")
    for r in table.itertuples():
        print(f"  {D.ROAD_NAMES[r.group]:<13} {r.covered_km:>9,.1f} of {r.road_km:>9,.1f} km  {r.share:.1%}  ({r.lo:.1%} to {r.hi:.1%})")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

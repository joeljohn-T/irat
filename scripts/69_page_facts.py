import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import page_facts as P

problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def demo_facts():
    folder = C.RS_ROUTE_RESULTS
    route, tracks, cells = (pd.read_csv(folder / f"{n}.csv") for n in ("route", "tracks", "cells"))
    passes = P.drive_passes(route, tracks)
    check(set().union(*[set(p[1].index) for p in passes]) == set(cells["cell"]), f"{len(passes)} drives cross the same {len(cells)} cells as script 49")
    catch, false_per_km = C.RATE_PAIRS["main"]
    names, marks = cells["cell"].tolist(), cells["marks"]
    shown = P.belief(names, passes, C.SIM_DETECT_PER_PASS, C.SIM_FA_PER_KM, False)
    off = float(np.abs(shown - cells["belief"]).max())
    check(off < 0.002 and ((shown >= C.MATCH_FA_THRESHOLD) == cells["flagged"]).all(), f"the saved map of script 49 is rebuilt, largest difference in belief {off:.4f}")
    rows = dict(shown=dict(catch=C.SIM_DETECT_PER_PASS, false_per_km=C.SIM_FA_PER_KM, corrected=False),
                measured=dict(catch=catch, false_per_km=false_per_km, corrected=True),
                measured_old_formula=dict(catch=catch, false_per_km=false_per_km, corrected=False))
    for r in rows.values():
        r.update(P.flagged_counts(P.belief(names, passes, r["catch"], r["false_per_km"], r["corrected"]), marks))
    check(rows["measured"]["flagged"] < rows["shown"]["flagged"], "the measured rate flags fewer cells than the good-road rate")
    return dict(label="Simulated", cells=len(cells), marks=int(marks.sum()), settings=rows)


def repair_facts():
    selected = pd.read_csv(C.DASH_DIR / "tables" / "phase6_selected_33.csv.gz")
    status = pd.read_csv(C.FIX_MY_STREET, usecols=["Status"], low_memory=False)["Status"]
    out = P.already_done(selected, status)
    saved = json.loads((C.CHK_RESULTS / "summary_51.json").read_text())["repair_plan"]
    check((out["potholes"], out["done"]) == (saved["potholes"], saved["already_done"]), f"{out['done']:,} of {out['potholes']:,} potholes already marked as done, the same as in script 51")
    return dict(label="Simulated", **out)


def main():
    demo, repairs = demo_facts(), repair_facts()
    P.RESULTS.mkdir(parents=True, exist_ok=True)
    (P.RESULTS / P.SUMMARY).write_text(json.dumps(dict(script="69", note="post-hoc, from saved files", demo=demo, repairs=repairs, problems=problems), indent=2), encoding="utf-8")
    print("\nSUMMARY (69)  numbers for the dashboard text  [Simulated, post-hoc]")
    for name, r in demo["settings"].items():
        print(f"Bangladesh map, {name.replace('_', ' ')}: {r['false_per_km']:.2f} false alarms per km, {r['flagged']} of {demo['cells']} cells flagged, {r['marks_in_flagged']} of {demo['marks']} marks in them, {r['flagged_without_a_mark']} flagged without a mark")
    for name, r in repairs["picked"].items():
        print(f"repair plan, {name}: {r['done']:,} of {r['repairs']:,} picked potholes already marked as done ({r['done'] / r['repairs']:.0%})")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

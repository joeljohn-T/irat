import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import checked_map as M
from irat import dash as D
from irat import fair_baselines as F
from irat import spot_test as T
from irat import spots_fast as X
from irat import worn_roads as W

SAME = ("found_share", "false_share", "skill", "rule_found", "spot_right", "checks_per_day", "fa_cell_days", "detect_route_never")
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def main():
    t0 = time.time()
    case = next(c for c in W.CASES if c["name"] == M.CASE)
    setting = F.parse(json.loads((W.RESULTS / "lock_67.json").read_text(encoding="utf-8"))["settings"][M.SETTING])
    old = M.saved_row(F.read_table(W.RESULTS / "test_rows_67.csv"))
    world = W.World(M.SEED, case, *T.load())
    flags, extra = W.scan(world.candidates(*setting), X.map_level(setting[1]), W.CHECKS, M.MISTAKES, W.MISTAKES, M.SEED)
    row = world.row(flags, extra)
    for k in SAME:
        check(abs(row[k] - old[k]) <= 1e-9 * max(1.0, abs(old[k])), f"{k} equals script 67: {row[k]:.4f}")
    year = world.year
    route = year.route_cell
    check(not flags[:, ~route].any(), "no flag outside the bus routes")
    cells = [c for c, on in zip(year.cov["cells"], route) if on]
    shown = D.read_table("city/map_cells_101_P2.csv")["cell"].tolist()
    check(cells == shown, f"the same {len(cells):,} cells as the City map page, in the same order")
    codes = M.pack(flags[:, route], year.count[:, route], year.count_cov[:, route])
    numbers = M.year_numbers(codes)
    check(all(abs(numbers[k] - old[k]) <= 1e-9 * max(1.0, abs(old[k])) for k in ("found_share", "false_share", "fa_cell_days")), "the packed year gives the same numbers")
    if problems:
        sys.exit("STOP: nothing was saved. " + "; ".join(problems))
    M.RESULTS.mkdir(parents=True, exist_ok=True)
    M.to_table(codes, cells, [D.date_for_day(d) for d in range(len(codes))]).to_csv(M.RESULTS / M.YEAR, index=False, compression=dict(method="gzip", mtime=0))
    back = M.from_table(pd.read_csv(M.RESULTS / M.YEAR), cells)
    check(bool((back == codes).all()), "the saved file reads back the same")
    (M.RESULTS / M.SUMMARY).write_text(json.dumps(dict(script="74", label="Simulated", seed=M.SEED, case=M.CASE, setting=M.SETTING, mistakes=M.MISTAKES, cells=len(cells), days=len(codes), **numbers, problems=problems), indent=2), encoding="utf-8")
    print(f"\nSUMMARY (74)  [Simulated, year {M.SEED} of script 67 replayed for the City map page, nothing new is scored]")
    print(f"found {numbers['found_share']:.1%} of the pothole cell-days a bus can see, {numbers['false_share']:.1%} of the empty cell-days flagged")
    print(f"file {(M.RESULTS / M.YEAR).stat().st_size / 1024:.0f} KB, minutes {(time.time() - t0) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

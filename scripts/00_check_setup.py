# ---------------------------------------------------------------------------
# IRAT major project | Phase 1 (Foundation) | all tiers
#
# WHAT IT DOES
#   Checks that packages, data files and the frozen minor-project models are in
#   place, then recomputes the minor project's ranking numbers and compares
#   them with the locked values.
#
# HOW TO RUN (from the irat-major folder)
#   python scripts/00_check_setup.py
#
# EXPECTED
#   Every line says OK. The grievance file says MISSING until you run
#   scripts/01_get_data.py. Paste the output if anything says PROBLEM.
# ---------------------------------------------------------------------------
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def line(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    return ok


def main():
    good = line(sys.version_info >= (3, 10), f"Python {sys.version.split()[0]} (needs 3.10 or newer)")
    for name in ["numpy", "pandas", "scipy", "geopandas", "shapely", "pytest"]:
        try:
            good &= line(True, f"{name} {importlib.import_module(name).__version__}")
        except ImportError:
            good &= line(False, f"{name} is not installed: run  pip install -r requirements.txt")
    if not good:
        sys.exit("\nFix the problems above first.")

    import pandas as pd
    from irat import ahp, config as C

    for f in [C.WARD_MAP, C.FIX_MY_STREET, C.WORK_ORDERS, C.WARD_NAMES]:
        good &= line(f.exists(), f.name)
    print(("OK       " if C.GRIEVANCES.exists() else "MISSING  ") + C.GRIEVANCES.name +
          ("" if C.GRIEVANCES.exists() else "  -> run scripts/01_get_data.py"))
    for f in ["best.pt", "resnet50_severity.pth"]:
        found = (C.MINOR_MODELS / f).exists()
        good &= line(found, f"minor project model {f}" + ("" if found else f"  -> copy it into {C.MINOR_MODELS}"))

    zones = pd.read_csv(C.BASELINE / "phase5B_zones_with_traffic.csv")
    old = pd.read_csv(C.BASELINE / "phase5A_zones_scored.csv")
    x = ahp.criteria(zones)
    _, cr = ahp.weights_and_cr()
    rho = ahp.sensitivity(x)
    score = x @ C.AHP_WEIGHTS
    print("\nMinor project ranking, recomputed:")
    good &= line(len(zones) == 172, f"zones {len(zones)} (locked 172)")
    good &= line(abs(cr) < 5e-5, f"consistency ratio {abs(cr):.4f} (locked 0.0000)")
    good &= line(round(rho.min(), 4) == 0.9925, f"lowest Spearman {rho.min():.4f} (locked 0.9925)")
    good &= line(round(rho.mean(), 4) == 0.9971, f"mean Spearman {rho.mean():.4f} (locked 0.9971)")
    good &= line(abs(score - old["priority_score"]).max() < 1e-9, "all 172 priority scores match the saved file")
    print("\nRESULT:", "ready" if good else "fix the PROBLEM lines")


if __name__ == "__main__":
    main()

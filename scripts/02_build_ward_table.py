# ---------------------------------------------------------------------------
# IRAT major project | Phase 1 (Foundation) | Tier 5 (Fairness)
#
# WHAT IT DOES
#   Builds data/processed/ward_table.csv: one row for each of Bengaluru's 198
#   wards with population, SC/ST share, literacy, pothole complaints, potholes
#   logged in 2022 and road spending. Every later fairness test reads this file.
#
# HOW TO RUN:  python scripts/02_build_ward_table.py   (about 1 minute)
# EXPECTED:    "RESULT: ward table is ready". Paste the whole output.
# ---------------------------------------------------------------------------
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scipy.stats import spearmanr

from irat import config as C
from irat.wards import build_ward_table


def main():
    if not C.GRIEVANCES.exists():
        sys.exit("The complaint file is missing. Run scripts/01_get_data.py first.")
    t, k = build_ward_table()
    print(f"Wards: {len(t)}, total area {t['area_km2'].sum():.0f} sq km, population {t['population'].sum():,}")
    print(f"Pothole complaints 2020-2024: {k['complaints']:,} (from citizens {k['complaints_citizen']:,}), "
          f"without a ward {k['complaints_no_ward']}")
    print(f"Potholes logged in 2022: {k['logged']:,}, outside every ward {k['logged_no_ward']}, "
          f"ward label agrees with map {k['label_agrees']:.1%}")
    print(f"Road spending 2018-2023 tied to a ward: Rs {t['road_spend_rs'].sum() / 1e7:,.0f} crore")

    problems = []
    if len(t) != 198 or not t["ward_no"].is_unique:
        problems.append("the table does not have 198 different wards")
    if t.isna().any().any():
        problems.append("blank cells in " + ", ".join(t.columns[t.isna().any()]))
    if k["complaints_no_ward"] or t["complaints_2020_24_all_channels"].sum() != k["complaints"]:
        problems.append("some complaints were lost in the join")
    if t["logged_2022"].sum() != k["logged"] - k["logged_no_ward"]:
        problems.append("some logged potholes were lost in the join")
    if not 600 < t["area_km2"].sum() < 800 or t["area_km2"].max() > 50:
        problems.append("ward areas look wrong")

    cols = ["population", "complaints_2020_24", "complaints_per_1000", "logged_2022", "road_spend_per_person_rs"]
    print("\nSpread across wards:")
    print(t[cols].quantile([0, 0.1, 0.5, 0.9, 1]).round(1).to_string())

    print("\nFirst look only, NOT a paper result (rank correlation, -1 to 1):")
    pairs = [("logged_2022_not_rejected", "complaints_2022", "potholes logged vs citizen complaints, 2022"),
             ("sc_st_share", "complaints_per_1000", "SC/ST share vs complaints per 1,000 people"),
             ("literate_share", "complaints_per_1000", "literacy vs complaints per 1,000 people"),
             ("sc_st_share", "road_spend_per_person_rs", "SC/ST share vs road spending per person")]
    for a, b, text in pairs:
        r, p = spearmanr(t[a], t[b])
        print(f"  {r:+.2f}  ({'p < 0.001' if p < 0.001 else f'p = {p:.3f}'})  {text}")

    print("  Population is from the 2011 census, so per-person figures are too high in wards that grew fast.")

    if problems:
        sys.exit("\nPROBLEM: " + "; ".join(problems))
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    t.to_csv(C.WARD_TABLE, index=False)
    print(f"\nSaved {C.WARD_TABLE.relative_to(C.ROOT)}")
    print("RESULT: ward table is ready")


if __name__ == "__main__":
    main()

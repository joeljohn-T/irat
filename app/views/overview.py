import common as K
import streamlit as st
from irat import dash as D

K.style()
K.header("IRAT", "Intelligent road quality assessment",
         "A working prototype in five tiers: Detect, Map, Predict, Decide and Fairness. Bengaluru is the main city. Chicago is used only to train the prediction. "
         "The main finding is the fairness study. Every number on every page carries one of four labels.")

st.markdown(D.legend_html(), unsafe_allow_html=True)

book = K.book()
tests = K.table("tables/phase7_tests_39.csv")
grid = K.table("tables/phase6_grid_33.csv")
metrics = K.table("city/seed101_metrics.csv")


def pick(placement, name, column="est"):
    r = tests[(tests["placement"] == placement) & (tests["test"] == name)]
    return r.iloc[0][column]


central = grid[grid["central"]]
ranked = central[central["scheduler"] == "ranked list"].iloc[0]
cpsat = central[central["scheduler"] == "OR-Tools CP-SAT"].iloc[0]
map_row = metrics[metrics["method"] == "map"].iloc[0]
all_row = metrics[metrics["method"] == "flag_all"].iloc[0]
cells = K.table("city/map_cells_101_P2.csv")

K.stats([
    ("Bus route cells in the wards (H3 resolution 9)", D.fmt(len(cells), "int"), book.label("map_cells_101_P2.csv", "trips_wd"), "from the BMTC timetable; a timetable, not real runs"),
    ("False alarm cell-days, map vs flag-all (seed 101)", f"{D.fmt(map_row['fa_cell_days'], 'int')} vs {D.fmt(all_row['fa_cell_days'], 'int')}",
     book.label("seed101_metrics.csv", "fa_cell_days"), "one test seed, central settings"),
    ("Potholes repaired, CP-SAT vs ranked list", f"{D.fmt(cpsat['repaired'], 'int')} vs {D.fmt(ranked['repaired'], 'int')}",
     book.label("phase6_grid_33.csv", "repaired"), "25% budget, crew limit 2,000 repairs"),
    ("Complaint gap, SC/ST share vs potholes known (rho, P2)", D.fmt_interval(pick("P2", "T1 rho C0"), pick("P2", "T1 rho C0", "lo"), pick("P2", "T1 rho C0", "hi")),
     book.label("phase7_tests_39.csv", "est"), "wards with a high share have fewer potholes known"),
])

st.markdown("## The five tiers")
st.markdown(
    "| Tier | What it does | Where to look |\n|---|---|---|\n"
    "| 1 Detect | Finds potholes in drive video with YOLO11s, tracks them so one pothole counts once, places them with the drive's GPS | Demo |\n"
    "| 2 Map | Keeps a belief per H3 cell of the bus routes and updates it day by day | City map |\n"
    "| 3 Predict | Predicts complaints per ward and month, trained on Chicago and transferred to Bengaluru | Predict |\n"
    "| 4 Decide | Ranks potholes with AHP variants and schedules repairs under a budget and a crew limit | Decide |\n"
    "| 5 Fairness | Tests whether a fleet of vans finds the potholes that complaints miss | Fairness |")

st.markdown("## What this site shows and does not show")
K.note("It shows saved results from the earlier phases and one demo run of the software on a Brazilian public drive dataset. It adds no new research result. "
       "The demo shows that the software runs from video to repair list; it does not show detection accuracy. Detection accuracy was measured on RoadSens-4M and stays as reported in Phase 2 and 3. "
       "The Brazilian drive is never placed on Bengaluru.")

counts = D.label_counts(book)
st.markdown("## Labels in the data bundle")
K.caption("Metric columns by label (identifier columns carry no label).")
K.stats([(k, D.fmt(v, "int"), k, "metric columns") for k, v in counts.items()])

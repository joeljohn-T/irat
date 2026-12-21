import common as K
import numpy as np
import pandas as pd
import streamlit as st
from irat import dash as D
from irat import dashfig as F

K.style()
K.header("Tier 2 · Map · Bengaluru bus routes", "City map: one simulated year",
         "The map's belief for each route cell, day by day, for one test seed (101) under placement P2 with the central settings. "
         "The pothole truth, the van detections and the complaints are simulated; the roads and the bus timetable are real.")

book = K.book()
cells = K.table("city/map_cells_101_P2.csv")
dates, post = K.posterior()
count = K.potholes()
metrics = K.table("city/seed101_metrics.csv")
methods = K.table("tables/phase4_methods_22.csv")
days = post.shape[0]

lab_post = "Simulated"

day = st.slider("Day of the simulated year", 0, days - 1, 120, help="Day 0 is 1 April 2027")
state = D.cell_day_state(post, count, day)
counts = D.day_counts(state)
st.markdown(f"**{D.date_for_day(day)}**, day {day}.")

K.stats([
    ("Cells flagged today", D.fmt(counts["flagged"], "int"), lab_post, "posterior at least 0.5"),
    ("False alarms today", D.fmt(counts["false_alarm"], "int"), lab_post, "flagged, no pothole there"),
    ("Flagged and a pothole is there", D.fmt(counts["hit"], "int"), lab_post, "flagged cells with a pothole"),
    ("Cells holding a pothole", D.fmt(counts["with_pothole"], "int"), lab_post, "simulated truth"),
])

left, right = st.columns([3, 1])
with right:
    mode = st.radio("Colour cells by", ["Posterior", "Flags against the truth"])
    show_wards = st.checkbox("Ward outlines", value=True)
    show_roads = st.checkbox("Arterial and sub-arterial roads", value=False)
wards_gj = K.geo("geo/wards.geojson") if show_wards else None
roads_gj = K.geo("geo/roads_main.geojson") if show_roads else None
layers = F.geojson_layers(wards_gj, roads_gj)
view = K.bengaluru_view(900, 560)
with left:
    if mode == "Posterior":
        fig = F.cell_map(cells, state["posterior"], view, "Posterior", layers=layers)
        K.plot(fig, key="city_post")
        K.ramp_legend("sequential", "0", "1", "posterior that the cell holds a pothole")
    else:
        fig = F.flag_map(cells, state, view, layers=layers)
        K.plot(fig, key="city_flags")
        K.map_legend([(D.ACCENT, "flagged, pothole there"), (D.AMBER, "false alarm"), (D.INK, "pothole not flagged"), ("#D6D3D1", "nothing flagged, no pothole")])

st.markdown("## Over the year")
flag_all = post >= 0.5
series = pd.DataFrame(dict(day=np.arange(days), flagged=flag_all.sum(axis=1), false_alarms=(flag_all & (count == 0)).sum(axis=1)))
K.plot(F.lines(series, "day", ["flagged", "false_alarms"], ["Cells flagged", "False alarms"], [D.ACCENT, D.AMBER], height=300), key="city_year")
K.caption("Label: " + D.chip_html(lab_post))
exact = int(cells["flagged_days"].sum())
drift = int(flag_all.sum()) - exact
K.note(f"Daily counts use posteriors saved to four decimals; against the run's exact total of {D.fmt(exact, 'int')} flagged cell-days they differ by {D.fmt(abs(drift), 'int')}.")

st.markdown("## This seed and the 20-seed means")
row = metrics[metrics["method"] == "map"].iloc[0]
K.stats([
    ("False alarm cell-days (seed 101)", D.fmt(row["fa_cell_days"], "int"), book.label("seed101_metrics.csv", "fa_cell_days"), "map at posterior 0.5"),
    ("Flagged cell-days (seed 101)", D.fmt(row["flagged_cell_days"], "int"), book.label("seed101_metrics.csv", "flagged_cell_days"), ""),
    ("Covered potholes never flagged", D.fmt(row["detect_route_never"], "pct"), book.label("seed101_metrics.csv", "detect_route_never"), "share of potholes on the route"),
    ("Repairs never cleared", D.fmt(row["repair_never"], "pct"), book.label("seed101_metrics.csv", "repair_never"), "share of repaired potholes the map kept flagged"),
])

central = methods[methods["variant"] == "central"]
shown = ["fa_cell_days", "flagged_cell_days", "detect_route_never", "repair_never"]
wide = central[central["metric"].isin(shown)].pivot_table(index="metric", columns="method", values="mean").reindex(shown).reset_index()
wide = wide[["metric", "map", "flag_all", "B1", "B2"]]
wide.columns = ["metric", "map", "flag_all", "B1", "B2"]
K.fixed_table(wide, book.table_label("phase4_methods_22.csv", ["mean"]), "Means over the 20 test seeds, central settings, by method. B1 and B2 are the two baselines.",
              formats=dict(map="dec3", flag_all="dec3", B1="dec3", B2="dec3"))
K.note("One seed is one example. The means show how far a single year can sit from the average.")

import common as K
import pandas as pd
import streamlit as st
from irat import dash as D
from irat import dashfig as F

K.style()
K.header("Demo · a real drive in Brazil", "From road video to repair list",
         "Three cars drove the same road. The software marked what it took for potholes, put the marks on a map, ranked the spots and picked which ones to repair.")

book = K.book()
summary = K.jtable("tables/demo_summary_45.json")
cells = K.table("tables/demo_cells_45.csv")
tracks = K.table("tables/demo_tracks_45.csv")
repairs = D.rename_values(K.table("tables/demo_repairs_45.csv"), road_class=D.ROAD_NAMES)
labels = summary["labels"]
drives = summary["drives"]
rep = summary["repair"]
order = ("3", "6", "9")
chosen = repairs[repairs["selected"]]
waiting = repairs[~repairs["selected"]]
left_over = rep["budget"] - rep["spent"]
marks = D.paved_marks(tracks)

K.answer([
    ("It runs from start to finish.", "Video in, repair list out, on real footage.", "Demo"),
    ("Marks made:", "{}, {} and {}".format(*(D.fmt(drives[d]["tracks"], "int") for d in order)) + " in the three drives. One spot counts once per drive.", labels["tracks"]),
    ("Spots flagged:", f"{D.fmt(summary['flagged_after']['9'], 'int')} of {D.fmt(summary['route_cells'], 'int')} map cells after all three drives.", labels["flagged"]),
    ("Spots to repair:", f"{D.fmt(len(chosen), 'int')}, costing {D.fmt(rep['spent'], 'rs')} of a {D.fmt(rep['budget'], 'rs')} budget."
     + (f" The next cheapest spot costs {D.fmt(waiting['cost_rs'].min(), 'rs')}, more than the {D.fmt(left_over, 'rs')} left." if len(waiting) and waiting["cost_rs"].min() > left_over else ""),
     labels["repair_list"]),
    ("This road is not a pothole test.", f"{D.fmt(marks['dirt'], 'int')} of the {D.fmt(marks['all'], 'int')} marks are on dirt road and only {D.fmt(marks['asphalt'], 'int')} are on asphalt. "
     "We only count a hole in asphalt or concrete as a pothole, so most of these marks are not potholes. To see real ones being found, open Watch it find potholes.", labels["tracks"]),
])

st.markdown("## The map after each drive")
n = st.select_slider("Drives included", options=[1, 2, 3], value=3, format_func=lambda i: {1: "first drive", 2: "two drives", 3: "all three drives"}[i])
last = {1: "d3", 2: "d6", 3: "d9"}[n]
shown_drives = {1: [3], 2: [3, 6], 3: [3, 6, 9]}[n]
post = cells[f"post_after_{last}"]
flag = post >= summary["settings"]["flag"]
view = D.map_view(cells["lon"], cells["lat"], 1100, 540, pad=0.08)
K.plot(F.demo_map(cells, post, flag, tracks[tracks["drive"].isin(shown_drives)], view, title="Belief"), key="demo_map")
K.map_legend([(D.AMBER, "marked by the software"), (D.INK, "ring: flagged cell")])
K.ramp_legend("sequential", "0", "1", "belief that the cell holds a pothole")
st.markdown(f"{D.chip_html(labels['posterior'])} {D.fmt(int(flag.sum()), 'int')} of {D.fmt(len(cells), 'int')} cells are flagged now.", unsafe_allow_html=True)
K.note("Move the slider. One drive is weak evidence, so few cells are flagged. When later cars see a pothole in the same cell, the belief grows. When they see nothing, it falls.")

st.markdown("## What to repair first")
K.labelled_table(repairs, "demo_repairs_45.csv", columns=["selected", "potholes", "road_class", "C", "score", "cost_rs"],
                 formats=dict(C="dec2", score="dec2", cost_rs="int"))
K.note("Each row is one flagged cell, best score first. The score mixes severity, road type and belief. Severity is set to Medium everywhere, because dashcam size does not tell depth. "
       "The solver then picks the cells that give the most score for the money.")

with K.details("Details: full lists, road surfaces and video timing"):
    K.labelled_table(repairs, "demo_repairs_45.csv", formats=dict(C="dec3", score="dec3", cost_rs="int"))
    K.note("Priority is High from 0.70 and Medium from 0.40. " + f"The ranked list and the best-score-per-rupee list reach the same total score ({D.fmt(rep['ranked_objective'], 'int')}) here, because the set is small. "
           "Costs are the Bengaluru median, assumed for Brazil.")
    by_surface = tracks.groupby(["drive", "surface"]).size().reset_index(name="potholes")
    by_surface.columns = ["Drive", "Surface", "Marks"]
    K.fixed_table(by_surface, labels["tracks"], "Marks by drive and road surface.")
    rate = [{"Drive": int(d), "First third": v["fps_by_third"][0], "Middle third": v["fps_by_third"][1], "Last third": v["fps_by_third"][2]} for d, v in drives.items()]
    K.fixed_table(pd.DataFrame(rate), labels["video_time"], "Video frames per second. Drive 9 slows down towards its end.", formats={"First third": "dec1", "Middle third": "dec1", "Last third": "dec1"})
    K.note("The video clock of drive 9 is assumed. Drives 3 and 6 are measured.")

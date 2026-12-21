import common as K
import pandas as pd
import streamlit as st
from irat import dash as D
from irat import dashfig as F

K.style()
K.header("Tier 1 to 4 · PVS drives 3, 6 and 9 (Brazil)", "Demo: three passes of one route",
         "The software run end to end on a public drive dataset: detections tracked, placed with the drive's GPS, folded into the H3 map, ranked and scheduled. "
         "This is a replay of saved detections. It shows that the software runs, not how accurate it is. These points are never placed on Bengaluru.")

K.note("The page after this one, Demo: replay of drive 3, plays the road video with the saved boxes and rebuilds these lists second by second.")

book = K.book()
summary = K.jtable("tables/demo_summary_45.json")
cells = K.table("tables/demo_cells_45.csv")
tracks = K.table("tables/demo_tracks_45.csv")
priority = K.table("tables/demo_priority_45.csv")
repairs = K.table("tables/demo_repairs_45.csv")
labels = summary["labels"]
drives = summary["drives"]
rep = summary["repair"]

K.stats([
    ("Tracks per drive (3, 6, 9)", " / ".join(D.fmt(drives[d]["tracks"], "int") for d in ("3", "6", "9")), labels["tracks"], "one pothole counts once"),
    ("Route cells driven", D.fmt(summary["route_cells"], "int"), labels["km_per_cell"], "H3 resolution 9, about 10.7 km per drive"),
    ("Cells flagged after drive 3, 6, 9", " / ".join(D.fmt(summary["flagged_after"][d], "int") for d in ("3", "6", "9")), labels["flagged"], "posterior at least 0.5"),
    ("Cells repaired", f"{D.fmt(repairs['selected'].sum(), 'int')} for {D.fmt(rep['spent'], 'rs')} of {D.fmt(rep['budget'], 'rs')}", labels["repair_list"], "costs Assumed for Brazil"),
])

st.markdown("## The map after each pass")
n = st.select_slider("Passes included", options=[1, 2, 3], value=3, format_func=lambda i: {1: "drive 3", 2: "drives 3 and 6", 3: "drives 3, 6 and 9"}[i])
last = {1: "d3", 2: "d6", 3: "d9"}[n]
shown_drives = {1: [3], 2: [3, 6], 3: [3, 6, 9]}[n]
post = cells[f"post_after_{last}"]
flag = post >= summary["settings"]["flag"]
view = D.map_view(cells["lon"], cells["lat"], 1100, 540, pad=0.08)
fig = F.demo_map(cells, post, flag, tracks[tracks["drive"].isin(shown_drives)], view, title=f"Posterior after {n} pass" + ("es" if n > 1 else ""))
K.plot(fig, key="demo_map")
K.map_legend([(D.AMBER, "pothole track"), (D.INK, "ring: flagged cell")])
K.ramp_legend("sequential", "0", "1", "posterior that the cell holds a pothole")
st.markdown(f"{D.chip_html(labels['posterior'])} {D.fmt(int(flag.sum()), 'int')} of {D.fmt(len(cells), 'int')} cells are flagged after this pass.", unsafe_allow_html=True)
K.note("One pass with a detection flags a cell only when the drive covers about 0.25 km or less of road in it, so one drive alone flags few cells. Three passes of the same route show the map's idea. "
       "Drive 9's time shift is Assumed. Drives 3 and 6 are Measured.")

st.markdown("## Priority list")
K.labelled_table(priority, "demo_priority_45.csv", formats=dict(C="dec3", score="dec3", S="dec2", T="dec2"))
K.note("S is Medium for every cell (Assumed) because dashcam size does not predict depth. So the list is ranked by road class T and the cell posterior C. Bands: High at 0.70 or more, Medium at 0.40 or more.")

st.markdown("## Repair list")
K.labelled_table(repairs, "demo_repairs_45.csv", formats=dict(C="dec3", score="dec3", cost_rs="int"))
K.note(f"CP-SAT status {rep['status']}; the ranked list and the greedy list reach the same objective ({D.fmt(rep['ranked_objective'], 'int')}) on this small set.")

st.markdown("## Where the detections fell")
by_surface = tracks.groupby(["drive", "surface"]).size().reset_index(name="tracks")
K.fixed_table(by_surface, labels["tracks"], "Tracks by drive and road surface (PVS surface labels).")

st.markdown("## Frame rate by third of each drive")
rate = [dict(drive=int(d), first_third=v["fps_by_third"][0], middle_third=v["fps_by_third"][1], last_third=v["fps_by_third"][2]) for d, v in drives.items()]
K.fixed_table(pd.DataFrame(rate), labels["video_time"], "Frames per second, from stored frame times. Drive 9 slows down towards its end.", formats=dict(first_third="dec1", middle_third="dec1", last_third="dec1"))

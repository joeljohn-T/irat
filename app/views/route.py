import common as K
import streamlit as st
from irat import config as C
from irat import dash as D
from irat import dashfig as F
from irat import replay as R
from irat import route as T

K.style()
K.header("Demo · 13 real drives in Bangladesh", "From road video to repair list",
         "One car filmed 13 roads around the city of Rajshahi. The software marked the potholes, put them on a map with the car's GPS, ranked the spots and picked which ones to repair.")
K.note(D.ROADSENS_CREDIT)

gone = [p for p in T.saved_files() if not p.exists()]
if gone:
    K.warn("<b>This page needs one more run.</b> Run <span class=\"mono\">python scripts\\49_bangladesh_demo.py</span> once with the internet on, then reload. Missing: "
           + ", ".join(f'<span class="mono">{R.shown_path(p)}</span>' for p in gone) + ".")
    st.stop()

folder = C.RS_ROUTE_RESULTS.name
drives, cells, tracks, repairs, route = (K.result(f"{folder}/{t}.csv") for t in T.TABLES)
summary = K.result_json(f"{folder}/summary_49.json")
labels, rep = summary["labels"], summary["repair"]
rates = K.page_facts()["demo"]["settings"]
quality = T.mark_quality()
chosen = repairs[repairs["selected"]]
quiet = cells[~cells["flagged"]]
busiest = int(quiet["marks"].max()) if len(quiet) else 0

K.answer([
    ("It runs from start to finish.", f"Video in, repair list out, on {D.fmt(summary['km'], 'dec1')} km of real road.", "Demo"),
    ("Potholes marked:", f"{D.fmt(summary['marks'], 'int')}. One pothole should count once, not once per frame.", labels["tracks"]),
    ("Not every mark is right.", f"On the test clips {D.fmt(quality['false'], 'int')} of {D.fmt(quality['marks'], 'int')} marks were false, and {D.fmt(quality['found'], 'int')} of {D.fmt(quality['clear'], 'int')} clear potholes were found.", "Measured"),
    ("Spots flagged:", f"{D.fmt(summary['flagged'], 'int')} of {D.fmt(summary['cells'], 'int')} map cells.", labels["flagged"]),
    ("That uses a low false alarm rate.", f"The map assumes {D.fmt(rates['shown']['false_per_km'], 'dec1')} false alarms per km, as on good roads. On ten of these drives the camera raised {D.fmt(rates['measured']['false_per_km'], 'dec1')}. "
     f"At that rate one drive past is not enough: only {D.fmt(rates['measured']['flagged'], 'int')} of the {D.fmt(summary['cells'], 'int')} cells would be flagged. So read this list as proof that the steps run, not as a list to act on.", labels["flagged"]),
    ("Spots to repair:", f"{D.fmt(len(chosen), 'int')}, costing {D.fmt(rep['spent'], 'rs')} of a {D.fmt(rep['budget'], 'rs')} budget.", labels["repair_list"]),
    ("Almost every road was driven once.", f"That is weak evidence, so only {D.fmt(summary['marks_in_flagged'], 'int')} of the {D.fmt(summary['marks'], 'int')} marks are in flagged cells. "
     "The Minor vs major page shows what repeated passes do.", labels["flagged"]),
])

st.markdown("## The map after the drives")
number = dict(zip(drives["drive"], drives["number"]))
pick = st.selectbox("Show", [0] + drives["drive"].tolist(), key="drive",
                    format_func=lambda d: "All 13 drives" if d == 0 else f"Drive {number[d]}: {drives.set_index('drive').loc[d, 'km']:.1f} km, {drives.set_index('drive').loc[d, 'marks']} marks")
line = route if pick == 0 else route[route["drive"] == pick]
marks = tracks if pick == 0 else tracks[tracks["drive"] == pick]
near = cells if pick == 0 else cells[D.cells_near(cells, line, C.H3_RESOLUTION)].reset_index(drop=True)
marks = marks.assign(drive=marks["drive"].map(number), surface="")
view = D.map_view(line["lon"], line["lat"], 1100, 540, pad=0.1)
K.plot(F.route_map(near, near["belief"], near["flagged"], marks, line, view), key="route_map")
K.map_legend([(D.GREY, "road driven"), (D.AMBER, "marked by the software"), (D.INK, "ring: flagged cell")])
K.ramp_legend("sequential", "0", "1", "belief that the cell holds a pothole")
K.caption("Belief and flags: " + D.chip_html(labels["belief"]) + " Marks: " + D.chip_html(labels["tracks"]))
K.note("Pick one drive to zoom in. The belief starts at 0.2 and goes up when a drive marks a pothole in the cell. It goes down when a drive passes and marks nothing.")

st.markdown("## What to repair first")
shown = D.rename_values(repairs, road_class=D.ROAD_NAMES)
K.fixed_table(shown[["selected", "potholes", "road_class", "C", "score", "cost_rs"]].rename(columns=dict(selected="Chosen for repair", potholes="Marks", road_class="Road type", C="Belief", score="Score", cost_rs="Cost (Rs)")),
              D.weakest([labels["belief"], labels["road_class"], labels["cost_rs"]]), "One row for each flagged cell, best score first.", formats={"Belief": "dec2", "Score": "dec2", "Cost (Rs)": "int"})
K.note("The score mixes severity, road type and belief. Severity is Medium everywhere, because no link between size in dashcam video and depth was found. The solver picks the cells that give the most score for the money. "
       f"The cost is the Bengaluru median, {D.fmt(C.DEMO_COST_RS, 'rs')} per pothole, assumed here.")

st.markdown("## Limits")
st.markdown(f"- {D.chip_html(labels['flagged'])} The map treats one drive as one piece of evidence, whether it marks 1 pothole or {D.fmt(int(tracks.groupby(['drive', 'cell']).size().max()), 'int')}. "
            f"So a cell with many marks can stay unflagged after one drive. The highest here is {D.fmt(busiest, 'int')} marks.\n"
            "- A short stretch in a cell is trusted more than a long one, because it leaves less room for false detections. That can put a cell with 1 mark ahead of a cell with 10.\n"
            "- One of these drives was used to set up the counting, so this page shows that the software works, not how accurate it is.", unsafe_allow_html=True)

with K.details("Details: every drive"):
    K.fixed_table(drives[["number", "minutes", "km", "marks", "marks_per_km", "cells"]].rename(columns=dict(number="Drive", minutes="Minutes", km="Road km", marks="Marks", marks_per_km="Marks per km", cells="Map cells")),
                  "Measured", "All 13 drives with a saved video.", formats={"Minutes": "dec1", "Road km": "dec2", "Marks per km": "dec1"})
    K.note(f"A mark is placed where the car was when the pothole left the picture, which is assumed to be close enough for a cell about 350 m wide. The solver scores {D.fmt(rep['objective'], 'int')}, "
           f"the ranked list {D.fmt(rep['ranked_objective'], 'int')}.")

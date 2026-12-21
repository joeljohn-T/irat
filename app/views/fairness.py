import common as K
import numpy as np
import pandas as pd
import streamlit as st
from irat import dash as D
from irat import dashfig as F

K.style()
K.header("Tier 5 · Fairness · the main finding", "Fairness: who does the road data leave out?",
         "Citizen complaints reach some wards far more than others. The study asks whether a fleet of sensing vans, or complaints joined to the map, shows potholes more evenly across the 198 Bengaluru wards. "
         "It runs on a simulated year with real ward data, over two stand-ins for where the potholes are, so every result here carries the Simulated label.")

book = K.book()
s39 = K.jtable("tables/phase7_summary_39.json")
s41 = K.jtable("tables/phase7_summary_41.json")
tests = K.table("tables/phase7_tests_39.csv")
modes = K.table("tables/phase7_modes_39.csv")
fixes = K.table("tables/phase7_fixes_39.csv")
wards35 = K.table("tables/phase7_wards_35.csv")
wards39 = K.table("tables/phase7_wards_39.csv")
sens = K.table("tables/phase7_sensitivity_40.csv")
moran = K.table("tables/phase7_moran_36.csv")
cover = K.table("tables/phase7_coverage_41.csv")

placement = st.radio("Where the potholes are placed", ["P2", "P1"], horizontal=True,
                     format_func=lambda x: {"P2": "P2: even per road km (central)", "P1": "P1: per ward, like the 2022 Fix My Street survey"}[x])
K.note("A result is firm only when both placements give it. There is no true pothole count per ward, so these two stand in for it, and each can fail in its own way.")

st.markdown("## The verdicts")
over = s39["overall"]
meaning = {
    "T1 demographic": "Do high SC/ST-share wards have fewer potholes known under complaints, and does the fleet change that?",
    "T2 blind spots": "Do complaints and the fleet leave out the same wards?",
    "F1 against F0": "Van re-checks quiet wards, against the fleet map alone",
    "F2 against F0": "Van with prediction, against the fleet map alone",
    "F3 against F0": "Complaints joined to the map, against the fleet map alone",
    "F4 against F0": "All three together, against the fleet map alone",
}
for key in over:
    per = s39["verdicts"][key]
    K.verdict(f"{key}: {over[key]}", "Simulated", f"{meaning[key]}. P2 {per['P2']}, P1 {per['P1']}.")

st.markdown("## The gap and the two tests")
rows = D.test_rows(tests, placement)
K.plot(F.forest(rows, "test", "est", "lo", "hi", height=300), key="forest")
K.caption("Spearman correlation across wards; negative means high SC/ST-share wards are worse off. Bars are 95% ward-bootstrap intervals. Label: " + D.chip_html(book.label("phase7_tests_39.csv", "est")))
K.labelled_table(rows, "phase7_tests_39.csv", formats=dict(est="dec3", lo="dec3", hi="dec3", p="dec3", holm_p="dec3"))
K.note("INCONCLUSIVE means complaints show a gap, the fleet does not, but the difference between them is not clear. Nearby wards are alike (Moran's I below), so the intervals are probably too narrow.")

st.markdown("## How much of each ward is known")
mode_names = {"C0": "C0 complaints only", "F0": "F0 fleet map", "F1": "F1 van re-checks quiet wards", "F2": "F2 van with prediction", "F3": "F3 complaints joined to the map", "F4": "F4 all three"}
m = modes[modes["placement"] == placement].copy()
m["mode_name"] = m["mode"].map(mode_names)
fig = F.grouped_bars(m, "mode", ["city_known", "group_known"], ["Whole city", "Bottom fifth by bus coverage"], [D.INK, D.ACCENT], title="Share of potholes known before repair", height=340)
K.plot(fig, key="modes")
K.caption("Label: " + D.chip_html(book.label("phase7_modes_39.csv", "city_known")))
K.labelled_table(m, "phase7_modes_39.csv", columns=["mode", "city_known", "group_known", "rho", "rho_label", "fa", "precision"],
                 formats=dict(city_known="dec3", group_known="dec3", rho="dec3", fa="int", precision="dec3"))

st.markdown("## The fixes")
fx = fixes[fixes["placement"] == placement].copy()
K.labelled_table(fx, "phase7_fixes_39.csv", columns=["mode", "verdict", "why", "group_diff", "group_lo", "group_hi", "city_known_diff", "fa_change", "precision"],
                 formats=dict(group_diff="dec3", group_lo="dec3", group_hi="dec3", city_known_diff="dec3", fa_change="dec3", precision="dec3"))
K.note("A fix HARMS when it raises false alarm cell-days by more than 10% over the fleet map, even if it helps the bottom fifth. The vans raise false alarm cell-days by well over 100%; complaint fusion raises them by about 2%.")

st.markdown("## Wards")
mode = st.selectbox("Known share under", list(mode_names), index=1, format_func=lambda x: mode_names[x])
table = D.sc_st_ward_table(wards35, wards39, placement, mode)
view = K.bengaluru_view(900, 520)
colA, colB = st.columns(2)
with colA:
    hover = [f"{n}<br>SC/ST share {v:.3f}" for n, v in zip(table["ward_name"], table["sc_st_share"])]
    K.plot(F.ward_map(K.geo("geo/wards.geojson"), table, "sc_st_share", view, "SC/ST share", hover=hover, height=440), key="trait_map")
    K.ramp_legend("sequential", D.fmt(table["sc_st_share"].min(), "dec2"), D.fmt(table["sc_st_share"].max(), "dec2"), "SC/ST share of population (census 2011)")
with colB:
    hover = [f"{n}<br>known {v:.3f}" if not np.isnan(v) else f"{n}<br>no potholes" for n, v in zip(table["ward_name"], table["known_share"])]
    K.plot(F.ward_map(K.geo("geo/wards.geojson"), table, "known_share", view, "Known share", vmin=0, vmax=1, hover=hover, height=440), key="known_map")
    K.ramp_legend("sequential", "0", "1", "share of the ward's potholes known before repair")
K.caption("Right map label: " + D.chip_html("Simulated") + " Left map label: " + D.chip_html(book.label("phase7_wards_35.csv", "sc_st_share")) + " Wards without potholes under P1 are left blank.")

st.markdown("## Do the results hold up?")
sv = sens[sens["placement"] == placement]
K.labelled_table(sv, "phase7_sensitivity_40.csv", columns=["variant", "label", "T1", "T2", "F1_verdict", "F2_verdict", "F3_verdict", "F4_verdict", "c0_rho", "f0_rho", "diff"],
                 formats=dict(c0_rho="dec3", f0_rho="dec3", diff="dec3"))
K.note("Each row changes one assumption: van size, complaint odds ratio, prior bounds, complaint years and others. The fix verdicts are the same in every row where they are computed; the density control and the population weights only re-test the gap. T1 changes in some rows.")

st.markdown("## Neighbouring wards are alike")
K.labelled_table(moran, "phase7_moran_36.csv", formats=dict(I="dec3", p="dec3", n="int", dropped="int"))
K.note("Moran's I measures how alike neighbouring wards are. A positive I with a small p-value means neighbours resemble each other.")

st.markdown("## Chennai: does bus coverage fall with road class?")
K.verdict(f"Chennai: {s41['verdict']}", book.table_label("phase7_coverage_41.csv", ["share"]),
          "Coverage is the share of road km within reach of a bus route. The pattern falls from arterial to other roads in every routing variant tried.")
variants = [v for v in cover[cover["city"] == "Chennai"]["variant"].unique()]
var = st.selectbox("Chennai routing variant", variants, index=0)
cv = cover[((cover["city"] == "Chennai") & (cover["variant"] == var)) | (cover["city"] == "Bengaluru")].copy()
order = ["arterial", "sub_arterial", "other", "all"]
cv["group"] = pd.Categorical(cv["group"], order, ordered=True)
cv = cv.sort_values(["city", "group"]).reset_index(drop=True)
wide = cv.pivot(index="group", columns="city", values="share").reset_index()
wide["group"] = wide["group"].astype(str)
fig = F.grouped_bars(wide, "group", ["Bengaluru", "Chennai"], ["Bengaluru", "Chennai"], [D.INK, D.ACCENT], title="Share of road km covered by a bus route", height=320)
K.plot(fig, key="coverage")
K.labelled_table(cv.assign(group=cv["group"].astype(str)), "phase7_coverage_41.csv", formats=dict(road_km="dec1", covered_km="dec1", share="dec3", lo="dec3", hi="dec3"))
K.note("Bengaluru coverage uses the BMTC route shapes. Chennai routes are the shortest drivable path between consecutive stops, so they are Assumed; the variants change the snapping distance and the allowed winding.")

st.markdown("## Limits")
st.markdown("- The P1 blind-spot result may come partly from how P1 is built: a fixed complaint count per ward divided by an assumed pothole count. This is untested.\n"
            "- \"Known\" is counted before repair, which favours the fleet.\n"
            "- Census figures are from 2011. There is no income data.\n"
            "- Nearby wards are alike, so the ward-bootstrap intervals are probably too narrow.\n"
            "- Van size, the complaint odds ratio and the false alarm guard are assumed values.")

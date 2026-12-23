import common as K
import numpy as np
import pandas as pd
import streamlit as st
from irat import config as C
from irat import dash as D
from irat import dashfig as F

K.style()
K.header("Results · Bengaluru · step 5 Fairness", "Fairness: does any ward get left out?",
         "Some wards complain about potholes far more than others, so a city that relies on complaints will miss some areas. This page asks whether cameras on city buses spread the attention more evenly. "
         "The ward data are real. The year of potholes, buses and complaints is simulated.")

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
gaps = K.table("tables/phase7_gaps_36.csv")
cover = K.table("tables/phase7_coverage_41.csv")
lab_known = book.label("phase7_modes_39.csv", "city_known")
lab_test = book.label("phase7_tests_39.csv", "est")
lab_fix = book.label("phase7_fixes_39.csv", "fa_change")
lab_gap = book.label("phase7_gaps_36.csv", "rho")

checks = K.claim_checks()
late = str(C.CHK_CLOSE_DAYS[1])
if checks:
    layouts = checks["fairness"].values()
    seen = [f["seen"] for f in layouts]
    strict_clear = all(f["gap_seen"]["lo"] > 0 for f in layouts)
    found = (f"Complaints reveal {D.share_span(modes, 'C0', 'city_known')} of potholes before repair. Bus cameras can really see {K.claim_span([s['bus_seen'] for s in seen])}. "
             f"The map flags the area around {D.share_span(modes, 'F0', 'city_known')}, but most of those potholes are on side roads that no bus uses.")
    strict = " Counting only potholes on a bus route, it is clear in both layouts, but that count was chosen after the results were seen." if strict_clear else ""
    delay = (f" This only works if complaints are closed when the pothole is fixed. Closed {late} days late, they raise false alarms by {K.claim_span([v[late] for v in checks['closing'].values()])}, "
             f"over the {D.fmt(C.FAIR_FIX_FA_GUARD, 'pct0')} limit.")
else:
    found = f"Complaints reveal {D.share_span(modes, 'C0', 'city_known')} of potholes before repair. The bus map flags the area around {D.share_span(modes, 'F0', 'city_known')}."
    strict = delay = ""

K.answer([
    ("Real complaints show a gap.", "Wards with a higher share of Scheduled Caste and Scheduled Tribe (SC/ST) residents file fewer complaints for the potholes a 2022 city survey found there. "
                                    "Of the four things measured, this is the one that holds up in every check.", lab_gap),
    ("Both methods miss most potholes.", found, lab_known),
    ("Buses may close the gap.", "In the simulated year it is found with complaints and not with bus cameras. In the test planned in advance, the improvement is clear in only one of the two pothole layouts." + strict, lab_test),
    ("Buses may also miss other wards.", "Less literate wards and more crowded wards have less bus coverage. This is a hint, not proof.", lab_gap),
    ("Feeding complaints into the bus map can help.", f"In the wards with the least bus coverage it raises the share of flagged potholes by {D.share_span(fixes, 'F3', 'group_diff', unit=' points')}, with {D.share_span(fixes, 'F3', 'fa_change')} more false alarms." + delay, lab_fix),
    ("A re-check van finds more, but at a cost.", f"It raises false alarms by {D.share_span(fixes, 'F1', 'fa_change')}. The limit set before the test was {D.fmt(C.FAIR_FIX_FA_GUARD, 'pct0')}.", lab_fix),
])
if not checks:
    K.need_checks()

st.markdown("## Which wards get less?")
K.note("This part uses real data only. Each column is a type of ward. Less means that the more a ward is like that, the lower the figure on the left. "
       "The number runs from -1 to +1, and 0 means no link.")
K.fixed_table(D.ward_gap_table(gaps), book.table_label("phase7_gaps_36.csv", ["rho", "lo", "hi", "holm_p"]), "Four measurements against four facts about the residents, for Bengaluru's 198 wards.")
K.note("The SC/ST column is the main check, chosen before these tests were run. Not certain means it could still be chance once all four rows are counted together. "
       "The other three columns were extra checks without that correction, so read them as hints. A link does not show the cause.")
ward_type = st.selectbox("Show the likely range for wards with", list(C.FAIR_TRAITS), format_func=lambda x: D.WARD_TYPE_NAMES[x].lower().replace("sc/st", "SC/ST"), key="ward_type")
K.plot(F.forest(D.ward_gap_rows(gaps, ward_type), "measure", "rho", "lo", "hi", height=300), key="ward_gaps")
K.caption("Left of 0: less in these wards. Right of 0: more. If the line crosses 0, there is no clear link. The lines are not corrected for testing four things at once. Label: " + D.chip_html(lab_gap))

st.markdown("## What happens in a simulated year?")
placement = st.radio("Where are the potholes assumed to be?", ["P2", "P1"], horizontal=True, format_func=lambda x: D.PLACEMENT_NAMES[x])
K.note("Nobody knows the true number of potholes in each ward, so the study was run with two layouts. A result is only trusted when both agree. This choice changes the charts below.")

st.markdown("## How many potholes does each method find?")
m = D.rename_values(modes[modes["placement"] == placement], mode=D.MODE_NAMES, rho_label=D.VERDICT_NAMES)
K.plot(F.grouped_bars(m, "mode", ["city_known", "group_known"], ["Whole city", "Wards with the least bus coverage"], [D.INK, D.ACCENT], title=None, height=360, percent=True), key="modes")
K.caption("Share of potholes that are in a flagged area, or complained about, before they are repaired. This counts potholes on side roads near a bus route too. The second bar is the fifth of wards with the least bus coverage. Label: " + D.chip_html(lab_known))

st.markdown("## Which additions are worth it?")
fx = D.rename_values(fixes[fixes["placement"] == placement], mode=D.MODE_NAMES, verdict=D.VERDICT_NAMES)
worth = pd.DataFrame({"Method": fx["mode"], "Result": fx["verdict"], "Least-covered wards (points)": 100 * fx["group_diff"],
                      "Whole city (points)": 100 * fx["city_known_diff"], "False alarms (%)": 100 * fx["fa_change"]})
K.fixed_table(worth, book.table_label("phase7_fixes_39.csv", ["group_diff", "city_known_diff", "fa_change", "verdict"]), "Increase compared with bus cameras alone, in potholes known and in false alarms.",
              formats={c: "dec1" for c in worth.columns[2:]})
K.note("Every false alarm can send a crew out for nothing. The rule, fixed before the test: an addition that raises false alarms by more than 10% fails, even if it finds more potholes.")

st.markdown("## Is there a gap for wards with a higher SC/ST share?")
rows = D.rename_values(D.test_rows(tests, placement), test=D.GAP_TEST_NAMES, verdict=D.VERDICT_NAMES, placement=D.PLACEMENT_NAMES)
gap_names = [D.GAP_TEST_NAMES[k] for k in ("T1 rho C0", "T1 rho F0", "T1 F0 minus C0")]
K.plot(F.forest(rows[rows["test"].isin(gap_names)], "test", "est", "lo", "hi", height=260), key="forest")
K.caption("Left of 0: wards with a higher SC/ST share are worse off. Right of 0: better off. If the line crosses 0, the result may be chance. Label: " + D.chip_html(lab_test))

mode = st.selectbox("Potholes known with", list(D.MODE_NAMES), index=1, format_func=lambda x: D.MODE_NAMES[x])
table = D.sc_st_ward_table(wards35, wards39, placement, mode)
view = K.bengaluru_view(620, 440)
colA, colB = st.columns(2)
with colA:
    hover = [f"{n}<br>SC/ST share {100 * v:.0f}%" for n, v in zip(table["ward_name"], table["sc_st_share"])]
    K.plot(F.ward_map(K.geo("geo/wards.geojson"), table, "sc_st_share", view, "SC/ST share", hover=hover, height=440, showscale=False), key="trait_map")
    K.ramp_legend("sequential", D.fmt(table["sc_st_share"].min(), "pct0"), D.fmt(table["sc_st_share"].max(), "pct0"), "SC/ST share of residents, census 2011")
with colB:
    hover = [f"{n}<br>{100 * v:.0f}% known" if not np.isnan(v) else f"{n}<br>no potholes" for n, v in zip(table["ward_name"], table["known_share"])]
    K.plot(F.ward_map(K.geo("geo/wards.geojson"), table, "known_share", view, "Known", vmin=0, vmax=1, hover=hover, height=440, showscale=False), key="known_map")
    K.ramp_legend("sequential", "0%", "100%", "potholes known before repair")
K.caption("Left map: " + D.chip_html(book.label("phase7_wards_35.csv", "sc_st_share")) + " Right map: " + D.chip_html("Simulated") + " Blank wards have no potholes in this layout.")

st.markdown("## Which roads do buses miss?")
patterns = "Small roads are the blind spot in both cities." if s41["verdict"] == "HOLDS" else "The two cities differ."
variant = "central"
both = cover[((cover["city"] == "Chennai") & (cover["variant"] == variant)) | (cover["city"] == "Bengaluru")]
wide = both.pivot(index="group", columns="city", values="share").reindex(list(D.ROAD_NAMES)).reset_index()
wide = D.rename_values(wide, group=D.ROAD_NAMES)
K.plot(F.grouped_bars(wide, "group", ["Bengaluru", "Chennai"], ["Bengaluru", "Chennai"], [D.INK, D.ACCENT], title=None, height=320, percent=True), key="coverage")
K.caption(f"Share of road length that a bus passes. {patterns} Label: " + D.chip_html(book.table_label("phase7_coverage_41.csv", ["share"])))

with K.details("Details: all tests and tables"):
    K.stats([(name, D.VERDICT_NAMES[s39["overall"][key]], "Simulated", "both pothole layouts together") for key, name in
             (("T1 demographic", "Do buses close the SC/ST gap?"), ("T2 blind spots", "Do complaints and buses miss the same wards?"))])
    K.labelled_table(rows, "phase7_tests_39.csv", formats=dict(est="dec3", lo="dec3", hi="dec3", p="dec3", holm_p="dec3"))
    K.labelled_table(m, "phase7_modes_39.csv", columns=["mode", "city_known", "group_known", "rho", "rho_label", "fa", "precision"],
                     formats=dict(city_known="dec3", group_known="dec3", rho="dec3", fa="int", precision="dec3"))
    fx_table = D.rename_values(fx.assign(why=fx["why"].fillna("-")), why=D.VERDICT_NAMES)
    K.labelled_table(fx_table, "phase7_fixes_39.csv", columns=["mode", "verdict", "why", "group_diff", "group_lo", "group_hi", "city_known_diff", "fa_change", "precision"],
                     formats=dict(group_diff="dec3", group_lo="dec3", group_hi="dec3", city_known_diff="dec3", fa_change="dec3", precision="dec3"))
    st.markdown("**Does the answer change if an assumption changes?**")
    verdict_cols = ["T1", "T2", "F1_verdict", "F2_verdict", "F3_verdict", "F4_verdict"]
    sv = D.rename_values(sens[sens["placement"] == placement], **{c: D.VERDICT_NAMES for c in verdict_cols}, label={"central (script 39)": "nothing (main setting)"})
    K.labelled_table(sv, "phase7_sensitivity_40.csv", columns=["label"] + verdict_cols + ["c0_rho", "f0_rho", "diff"], formats=dict(c0_rho="dec3", f0_rho="dec3", diff="dec3"))
    K.note("Each row changes one assumption. The results for the four additions never change. The gap result changes in some rows. Two rows only re-test the gap, so the additions are blank there.")
    st.markdown("**Bus coverage by road type**")
    var = st.selectbox("How Chennai bus routes are traced", [v for v in cover[cover["city"] == "Chennai"]["variant"].unique()], index=0, format_func=lambda x: D.CHENNAI_NAMES[x])
    cv = cover[((cover["city"] == "Chennai") & (cover["variant"] == var)) | (cover["city"] == "Bengaluru")]
    cv = D.rename_values(cv, variant=D.CHENNAI_NAMES, group=D.ROAD_NAMES)
    K.labelled_table(cv, "phase7_coverage_41.csv", formats=dict(road_km="dec1", covered_km="dec1", share="dec3", lo="dec3", hi="dec3"))
    K.note("Bengaluru uses the real route shapes. Chennai's feed has stops only, so routes are assumed to take the shortest road between stops.")
    st.markdown("**Which wards get less, in full**")
    full = pd.concat([D.ward_gap_rows(gaps, t) for t in C.FAIR_TRAITS], ignore_index=True)
    full = D.rename_values(full, trait=D.WARD_TYPE_NAMES)
    K.fixed_table(pd.DataFrame({"Ward type": full["trait"], "What was measured": full["measure"], "Wards": full["n_wards"], "Link": full["rho"], "Lowest likely": full["lo"], "Highest likely": full["hi"],
                                "p-value": full["p_boot"], "p-value, corrected": full["holm_p"]}), book.table_label("phase7_gaps_36.csv", ["rho", "lo", "hi", "p_boot", "holm_p", "n_wards"]),
                  "The corrected p-value exists only for the main check.", formats={"Wards": "int", "Link": "dec3", "Lowest likely": "dec3", "Highest likely": "dec3", "p-value": "dec3", "p-value, corrected": "dec3"})
    K.note("Ten wards had no pothole in the city survey, so the survey row uses 188 wards. Bus coverage comes from the published routes, not from tracked buses. Spending is what was planned, not what was paid.")
    st.markdown("**Neighbouring wards are alike**")
    K.labelled_table(D.rename_values(moran, variable=D.NEIGHBOUR_NAMES, kind=D.NEIGHBOUR_KINDS), "phase7_moran_36.csv", formats=dict(I="dec3", p="dec3", n="int", dropped="int"))
    K.note("Above 0 with a small p-value means neighbours are similar. That makes the ranges on this page look a little too narrow.")

st.markdown("## Limits")
st.markdown("- In the charts a pothole counts as known when its map cell is flagged, even if no bus passes it. That favours the buses over complaints.\n"
            "- The census is from 2011, and there is no income data.\n"
            "- The size of the van and the weight given to a complaint are assumed.\n"
            "- In the layout based on the 2022 survey, part of the difference between complaints and buses may come from how that layout was built. Counting only potholes on a bus route, that difference is no longer clear, so it should not be used as a result.")

import common as K
import numpy as np
import pandas as pd
import streamlit as st
from irat import checked_map as M
from irat import config as C
from irat import dash as D
from irat import dashfig as F

K.style()
K.header("Results · Bengaluru · step 2 Map", "City map: potholes the bus cameras have found",
         "This page is not a prediction. It shows what the map says on the day you pick, from the bus drives up to that day. The city is cut into small cells, and cameras on some city buses look for potholes. "
         "The roads and bus timetable are real. The potholes, what the buses see and the photo checks are simulated for one year.")

book = K.book()
cells = K.table("city/map_cells_101_P2.csv")
dates, post = K.posterior()
count = K.potholes()
metrics = K.table("city/seed101_metrics.csv")
methods = K.table("tables/phase4_methods_22.csv")
fair = K.fair_test()
codes = K.checked_year()
days = post.shape[0]
book_year = K.read_manifest()["seed"]
WITH_CHECKS, FIRST = "Map with photo checks, ordinary roads", "First map, good roads"
NAMES = dict(D.MAP_NAMES, map="First map")
lab_post = "Simulated"
lab_mean = book.label("phase4_methods_22.csv", "mean")
year = D.year_shares(post, count)
false_per_km = C.RATE_PAIRS["main"][1]
checked, fooled = K.mixed_map(), K.mixed_map("repeat")
good_rate, worn_rate = K.road_kinds()


def mean_of(method, metric):
    return D.central_metric(methods, method, metric)["mean"]


def same(method, metric):
    return D.fair_metric(fair, method, metric)


K.answer([
    ("The map with photo checks works on ordinary roads, with help.", f"A person checks {D.RERUN_CHECKS} photos a day, and an area is flagged only after a check. With half of the bus roads worn and half of the false alarms coming back, it flags {D.fmt(checked['found_share'], 'pct0')} of the days a cell holds a pothole a bus can see, "
                                                                      f"and {D.fmt(checked['false_share'], 'pct0')} of the days a cell holds none. A rule that only knows how much road a cell has finds {D.fmt(checked['rule_found'], 'pct0')} at the same level of wrong flags. "
                                                                      f"Of the spots it shows, {D.fmt(checked['spot_right'], 'pct0')} hold a pothole.", "Simulated"),
    ("That holds only if photo mistakes do not repeat.", f"The check is assumed to be wrong {D.fmt(D.RERUN_WRONG, 'pct0')} of the time, at random. If one spot in ten always fools the checker, wrong flags rise to {D.fmt(fooled['false_share'], 'pct0')} and the map misses its limit. "
                                                         "Nobody has measured which of the two is true.", "Simulated"),
    ("The first map holds for good roads only.", f"It uses no photo checks and assumes {D.fmt(C.SIM_FA_PER_KM, 'dec2')} false alarms per km, none of them coming back at the same spot. On ordinary roads the camera raised {D.fmt(false_per_km, 'dec1')} per km: {D.fmt(good_rate, 'dec1')} on good ones (from only {K.good_road_alarms()} alarms) and {D.fmt(worn_rate, 'dec1')} on worn ones. "
                                                 f"There the first map does not work: if half of the false alarms come back, it cannot stay within the {D.fmt(C.RATE_BUDGET_MAIN, 'pct0')} false alarm limit.", "Simulated"),
])


@st.fragment
def city_day():
    which = st.radio("Which map", [WITH_CHECKS, FIRST], horizontal=True, key="which_map")
    with_checks = which == WITH_CHECKS
    if with_checks:
        K.note(f"Simulated year {M.SEED}, the first of the 20 years this map was scored on. Half of the bus roads are worn, half of the false alarms come back, and a person checks {D.RERUN_CHECKS} photos a day.")
    else:
        K.note(f"Simulated year {book_year}. Every road is a good road with {D.fmt(C.SIM_FA_PER_KM, 'dec2')} false alarms per km, and nobody checks photos.")
    day = st.slider("Pick a day of the year", 0, days - 1, 120, help="Day 0 is 1 April 2027")
    state = M.day_state(codes, day) if with_checks else D.cell_day_state(post, count, day)
    counts = D.day_counts(state)
    st.markdown(f"**{D.date_for_day(day)}**, day {day}.")

    missed = "a pothole is there, but not flagged"
    if with_checks:
        missed += f". In {D.fmt(state['out_of_sight'].sum(), 'int')} of them no bus can see it"
    K.stats([
        ("Cells flagged", D.fmt(counts["flagged"], "int"), lab_post, "a photo check confirmed a spot" if with_checks else "belief of 0.5 or more"),
        ("Right", D.fmt(counts["hit"], "int"), lab_post, "flagged, and a pothole is there"),
        ("False alarms", D.fmt(counts["false_alarm"], "int"), lab_post, "flagged, but no pothole there"),
        ("Missed", D.fmt(counts["missed"], "int"), lab_post, missed),
    ])

    left, right = st.columns([3, 1])
    with right:
        mode = "Right and wrong flags" if with_checks else st.radio("Colour the cells by", ["Right and wrong flags", "Belief"], key="cell_colour")
        show_wards = st.checkbox("Ward outlines", value=True)
        show_roads = st.checkbox("Main and medium roads", value=False)
    wards_gj = K.geo("geo/wards.geojson") if show_wards else None
    roads_gj = K.geo("geo/roads_main.geojson") if show_roads else None
    layers = F.geojson_layers(wards_gj, roads_gj)
    view = K.bengaluru_view(900, 560)
    with left:
        if mode == "Belief":
            K.plot(F.cell_map(cells, state["posterior"], view, "Belief", layers=layers), key="city_post")
            K.ramp_legend("sequential", "0", "1", "belief that the cell holds a pothole")
        else:
            K.plot(F.flag_map(cells, state, view, layers=layers, legend=False), key="city_flags")
            K.map_legend([(D.ACCENT, "right: flagged, and a pothole is there"), (D.AMBER, "false alarm"), (D.INK, "missed"), ("#D6D3D1", "no pothole, no flag")])
    K.note("Right means that the cell holds a pothole. It need not be the one the camera saw.")

    st.markdown("## Over the year")
    flags, there = M.unpack(codes)[:2] if with_checks else (post >= 0.5, count > 0)
    series = pd.DataFrame(dict(day=np.arange(days), flagged=flags.sum(axis=1), false_alarms=(flags & ~there).sum(axis=1)))
    K.plot(F.lines(series, "day", ["flagged", "false_alarms"], ["Cells flagged", "False alarms"], [D.ACCENT, D.AMBER], height=300), key="city_year")
    K.caption("Days since 1 April 2027. The map starts empty, so the first weeks show it filling up. From June the monsoon adds more potholes, which is assumed. Label: " + D.chip_html(lab_post))


city_day()

st.markdown("## The first map, on good roads")
K.answer([
    ("A flag is usually right.", f"Over the year, {D.fmt(year['right'], 'pct0')} of flagged cells really held a pothole. Potholes are common on these routes, though: "
                                 f"flagging every cell would be right {D.fmt(year['with_pothole'], 'pct0')} of the time.", lab_post),
    ("But it misses a lot.", f"On an average day, {D.fmt(year['missed'], 'pct0')} of the cells holding a pothole are not flagged.", lab_post),
    ("Its clearest gain is finding potholes without more false alarms.", f"Set to raise about the same number of false alarms, the first map never finds {D.fmt(same('map', 'detect_route_never'), 'pct0')} of the potholes on bus routes. "
                                                                         f"The minor project's method never finds {D.fmt(same('B1', 'detect_route_never'), 'pct0')}.", "Simulated"),
    ("A simple rule does about as well.", f"It flags a cell when enough of the last 3 days' passes saw a pothole. It finds as many potholes and leaves fewer repaired cells flagged: {D.fmt(same('share_fine', 'repair_never'), 'pct0')} never cleared, against {D.fmt(same('map', 'repair_never'), 'pct0')} for the first map. "
                                          f"But of the potholes a bus can see, it leaves more pothole days without a flag, {D.fmt(same('share_fine', 'unflagged_share'), 'pct0')} against {D.fmt(same('map', 'unflagged_share'), 'pct0')}, and its flags switch on and off about twice as often.", "Simulated"),
], "The first map in short")

st.markdown("**The first map against the old method**")
order = ["map", "B1", "B2", "flag_all"]
share = pd.DataFrame([dict(method=NAMES[m], missed=mean_of(m, "detect_route_never"), stuck=mean_of(m, "repair_never")) for m in order])
K.plot(F.grouped_bars(share, "method", ["missed", "stuck"], ["Potholes never flagged", "Repaired cells never cleared"], [D.INK, D.AMBER], height=320, percent=True), key="map_methods")
K.caption("Average of 20 simulated years. Lower is better for both bars. Label: " + D.chip_html(lab_mean))
K.note("Never flagged means not flagged on any day before the repair, so it is far lower than the share missed on one average day. Only potholes on roads a bus passes are counted. The Fairness page counts every pothole in the city, so smaller shares are found there.")
K.note("The methods in this chart are not at the same false alarm level: here the minor method still raises about "
       f"{mean_of('B1', 'fa_cell_days') / mean_of('map', 'fa_cell_days'):.0f} times as many as the first map. In this first test the first map wins up to about 1 false detection per km of road, and from 2 per km the result is mixed.")
K.note("A second test, on 20 other simulated years, set them to about the same level. The first map still wins against the minor method, but not clearly against a simple rule. "
       "Once a fifth of the cells are rough road with many false detections, the result against the minor method is mixed.")

with K.details("Details: every method at about the same false alarm level"):
    K.fair_table(NAMES["map"])

with K.details("Details: exact numbers"):
    table = pd.DataFrame([{"Method": NAMES[m], "False alarm cell-days": mean_of(m, "fa_cell_days"), "Flagged cell-days": mean_of(m, "flagged_cell_days"),
                           "Potholes never flagged (%)": 100 * mean_of(m, "detect_route_never"), "Repaired cells never cleared (%)": 100 * mean_of(m, "repair_never")} for m in order])
    K.fixed_table(table, book.table_label("phase4_methods_22.csv", ["mean"]), "Average of 20 simulated years. One cell-day is one cell flagged for one day. Potholes counted are those a bus can see.",
                  formats={"False alarm cell-days": "int", "Flagged cell-days": "int", "Potholes never flagged (%)": "dec1", "Repaired cells never cleared (%)": "dec1"})
    row = metrics[metrics["method"] == "map"].iloc[0]
    K.stats([
        ("False alarm cell-days, year shown", D.fmt(row["fa_cell_days"], "int"), book.label("seed101_metrics.csv", "fa_cell_days"), "simulated year 101"),
        ("Flagged cell-days, year shown", D.fmt(row["flagged_cell_days"], "int"), book.label("seed101_metrics.csv", "flagged_cell_days"), "simulated year 101"),
        ("Potholes never flagged, year shown", D.fmt(row["detect_route_never"], "pct"), book.label("seed101_metrics.csv", "detect_route_never"), "of those a bus can see"),
        ("Repairs never cleared, year shown", D.fmt(row["repair_never"], "pct"), book.label("seed101_metrics.csv", "repair_never"), "of flagged cells that were fully repaired"),
    ])
    exact = int(cells["flagged_days"].sum())
    K.note(f"The first map is shown for one simulated year, picked because it is the first test year. Its beliefs are saved to four decimals, so daily counts differ from the exact run by "
           f"{D.fmt(abs(int((post >= 0.5).sum()) - exact), 'int')} of {D.fmt(exact, 'int')} flagged cell-days.")

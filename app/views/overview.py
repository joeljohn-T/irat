import common as K
import streamlit as st
from irat import config as C
from irat import dash as D

K.style()
K.header("IRAT", "Intelligent road quality assessment",
         "Software that finds potholes in road video, keeps a city map of them, predicts where complaints will come next, plans the repairs, and checks whether any ward is left out. "
         "Bengaluru is the main city. Chicago is used only to train the prediction.")

book = K.book()
grid = K.table("tables/phase6_grid_33.csv")
fair = K.fair_test()
modes = D.rerun_main(K.result(D.RERUN_FILES["city"]))
wards = K.table("tables/phase5_metrics_30.csv").set_index("model")


def same(method):
    return D.fair_metric(fair, method, "detect_route_never")


def known(mode):
    return D.share_span(modes, mode, "known")


checks = K.claim_checks()
if checks:
    seen = [f["seen"] for f in checks["fairness"].values()]
    fairness_line = (f"Bus cameras, with a person checking {D.RERUN_CHECKS} photos a day, can really see {D.share_span(modes, 'F0', 'known_strict')} of potholes before they are repaired. Complaints alone reveal {known('C0')}. "
                     f"Buses drive on roads with only about {K.claim_span([s['on_route'] for s in seen])} of the potholes.")
else:
    fairness_line = f"Bus cameras flag the area around {known('F0')} of potholes before they are repaired. Complaints alone reveal {known('C0')}."
catch, false_per_km = C.RATE_PAIRS["main"]
checked = K.ordinary_map()
central = grid[grid["central"]].set_index("scheduler")

K.answer([
    ("Detect.", f"On ordinary roads one drive past finds {D.fmt(catch, 'pct0')} of the clear potholes and raises {D.fmt(false_per_km, 'dec1')} false alarms per km. "
                f"In clips of the worst minute of each drive it finds {D.fmt(C.SIM_DETECT_PER_PASS, 'pct0')}.", "Measured"),
    ("Map.", f"On good roads, with both set to raise about the same number of false alarms, the new map never finds {D.fmt(same('map'), 'pct0')} of the potholes on bus routes and the minor project's method never finds {D.fmt(same('B1'), 'pct0')}. "
             "A simple rule that counts recent passes does about as well as the new map. "
             f"Ordinary roads give about {false_per_km / C.SIM_FA_PER_KM:.0f} times as many false alarms. If half of them come back at the same spot, the map needs a person to check {D.RERUN_CHECKS} photos a day. "
             f"It then flags a cell on {D.fmt(checked['found_share'], 'pct0')} of the days it holds a pothole and on {D.fmt(checked['false_share'], 'pct0')} of the days it does not.", "Simulated"),
    ("Predict.", f"A model trained on Chicago ranks Bengaluru wards better than last month's complaints ({D.fmt(wards.loc['Chicago', 'spearman'], 'dec2')} against "
                 f"{D.fmt(wards.loc['B0', 'spearman'], 'dec2')}, where 1 is perfect), but no better than a 12-month average ({D.fmt(wards.loc['B1_mean12', 'spearman'], 'dec2')}).",
     book.label("phase5_metrics_30.csv", "spearman")),
    ("Decide.", f"On the same budget, the solver repairs {D.fmt(central.loc['OR-Tools CP-SAT', 'repaired'], 'int')} potholes and a simple ranked list repairs "
                f"{D.fmt(central.loc['ranked list', 'repaired'], 'int')}.", book.label("phase6_grid_33.csv", "repaired")),
    ("Fairness.", fairness_line, "Simulated"),
], "The five parts, one line each")

st.markdown("## How it works")
st.markdown(
    "| Step | What happens | Page |\n|---|---|---|\n"
    "| 1 Detect | A model finds potholes in road video. Tracking makes sure each one is counted once. | Watch it find potholes |\n"
    "| 2 Map | The city is cut into small cells. Each cell has a belief from 0 to 1 that it holds a pothole. Seeing one raises it. Driving past and seeing nothing lowers it. | City map |\n"
    "| 3 Predict | A model guesses which wards will get more complaints next month. | Predict |\n"
    "| 4 Decide | Potholes are ranked, then a solver picks repairs that fit the money and the crews. | Decide |\n"
    "| 5&nbsp;Fairness | Each way of finding potholes is checked ward by ward, to see who gets missed. | Fairness |")

st.markdown("## Two things on this site, kept apart")
K.note("Demo pages: real roads in Bangladesh. One shows potholes being found on video, checked against potholes marked by eye. The other runs every step from video to repair list on 13 drives. "
       "They show that the steps work, not how accurate they are. "
       "Results pages: saved study results for Bengaluru, mostly from a simulated year on the real road and bus network. The Bangladesh drives are never placed on Bengaluru.")

st.markdown("## What is new since the minor project")
K.note("The Minor vs major page runs both methods on the same roads and the same days, side by side, and lists what changed in every part, including what did not get better.")

with K.details("Details: what the labels mean"):
    st.markdown(D.legend_html(), unsafe_allow_html=True)
    K.caption("Number columns behind these pages, by label.")
    K.stats([(k, D.fmt(v, "int"), k, "columns") for k, v in D.label_counts(book).items()])

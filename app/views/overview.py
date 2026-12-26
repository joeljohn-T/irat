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
modes = D.rerun_main(K.saved(D.RERUN_FILES["city"]))
wards = K.table("tables/phase5_metrics_30.csv").set_index("model")


def same(method):
    return D.fair_metric(fair, method, "detect_route_never")


def known(mode):
    return D.share_span(modes, mode, "known")


checks = K.claim_checks()
if checks:
    seen = [f["seen"] for f in checks["fairness"].values()]
    fairness_line = (f"Before repair, complaints reveal {known('C0')} of potholes. Bus cameras, with a person checking {D.RERUN_CHECKS} photos a day, confirm {D.share_span(modes, 'F0', 'known_spot')} at their own spot. "
                     f"Buses drive on roads with only about {K.claim_span([s['on_route'] for s in seen])} of the potholes.")
else:
    fairness_line = f"Before repair, complaints reveal {known('C0')} of potholes and bus cameras confirm {D.share_span(modes, 'F0', 'known_spot')} at their own spot."
catch = C.RATE_PAIRS["main"][0]
by_chance = K.chance("script 59, setting 1")
good_rate, worn_rate = K.road_kinds()
checked, fooled = K.mixed_map(), K.mixed_map("repeat")
rule = K.saved("phase9_65_claim_limits/decide_simple_rule_65.csv")
picked = K.page_facts()["repairs"]["picked"]["OR-Tools CP-SAT"]
central = grid[grid["central"]].set_index("scheduler")

K.answer([
    ("Detect.", f"On ordinary roads one drive past finds {D.fmt(catch, 'pct0')} of the clear potholes. Boxes at random moments would match {D.fmt(by_chance['chance_rate'], 'pct0')}. "
                f"It raises {D.fmt(good_rate, 'dec1')} false alarms per km on good roads and {D.fmt(worn_rate, 'dec1')} on worn ones. "
                f"In clips of the worst minute of each drive it finds {D.fmt(C.SIM_DETECT_PER_PASS, 'pct0')}.", "Measured"),
    ("Map.", f"On good roads, at about the same number of false alarms, the new map never finds {D.fmt(same('map'), 'pct0')} of the potholes on bus routes and the minor project's method {D.fmt(same('B1'), 'pct0')}. "
             "A simple rule that counts recent passes does about as well as the new map. "
             f"With half of the roads worn, it needs a person to check {D.RERUN_CHECKS} photos a day. It then flags {D.fmt(checked['found_share'], 'pct0')} of the days a cell holds a pothole and {D.fmt(checked['false_share'], 'pct0')} of the days it does not. "
             f"A rule that only knows road length finds {D.fmt(checked['rule_found'], 'pct0')}. "
             f"If one spot in ten always fools the checker, the {D.fmt(checked['false_share'], 'pct0')} becomes {D.fmt(fooled['false_share'], 'pct0')} and the map fails its limit.", "Simulated"),
    ("Predict.", f"A model trained on Chicago ranks Bengaluru wards better than last month's complaints ({D.fmt(wards.loc['Chicago', 'spearman'], 'dec2')} against "
                 f"{D.fmt(wards.loc['B0', 'spearman'], 'dec2')}, where 1 is perfect), but no better than a 12-month average ({D.fmt(wards.loc['B1_mean12', 'spearman'], 'dec2')}).",
     book.label("phase5_metrics_30.csv", "spearman")),
    ("Decide.", f"On the same budget, a plan that counts the cost repairs {D.fmt(central.loc['OR-Tools CP-SAT', 'repaired'], 'int')} potholes and a ranked list repairs {D.fmt(central.loc['ranked list', 'repaired'], 'int')}. "
                f"A simple cost rule scores within {100 * rule['short_of_cpsat'].max():.2f}% of the solver. The city had already marked {D.fmt(picked['done'] / picked['repairs'], 'pct0')} of the picked potholes as done.", book.label("phase6_grid_33.csv", "repaired")),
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

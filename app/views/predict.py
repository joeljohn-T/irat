import common as K
import streamlit as st
from irat import dash as D
from irat import dashfig as F

K.style()
K.header("Results · step 3 Predict", "Predict: which wards will get more complaints next month",
         "This page looks ahead: it guesses next month's complaints. Bengaluru has only a few years of complaint data, so the model learns from Chicago's long record. It is then tested on real Bengaluru complaints from 2023 and 2024, without any training on Bengaluru.")

book = K.book()
s30 = K.jtable("tables/phase5_summary_30.json")
s29 = K.jtable("tables/phase5_summary_29.json")
m29 = K.table("tables/phase5_metrics_29.csv")
m30 = K.table("tables/phase5_metrics_30.csv")
d30 = K.table("tables/phase5_differences_30.csv")
pred = K.table("tables/phase5_transfer_predictions_30.csv.gz")
by_model = m30.set_index("model")
chicago = m29.set_index("model")
limits = "phase9_65_claim_limits"
history = K.saved(f"{limits}/transfer_scores_65.csv").set_index("model")["spearman"]
season = K.saved(f"{limits}/predict_scores_65.csv").set_index("model")
held_back = K.saved("phase9_66_clean_test/scores_66.csv").set_index("method")
lab30 = book.label("phase5_metrics_30.csv", "spearman")
lab29 = book.label("phase5_metrics_29.csv", "ap")


by_ward = pred.groupby("ward_no").agg(actual=("y_count", "sum"), chicago=("Chicago_count", "sum"), bengaluru=("Bengaluru_count", "sum")).reset_index()
WARD_SERIES = {"chicago": "Predicted, trained on Chicago", "bengaluru": "Predicted, trained on Bengaluru", "actual": "What really happened"}


def rank(model):
    return D.fmt(by_model.loc[model, "spearman"], "dec2")


K.answer([
    ("The Chicago model beats last month's count.", f"It ranks the Bengaluru wards better than just using last month's complaints: {rank('Chicago')} against {rank('B0')}. A perfect ranking is 1, a random one is 0.", lab30),
    ("But not simple history.", f"Each ward's own 12-month average scores {rank('B1_mean12')}, and an average that counts recent months more scores {D.fmt(history['ward average, 6-month half-life'], 'dec2')}. On the yes/no score the average is ahead, {D.fmt(by_model.loc['B1_mean12', 'ap'], 'dec2')} against {D.fmt(by_model.loc['Chicago', 'ap'], 'dec2')}.", lab30),
    ("The road graph did not help.", f"In Chicago, the graph model scores {D.fmt(chicago.loc['G', 'ap'], 'dec2')} and ordinary boosted trees score {D.fmt(chicago.loc['B3', 'ap'], 'dec2')} on the yes/no score.", lab29),
    ("Trust its order, not its numbers.", f"It predicts about {by_ward['chicago'].sum() / by_ward['actual'].sum():.0f} times too many complaints, because it learned from a city with far more reports.", lab30),
    ("It predicts complaints, not potholes.", "Places where people complain less will look better than they are.", lab30),
])

st.markdown("## How well each method ranks the Bengaluru wards")
metric = st.radio("Score", list(D.SCORE_NAMES), horizontal=True, format_func=lambda x: D.SCORE_NAMES[x])
meaning = {
    "spearman": "How close the predicted order of wards is to the real order. 1 is perfect, 0 is random.",
    "top_share": "How many of next month's complaints fall in the 20 wards the method ranks highest.",
    "ap": "How well the method tells wards that will get a complaint from wards that will not. 1 is perfect.",
}
shown = D.rename_values(m30, model=D.WARD_MODEL_NAMES)
K.plot(F.bars(shown, "model", metric, title=None, error_lo=f"{metric}_low", error_hi=f"{metric}_high", height=340), key="bengaluru_metric")
K.caption(meaning[metric] + " The thin lines show the likely range. Label: " + D.chip_html(book.label("phase5_metrics_30.csv", metric)))

st.markdown("## Predicted complaints, ward by ward")
what = st.radio("Show", list(WARD_SERIES), horizontal=True, format_func=lambda x: WARD_SERIES[x])
view = K.bengaluru_view(900, 520)
by_ward["place"] = D.place_share(by_ward[what])
hover = [f"Ward {w}<br>{v:,.0f} complaints" for w, v in zip(by_ward["ward_no"], by_ward[what])]
K.plot(F.ward_map(K.geo("geo/wards.geojson"), by_ward, "place", view, "Order", vmin=0, vmax=1, hover=hover), key="predict_map")
K.ramp_legend("sequential", "fewest", "most", "wards in order of complaints, 2023 and 2024 together")
K.caption("Colour shows each ward's place in the order, so the three maps can be compared. Hover to see the count. Label: " + D.chip_html(book.label("phase5_transfer_predictions_30.csv.gz", "y_count")))
K.note(f"Use the order, not the numbers. The Chicago model predicts {D.fmt(by_ward['chicago'].sum(), 'int')} complaints in total and there were {D.fmt(by_ward['actual'].sum(), 'int')}, "
       "because Chicago gets far more reports.")

st.markdown("## The test in Chicago")
K.plot(F.bars(D.rename_values(m29, model=D.CHICAGO_MODEL_NAMES), "model", "ap", title=None, error_lo="ap_low", error_hi="ap_high", height=340), key="chicago_ap")
K.caption("Yes/no score: will this small area get a pothole report next month? Test years 2022 to 2024. 1 is perfect. Label: " + D.chip_html(lab29))
K.note("The four trained models beat the three simple rules in this chart, but they are level with each other. A better simple rule matches them. It counts recent months more and adds the usual season, and scores "
       f"{D.fmt(season.loc['seasonal rule, 18 months', 'ap'], 'dec2')}, against {D.fmt(season.loc['B3', 'ap'], 'dec2')} for the boosted trees. So past reports and the season carry nearly all of the signal.")
K.note("A last test used January 2025 to November 2026, months no model had been scored on. Ranking areas inside one month, "
       f"the boosted trees above score {D.fmt(held_back.loc['old', 'ap_inside_month'])}, just below the seasonal rule at {D.fmt(held_back.loc['R', 'ap_inside_month'])}. "
       f"New boosted trees that are given the rule as an input score {D.fmt(held_back.loc['M', 'ap_inside_month'])}, a very small gain. Label: " + D.chip_html("Measured"))

with K.details("Details: all scores and differences"):
    K.note(D.CHICAGO_NOTICE)
    K.note(f"Bengaluru: {D.fmt(s30['rows'], 'int')} ward-months and {D.fmt(s30['complaints'], 'int')} complaints. Chicago: {D.fmt(s29['rows'], 'int')} cell-months.")
    K.labelled_table(shown, "phase5_metrics_30.csv", formats={c: "dec3" for c in m30.columns if c != "model"})
    pick = st.selectbox("Differences for the model", ["Chicago", "Bengaluru"], format_func=lambda x: D.WARD_MODEL_NAMES[x])
    sub = D.rename_values(d30[d30["model"] == pick], model=D.WARD_MODEL_NAMES, versus=D.WARD_MODEL_NAMES, metric=D.SCORE_NAMES)
    K.labelled_table(sub, "phase5_differences_30.csv", formats=dict(difference="dec3", low="dec3", high="dec3"))
    K.note("Above 0 means the chosen model is better. If the range from lowest to highest likely includes 0, the difference may be chance.")
    K.labelled_table(D.rename_values(m29, model=D.CHICAGO_MODEL_NAMES), "phase5_metrics_29.csv",
                     columns=["model", "ap", "ap_low", "ap_high", "top_share", "roc_auc", "mae", "precision", "recall"],
                     formats=dict(ap="dec3", ap_low="dec3", ap_high="dec3", top_share="dec3", roc_auc="dec3", mae="dec3", precision="dec3", recall="dec3"))
    K.note("The table above is Chicago. Its top group is the 10% of areas ranked highest.")

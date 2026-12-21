import common as K
import numpy as np
import pandas as pd
import streamlit as st
from irat import dash as D
from irat import dashfig as F

K.style()
K.header("Tier 3 · Predict", "Predict: complaints per ward and month",
         "The Chicago model is trained on Chicago 311 pothole reports and scored on real Bengaluru ward complaints for 2023 and 2024 without retraining; the Bengaluru model is shown for comparison. "
         "These are scores of real predictions against real complaints, so they carry the Measured label.")

book = K.book()
s29 = K.jtable("tables/phase5_summary_29.json")
s30 = K.jtable("tables/phase5_summary_30.json")
m29 = K.table("tables/phase5_metrics_29.csv")
m30 = K.table("tables/phase5_metrics_30.csv")
d30 = K.table("tables/phase5_differences_30.csv")
pred = K.table("tables/phase5_transfer_predictions_30.csv.gz")

st.markdown("## Chicago test months")
K.verdict(s29["verdicts"]["prediction"] + "; " + s29["verdicts"]["graph"], "Measured", f"best model {s29['verdicts']['best_model']}, {D.fmt(s29['rows'], 'int')} cell-month rows")
fig = F.bars(m29, "model", "ap", title="Average precision, with 95% intervals", error_lo="ap_low", error_hi="ap_high", height=340)
K.plot(fig, key="chicago_ap")
K.caption("Label: " + D.chip_html(book.label("phase5_metrics_29.csv", "ap")))
K.labelled_table(m29, "phase5_metrics_29.csv", columns=["model", "ap", "ap_low", "ap_high", "top_share", "roc_auc", "mae", "precision", "recall"],
                 formats=dict(ap="dec3", ap_low="dec3", ap_high="dec3", top_share="dec3", roc_auc="dec3", mae="dec3", precision="dec3", recall="dec3"))

st.markdown("## Bengaluru wards, 2023 to 2024")
K.verdict(s30["verdict"][0].upper() + s30["verdict"][1:], "Measured", f"{D.fmt(s30['rows'], 'int')} ward-months, {D.fmt(s30['complaints'], 'int')} complaints")
K.note("Against last month's count (B1_same_month) the Chicago model is better on all three metrics. Against each ward's 12-month mean (B1_mean12) it ties on Spearman and top share and is lower on average precision.")
metric = st.radio("Metric", ["spearman", "top_share", "ap"], horizontal=True, format_func=lambda x: {"spearman": "Spearman correlation", "top_share": "Share of complaints in the predicted top 10%", "ap": "Average precision"}[x])
fig = F.bars(m30, "model", metric, title=None, error_lo=f"{metric}_low", error_hi=f"{metric}_high", height=320)
K.plot(fig, key="bengaluru_metric")
K.caption("Label: " + D.chip_html(book.label("phase5_metrics_30.csv", metric)))
K.labelled_table(m30, "phase5_metrics_30.csv", formats={c: "dec3" for c in m30.columns if c != "model"})

st.markdown("## Differences between models")
pick = st.selectbox("Model", ["Chicago", "Bengaluru"])
sub = d30[d30["model"] == pick]
K.labelled_table(sub, "phase5_differences_30.csv", formats=dict(difference="dec3", low="dec3", high="dec3"))
K.note("A difference whose interval excludes zero is a real gap on these months. B0, B1_same_month and B1_mean12 are the three simple rules the models are compared with.")

st.markdown("## Ward map")
by_ward = pred.groupby("ward_no").agg(actual=("y_count", "sum"), chicago=("Chicago_count", "sum"), bengaluru=("Bengaluru_count", "sum"), months=("target_month", "nunique")).reset_index()
what = st.radio("Show", ["actual", "chicago", "bengaluru"], horizontal=True, format_func=lambda x: {"actual": "Complaints 2023 to 2024", "chicago": "Chicago model, predicted count", "bengaluru": "Bengaluru model, predicted count"}[x])
view = K.bengaluru_view(900, 520)
hover = [f"Ward {w}<br>{what}: {v:,.1f}" for w, v in zip(by_ward["ward_no"], by_ward[what])]
fig = F.ward_map(K.geo("geo/wards.geojson"), by_ward, what, view, "Count over 24 months", vmin=0, vmax=float(np.nanpercentile(by_ward[["actual", "chicago", "bengaluru"]].to_numpy(), 98)), hover=hover)
K.plot(fig, key="predict_map")
K.ramp_legend("sequential", "0", "98th percentile and above", "complaints in 24 months")
K.caption("Label: " + D.chip_html(book.label("phase5_transfer_predictions_30.csv.gz", "y_count")) + " All three maps use one colour scale.")

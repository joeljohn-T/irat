import common as K
import numpy as np
import pandas as pd
import streamlit as st
from irat import dash as D
from irat import dashfig as F

K.style()
K.header("Tier 4 · Decide", "Decide: ranking potholes and scheduling repairs",
         "Five ways of ranking the same 8,422 Bengaluru potholes, then three ways of choosing which to repair under a budget and a crew limit. "
         "The potholes, repair classes, road types and costs are real Fix My Street records. Confidence is drawn from real detection scores and budgets and crews are assumed, so the results carry the Simulated label.")

book = K.book()
s32 = K.jtable("tables/phase6_summary_32.json")
s33 = K.jtable("tables/phase6_summary_33.json")
comp = K.table("tables/phase6_comparison_32.csv")
bands = K.table("tables/phase6_bands_32.csv")
grid = K.table("tables/phase6_grid_33.csv")
solver = K.table("tables/phase6_solver_33.csv")
seeds = K.table("tables/phase6_seeds_33.csv")
selected = K.table("tables/phase6_selected_33.csv.gz")
zones = K.table("tables/phase6_zone_share_33.csv")
sens = K.table("tables/phase6_schedule_summary_34.csv")

st.markdown("## Rankings")
K.note("Crisp AHP weights severity, traffic and confidence 0.571, 0.286 and 0.143. The other methods are compared with its list.")
K.labelled_table(comp, "phase6_comparison_32.csv", formats=dict(overlap_top10="dec3", overlap_low="dec3", overlap_high="dec3", tau_b="dec3", tau_low="dec3", tau_high="dec3", compared_on="int"))
fig = F.stacked_bars(bands, "method", ["high", "medium", "low"], ["High", "Medium", "Low"], [D.INK, D.ACCENT, "#99F6E4"], title="Potholes in each priority band", height=300)
K.plot(fig, key="bands")
K.caption("Label: " + D.chip_html(book.label("phase6_bands_32.csv", "high")))

st.markdown("## Repair schedules")
budgets, crews = D.grid_options(grid)
left, right = st.columns(2)
with left:
    budget = st.select_slider("Budget share of the total repair cost", options=budgets, value=0.25, format_func=lambda x: f"{int(round(100 * x))}%")
with right:
    crew = st.select_slider("Repairs the crews can do", options=crews, value=2000, format_func=lambda x: f"{x:,}")
rows = grid[(np.isclose(grid["budget_share"], budget)) & (grid["crew"] == crew)].reset_index(drop=True)
is_central = bool(rows["central"].any())
K.note("The sliders snap to the 3 by 3 grid computed in Phase 6. There are no in-between values." + (" This is the central setting." if is_central else ""))
cols = ["scheduler", "repaired", "deep_repaired", "total_score", "spent", "mean_severity", "wards_with_repair", "binding"]
K.stats([(r["scheduler"], f"{D.fmt(r['total_score'], 'dec1')} score", book.label("phase6_grid_33.csv", "total_score"),
          f"{D.fmt(r['repaired'], 'int')} repaired, {D.fmt(r['deep_repaired'], 'int')} deep, limited by {r['binding']}") for _, r in rows.iterrows()])
fig = F.grouped_bars(rows, "scheduler", ["repaired", "deep_repaired"], ["Repaired", "Deep repairs"], [D.ACCENT, D.INK], title="Repairs by scheduler", height=320)
K.plot(fig, key="sched_bars")
K.caption("Label: " + D.chip_html(book.label("phase6_grid_33.csv", "repaired")))
K.labelled_table(rows, "phase6_grid_33.csv", columns=cols, formats=dict(repaired="int", deep_repaired="int", total_score="dec1", spent="int", mean_severity="dec3", wards_with_repair="int"))
srow = solver[(np.isclose(solver["budget_share"], budget)) & (solver["crew"] == crew)]
K.labelled_table(srow, "phase6_solver_33.csv", formats=dict(gap="dec3", seconds="dec1"))

st.markdown("## Is the solver worth it?")
verdicts = s33["verdicts_over_20_draws"]
lo, hi = s33["gain_range_over_draws"]
K.verdict(f"{s33['verdict']}: CP-SAT scores {D.fmt(100 * s33['gain_cpsat_vs_ranked'], 'dec1')}% above the ranked list and {D.fmt(100 * s33['gain_cpsat_vs_greedy'], 'dec1')}% above greedy",
          "Simulated", f"over 20 cost draws the gain over the ranked list runs from {D.fmt(100 * lo, 'dec1')}% to {D.fmt(100 * hi, 'dec1')}%; verdicts: " + ", ".join(f"{k} {v}" for k, v in verdicts.items()))
K.labelled_table(sens, "phase6_schedule_summary_34.csv", formats=dict(gain_over_ranked="dec3", solver_gap="dec3"))
K.note("Each row changes one assumption of the central setting. The verdict column says whether CP-SAT still beats the ranked list.")

st.markdown("## Where the repairs go")
names = {"ranked list": "ranked_list", "greedy per rupee": "greedy_per_rupee", "OR-Tools CP-SAT": "OR_Tools_CP_SAT"}
which = st.radio("Schedule (central setting)", list(names), horizontal=True, index=2)
counts = D.ward_repair_counts(selected, names[which]).reset_index(name="repaired")
allw = pd.DataFrame(dict(ward_no=sorted(set(K.table("tables/phase7_wards_35.csv")["ward_no"]))))
counts = allw.merge(counts, on="ward_no", how="left").fillna({"repaired": 0})
view = K.bengaluru_view(900, 520)
hover = [f"Ward {w}<br>{int(v)} repaired" for w, v in zip(counts["ward_no"], counts["repaired"])]
fig = F.ward_map(K.geo("geo/wards.geojson"), counts, "repaired", view, "Repaired", vmin=0, vmax=float(counts["repaired"].max()), hover=hover)
K.plot(fig, key="repair_map")
K.ramp_legend("sequential", "0", D.fmt(counts["repaired"].max(), "int"), "potholes repaired in the ward")
K.caption("Label: " + D.chip_html(book.label("phase6_selected_33.csv.gz", names[which])))
z = zones[zones["scheduler"] == which]
fig = F.bars(z.sort_values("share_repaired", ascending=False), "zone", "share_repaired", title="Share of each zone's potholes repaired", height=320)
K.plot(fig, key="zone_share")
K.caption("Label: " + D.chip_html(book.label("phase6_zone_share_33.csv", "share_repaired")))

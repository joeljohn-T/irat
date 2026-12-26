import common as K
import numpy as np
import pandas as pd
import streamlit as st
from irat import dash as D
from irat import dashfig as F

K.style()
K.header("Results · Bengaluru · step 4 Decide", "Decide: which potholes to repair with limited money",
         "The city logged thousands of potholes in 2022, with repair type and cost. This page ranks them, then compares three ways of choosing repairs under a budget and a crew limit. "
         "The potholes and costs are real. The budgets, the crews and how sure the detector is about each pothole are assumed or simulated.")

book = K.book()
s33 = K.jtable("tables/phase6_summary_33.json")
comp = D.rename_values(K.table("tables/phase6_comparison_32.csv"), method=D.RANKING_NAMES)
bands = K.table("tables/phase6_bands_32.csv")
grid = K.table("tables/phase6_grid_33.csv")
solver = K.table("tables/phase6_solver_33.csv")
selected = K.table("tables/phase6_selected_33.csv.gz")
zones = K.table("tables/phase6_zone_share_33.csv")
sens = K.table("tables/phase6_schedule_summary_34.csv")
lab_score = book.label("phase6_grid_33.csv", "total_score")
lab_comp = book.label("phase6_comparison_32.csv", "overlap_top10")
central = grid[grid["central"]].set_index("scheduler")
ranked, best = central.loc["ranked list"], central.loc["OR-Tools CP-SAT"]
same = [m for m in comp.loc[comp["verdict"] == "SAME LIST", "method"]]
harm = comp[comp["verdict"] == "DIFFERENT LIST"].iloc[0]
lo, hi = s33["gain_range_over_draws"]
checks = K.claim_checks()
plan = checks["repair_plan"] if checks else None
rule = K.saved("phase9_65_claim_limits/decide_simple_rule_65.csv")
picked = K.page_facts()["repairs"]["picked"]["OR-Tools CP-SAT"]

K.answer([
    ("Counting the cost gets more from the same money.", f"With a budget for a quarter of the total repair cost and crews for {D.fmt(best['crew'], 'int')} repairs, the solver repairs {D.fmt(best['repaired'], 'int')} potholes. "
                                                  f"Going down a ranked list repairs {D.fmt(ranked['repaired'], 'int')}.", lab_score),
    ("Its total priority score is higher too,", f"by {D.fmt(s33['gain_cpsat_vs_ranked'], 'pct0')}. Across 20 repeats the gain was {D.fmt(lo, 'pct')} to {D.fmt(hi, 'pct')}."
                                                  + (f" It stays at {D.fmt(plan['central']['cheapest_first'], 'pct0')} when equal scores are repaired cheapest first." if plan else ""), lab_score),
    ("A simple rule does nearly as well as the solver.", f"It takes a fixed amount off each score for every rupee of cost, then goes down the list. Its total is at most {100 * rule['short_of_cpsat'].max():.2f}% below the solver's. The gain comes from counting the cost, not from the solver.", lab_score),
    ("The ranking method matters less.", f"{' and '.join(same)} pick almost the same top 10% as the basic method (AHP). A score based on crash records picks a different list: only {D.fmt(harm['overlap_top10'], 'pct0')} in common.", lab_comp),
])

if plan:
    K.note(f"This is a test on the 2022 list, not today's repairs. The city had already marked {D.fmt(plan['already_done'], 'int')} of these {D.fmt(plan['potholes'], 'int')} potholes as done, and {D.fmt(picked['done'], 'int')} of the {D.fmt(picked['repairs'], 'int')} the solver picks here ({D.fmt(picked['done'] / picked['repairs'], 'pct0')}). On a list of open potholes only, the gain would be different.")
else:
    K.need_checks()
st.markdown("## Try a budget and a crew limit")
budgets, crews = D.grid_options(grid)
left, right = st.columns(2)
with left:
    budget = st.select_slider("Budget, as a share of the cost of repairing everything", options=budgets, value=0.25, format_func=lambda x: f"{int(round(100 * x))}%")
with right:
    crew = st.select_slider("Repairs the crews can do", options=crews, value=2000, format_func=lambda x: f"{x:,}")
raw = grid[(np.isclose(grid["budget_share"], budget)) & (grid["crew"] == crew)].reset_index(drop=True)
rows = D.rename_values(raw, scheduler=D.SCHEDULER_NAMES)
limit = {"budget": "stopped by the budget", "crew": "stopped by the crew limit", "crew+budget": "stopped by both limits"}
K.stats([(r["scheduler"], f"{D.fmt(r['repaired'], 'int')} repaired", lab_score,
          f"score {D.fmt(r['total_score'], 'int')}, {D.fmt(r['deep_repaired'], 'int')} deep repairs, {limit.get(r['binding'], r['binding'])}") for _, r in rows.iterrows()])
now = raw.set_index("scheduler")["total_score"]
gain = now["OR-Tools CP-SAT"] / now["ranked list"] - 1 if now["ranked list"] > 0 else float("nan")
st.markdown(f"{D.chip_html(lab_score)} At this setting the solver scores **{D.fmt(gain, 'pct0')}** above the ranked list."
            + (" The crew limit is what stops the work here, so the ranked list is already as good as it gets." if gain < 0.005 else ""), unsafe_allow_html=True)
K.plot(F.grouped_bars(rows, "scheduler", ["repaired", "deep_repaired"], ["Repaired", "of which deep"], [D.ACCENT, D.INK], title=None, height=320), key="sched_bars")
K.caption("Deep repairs are the more serious potholes. Label: " + D.chip_html(book.label("phase6_grid_33.csv", "repaired")))
K.note("Ranked list: start at the top and go down until the money runs out. Best score per rupee: cheapest gains first, which leaves deep potholes behind. Solver: tries combinations and finds the best total.")

st.markdown("## Where the repairs go")
columns = {"ranked list": "ranked_list", "greedy per rupee": "greedy_per_rupee", "OR-Tools CP-SAT": "OR_Tools_CP_SAT"}
which = st.radio("Method (25% budget, 2,000 repairs)", list(columns), horizontal=True, index=2, format_func=lambda x: D.SCHEDULER_NAMES[x])
counts = D.ward_repair_counts(selected, columns[which]).reset_index(name="repaired")
allw = pd.DataFrame(dict(ward_no=sorted(set(K.table("tables/phase7_wards_35.csv")["ward_no"]))))
counts = allw.merge(counts, on="ward_no", how="left").fillna({"repaired": 0})
view = K.bengaluru_view(900, 520)
hover = [f"Ward {w}<br>{int(v)} repaired" for w, v in zip(counts["ward_no"], counts["repaired"])]
K.plot(F.ward_map(K.geo("geo/wards.geojson"), counts, "repaired", view, "Repaired", vmin=0, vmax=float(counts["repaired"].max()), hover=hover), key="repair_map")
K.ramp_legend("sequential", "0", D.fmt(counts["repaired"].max(), "int"), "potholes repaired in the ward")
K.caption("Label: " + D.chip_html(book.label("phase6_selected_33.csv.gz", columns[which])))

st.markdown("## Do the ranking methods agree?")
agree = pd.DataFrame(dict(method=comp["method"], overlap=comp["overlap_top10"], low=comp["overlap_low"], high=comp["overlap_high"]))
K.plot(F.bars(agree, "method", "overlap", title=None, height=320, error_lo="low", error_hi="high", percent=True), key="agree")
K.caption("Share of the basic method's top 10% that the other method also picks. The thin lines show the likely range. Label: " + D.chip_html(lab_comp))

with K.details("Details: all tables"):
    K.labelled_table(D.rename_values(comp, verdict=D.VERDICT_NAMES), "phase6_comparison_32.csv",
                     formats=dict(overlap_top10="dec3", overlap_low="dec3", overlap_high="dec3", tau_b="dec3", tau_low="dec3", tau_high="dec3", compared_on="int"))
    K.note("The basic method (AHP) weighs severity 0.571, traffic 0.286 and how sure the detector is 0.143.")
    named = D.rename_values(bands, method=D.RANKING_NAMES).rename(columns={"method": "Method", "high": "High", "medium": "Medium", "low": "Low"})
    K.fixed_table(named, book.label("phase6_bands_32.csv", "high"), "Potholes in each priority group.", formats=dict(High="int", Medium="int", Low="int"))
    K.labelled_table(rows, "phase6_grid_33.csv", columns=["scheduler", "repaired", "deep_repaired", "total_score", "spent", "mean_severity", "wards_with_repair", "binding"],
                     formats=dict(repaired="int", deep_repaired="int", total_score="dec1", spent="int", mean_severity="dec3", wards_with_repair="int"))
    srow = solver[(np.isclose(solver["budget_share"], budget)) & (solver["crew"] == crew)]
    K.labelled_table(D.rename_values(srow, status=D.VERDICT_NAMES), "phase6_solver_33.csv", formats=dict(gap="dec3", seconds="dec1"))
    K.labelled_table(D.rename_values(sens, variant=D.CHANGE_NAMES, verdict=D.VERDICT_NAMES, solver_status=D.VERDICT_NAMES), "phase6_schedule_summary_34.csv", formats=dict(gain_over_ranked="dec3", solver_gap="dec3"))
    K.note("Each row of the last table changes one assumption and runs the comparison again. The solver stays better every time."
           + (f" Read the row with detector certainty left out with care: only {plan['certainty_left_out']['different_scores']} different scores are left, so many potholes tie. If the cheapest of them go first, that gain falls from "
              f"{D.fmt(plan['certainty_left_out']['file_order'], 'pct0')} to {D.fmt(plan['certainty_left_out']['cheapest_first'], 'pct0')}." if plan else ""))
    z = zones[zones["scheduler"] == which].sort_values("share_repaired", ascending=False)
    z = pd.DataFrame({"Zone": z["zone"], "Potholes repaired (%)": 100 * z["share_repaired"]})
    K.fixed_table(z, book.label("phase6_zone_share_33.csv", "share_repaired"), "Share of each zone's potholes repaired, for the method picked above the map.", formats={"Potholes repaired (%)": "dec1"})

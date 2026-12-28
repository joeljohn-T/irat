import common as K
import streamlit as st
from irat import compare as V
from irat import config as C
from irat import dash as D
from irat import dashfig as F
from irat import replay as R

K.style()
K.header("Same roads, same days", "Minor vs major",
         "Both projects watch the same year in Bengaluru: the same potholes, the same repairs and the same bus cameras. Only the way each one keeps its map is different. "
         "The roads and bus timetable are real. False alarms are set to the low level measured on good roads. The potholes, repairs and camera passes are simulated, because no public dataset follows every pothole from the day it forms to the day it is fixed.")

gone = [p for p in V.saved_files() if not p.exists()]
if gone:
    K.warn("<b>This page needs one run.</b> Run <span class=\"mono\">python scripts\\50_minor_vs_major.py</span> once, then reload. Missing: "
           + ", ".join(f'<span class="mono">{R.shown_path(p)}</span>' for p in gone) + ".")
    st.stop()

folder = C.CMP_RESULTS.name
daily, examples = (K.result(f"{folder}/{n}") for n in ("daily.csv", "examples.csv"))
s = K.result_json(f"{folder}/summary_50.json")
checks = K.claim_checks()
lab = s["label"]
book = K.book()
methods = K.table("tables/phase4_methods_22.csv")
fair = K.fair_test()
lab_mean = book.label("phase4_methods_22.csv", "mean")
base = K.result("phase2_baseline/baseline_results.csv")
detect = K.result("phase2_comparison/test_results.csv")
fusion = K.result("phase3_13_fusion/scores_13.csv")
posthoc = K.saved("phase9_68_severity_fusion/results_68.csv")
OLD, NEW = "Minor project", "Major project"


def mean_of(method, metric):
    return D.central_metric(methods, method, metric)["mean"]


def same(method):
    return D.fair_metric(fair, method, "detect_route_never")


lines = [
    ("The new map notices repairs.", f"Both maps had flagged {D.fmt(s['repairs'], 'int')} spots that were then fully repaired. The new map removed its flag on {D.fmt(s['new_share'], 'pct0')} of them before a new pothole came. "
                                     f"The old map did so on {D.fmt(s['old_share'], 'pct0')}. "
                                     + (f"An improved old map, which clears a spot after {checks['improved_old_map']['empty_passes']} bus passes in a row see nothing, reaches {D.fmt(checks['improved_old_map']['share'], 'pct0')}. " if checks else "") +
                                     f"When each map is judged on every spot it had flagged itself, over 20 simulated years, the shares are {D.fmt(1 - mean_of('map', 'repair_never'), 'pct0')} and {D.fmt(1 - mean_of('B1', 'repair_never'), 'pct0')}.", D.weakest([lab, lab_mean])),
    ("At the settings shown here, it gives far fewer false alarms.", f"In this year the old map raises {s['old_false'] / s['new_false']:.0f} times as many. Over 20 simulated years it is {mean_of('B1', 'fa_cell_days') / mean_of('map', 'fa_cell_days'):.0f} times. "
                                                                     f"The old map can be made strict enough to raise about as few, but then it never finds {D.fmt(same('B1'), 'pct0')} of the potholes on bus routes. The new map never finds {D.fmt(same('map'), 'pct0')}.", D.weakest([lab, lab_mean, "Simulated"])),
    ("The price: it is more careful.", f"On an average day it leaves {D.fmt(s['new_missed_share'], 'pct0')} of the cells holding a pothole unflagged. The old map leaves {D.fmt(s['old_missed_share'], 'pct0')}, because it flags more of the city.", lab),
]
if detect is not None:
    m50 = detect.set_index("model")["map50"]
    lines.append(("Detection hardly changed.", f"The new model scores {m50['yolo11s']:.2f}% against {m50['yolov8s']:.2f}% on the same images. The gains come after detection.", "Measured"))
K.answer(lines)

st.markdown("## One spot, before and after its repair")
present = [k for k in V.OUTCOMES if s["counts"][k] and (examples["outcome"] == k).any()]
pick = st.radio("What happens after the last pothole is fixed", present, format_func=lambda k: f"{V.OUTCOME_NAMES[k]} ({s['counts'][k]:,} of {s['repairs']:,} spots)", key="outcome")
e = examples[examples["outcome"] == pick].sort_values("day")
after = e[e["from_repair"] >= 0]


def cleared(column):
    off = after[~after[column].astype(bool)]
    refill = after[after["potholes"] > 0]["from_repair"]
    limit = refill.min() if len(refill) else after["from_repair"].max() + 1
    first = off["from_repair"].min() if len(off) else limit
    if first >= limit:
        return "never cleared before the next pothole"
    return "cleared the same day" if first == 0 else f"cleared after {first} day" + ("" if first == 1 else "s")


K.plot(F.before_after(e, [("potholes", "Pothole there", D.INK), ("old_flag", OLD + " flags it", D.AMBER), ("new_flag", NEW + " flags it", D.ACCENT)], V.spans), key="compare_spot")
K.caption(f"Day 0 is the day the last pothole in this cell was repaired. {OLD}: {cleared('old_flag')}. {NEW}: {cleared('new_flag')}. Label: " + D.chip_html(lab))
K.note(f"Camera buses drove through this cell {D.fmt(after[after['from_repair'] < 7]['passes'].sum(), 'int')} times in the first week after the repair. The old method ignores a drive that sees nothing. The new one counts it as evidence that the road is fixed. "
       "The spot shown is the typical one of its group: the one with the middle number of days until the next pothole. It was not picked by hand.")

st.markdown("## The whole city on one day")


@st.fragment
def city_day():
    day = st.slider("Pick a day of the year", 0, C.SIM_DAYS - 1, 120, help="Day 0 is 1 April 2027", key="compare_day")
    cells = K.table("city/map_cells_101_P2.csv")
    count = K.potholes()
    flags = {OLD: K.old_flags(), NEW: K.new_flags()}
    st.markdown(f"**{D.date_for_day(day)}**, day {day}.")
    layers = F.geojson_layers(K.geo("geo/wards.geojson"), None)
    view = K.bengaluru_view(600, 480)
    for column, name in zip(st.columns(2), (OLD, NEW)):
        state = V.day_state(flags[name], count, day)
        n = D.day_counts(state)
        with column:
            st.markdown(f"### {name}")
            K.plot(F.flag_map(cells, state, view, layers=layers, size=5, height=480, legend=False), key=f"compare_map_{name}")
            K.stats([("False alarms", D.fmt(n["false_alarm"], "int"), lab, f"of {D.fmt(n['flagged'], 'int')} cells flagged"), ("Missed", D.fmt(n["missed"], "int"), lab, f"of {D.fmt(n['with_pothole'], 'int')} cells with a pothole")])
    K.map_legend([(D.ACCENT, "right: flagged, and a pothole is there"), (D.AMBER, "false alarm"), (D.INK, "missed"), ("#D6D3D1", "no pothole, no flag")])


city_day()

st.markdown("## False alarms over the year")
K.plot(F.lines(daily, "day", ["old_false", "new_false"], [OLD, NEW], [D.AMBER, D.ACCENT], height=300), key="compare_year")
K.caption("Cells flagged with no pothole in them, each day from 1 April 2027. Lower is better. Label: " + D.chip_html(lab))

st.markdown("## What changed in every part")
shallow = D.one_row(posthoc, part="CARD", what="share of spots no deeper than flat road")["value"]
st.markdown(
    "| Part | Minor project | Major project | Did it help? |\n|---|---|---|---|\n"
    "| Detect | Single images | Video, with tracking so each pothole counts once | Counting: yes. Finding them: hardly |\n"
    "| Motion sensor | Camera and sensor data came from different roads | Both tested on the same drives | No |\n"
    "| Severity | Guessed from the size of the box | Checked against real depth | Partly: in close-ups, bigger holes are deeper. In dashcam video no link was found, but "
    f"{D.fmt(shallow, 'pct0')} of those spots cannot be told from flat road |\n"
    "| Map | Porto GPS points placed on Chennai. Zones never cleared | Real Bengaluru roads and bus routes. Updates daily and clears repaired cells | Yes against the old method, while false detections stay low. A simple rule that counts recent passes does about as well |\n"
    "| Predict | Not there | Trained on Chicago, tested on Bengaluru | Better than last month's count, level with a 12-month average |\n"
    "| Decide | One ranked list | Five ranking methods compared, plus a repair plan with budget and crew limits | The repair plan: yes, because it counts the cost. The ranking methods mostly agree |\n"
    "| Fairness | Not there | Complaints, buses and four additions compared ward by ward | New question |")
items = [("Repaired cells never cleared", f"{D.fmt(mean_of('B1', 'repair_never'), 'pct0')} to {D.fmt(mean_of('map', 'repair_never'), 'pct0')}", lab_mean, "minor to major, at the settings shown here, average of 20 simulated years")]
if detect is not None:
    items.append(("Detection score (mAP@0.5)", f"{m50['yolov8s']:.2f}% to {m50['yolo11s']:.2f}%", "Measured", "minor to major, same test images"))
if fusion is not None:
    f1 = fusion[fusion["scope"] == "all sessions"].set_index("arm")["f1"]
    in_all = "Fusion, all sessions, sessions resampled"
    everything = D.one_row(posthoc, part=in_all, what="everything-is-a-pothole F1")["value"]
    gap = D.one_row(posthoc, part=in_all, what="camera minus everything")
    items.append(("Camera with motion sensor (score)", f"{D.fmt(f1['weighted'])} with, {D.fmt(f1['camera'])} without", "Measured", f"F-score from 0 to 1, same drives. Calling every 2 seconds a pothole scores {D.fmt(everything)}"))
K.stats(items)
split = K.result("phase9_71b_same_road/run2_counts_71b.csv")
if detect is not None and split is not None:
    shared = D.one_row(split, part="test", other_part="train")
    K.note(f"Both detection scores are likely too high for new roads: at least {D.fmt(shared['same_road'] / shared['images'], 'pct0')} of the test images ({D.fmt(shared['same_road'], 'int')} of {D.fmt(shared['images'], 'int')}) show a stretch of road that is also in training. Label: " + D.chip_html("Measured"))
if fusion is not None:
    K.note(f"The motion sensor added nothing. On these roughly marked drives the camera alone is not clearly better than calling everything a pothole: the difference is {D.fmt(gap['value'], 'signed2')}, with a likely range of {D.fmt(gap['low'], 'signed2')} to {D.fmt(gap['high'], 'signed2')}. Label: " + D.chip_html("Measured"))
if base is not None:
    t = base[base["split"] == "test"].set_index("scoring")["map50"]
    K.note(f"Why the detection score looks lower than in the minor paper: the paper reported {t['cut_030']:.2f}%, but it scored only confident boxes, which raises the number. Scored the standard way, that same model gets {t['standard']:.2f}%.")

with K.details("Details: how fair is this comparison"):
    K.note("On this page the minor project's method runs at the setting that gave it the fewest false alarms in the first test, and it still raises more than the new map. "
           "In that test the new map wins up to about 1 false detection per km of road. From 2 per km the result is mixed. The rate measured on good road was 0.35 to 0.52 per km, on a small sample. "
           f"On ordinary roads it was {D.fmt(C.RATE_PAIRS['main'][1], 'dec1')} per km, so this page holds for good roads only. The City map page says what works on ordinary roads.")
    K.note("A second test tried stricter settings, until every method raised about the same number of false alarms. The new map still wins against the minor method. It does not clearly beat a simple rule that counts recent passes. "
           "Once a fifth of the cells are rough road with many false detections, the result against the minor method is mixed.")
    K.fair_table()
    names = {"map": NEW, "B1": OLD}
    table = [{"Project": names[m], "False alarm cell-days": mean_of(m, "fa_cell_days"), "Flagged cell-days": mean_of(m, "flagged_cell_days"), "Potholes never flagged (%)": 100 * mean_of(m, "detect_route_never"),
              "Repaired cells never cleared (%)": 100 * mean_of(m, "repair_never")} for m in ("B1", "map")]
    K.fixed_table(K.pd.DataFrame(table), lab_mean, "Average of 20 simulated years. Each project is judged on every repaired cell it had flagged itself. The first line of the page counts only cells that both had flagged, so its shares differ.",
                  formats={"False alarm cell-days": "int", "Flagged cell-days": "int", "Potholes never flagged (%)": "dec1", "Repaired cells never cleared (%)": "dec1"})

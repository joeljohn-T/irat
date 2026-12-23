import common as K
import streamlit as st
from irat import config as C
from irat import dash as D
from irat import dashfig as F
from irat import replay as R

K.style()
K.header("Demo · a real drive in Brazil", "Watch the replay",
         "Press play. Boxes show what the model took for potholes, and the map and the repair list fill in as the car moves.")
K.answer([
    ("This is a replay.", "The boxes were made earlier on a faster computer, because this laptop is too slow to make them live. They are saved and played back.", "Demo"),
    ("The rest is worked out as you watch.", "Counting, map, ranking and repair list are updated every second of video.", "Demo"),
    ("Watch the map here, not the potholes.", "Most boxes on this drive are on dirt road, so they are not real potholes. This drive is used because three cars drove it with GPS.", "Demo"),
])

gone = R.missing_inputs()
if gone:
    K.warn("<b>The replay needs files that are not on this computer.</b> Missing: " + ", ".join(f'<span class="mono">{g}</span>' for g in gone)
           + ". The video stays on the laptop and is never uploaded.")
    st.stop()

rep = K.replay()
reader = R.FrameReader(R.video_path())
problems = R.video_problems(reader, rep.frames)
if problems:
    reader.close()
    K.warn("<b>The video does not match the saved boxes.</b> " + "; ".join(problems))
    st.stop()

view = D.map_view(rep.cell_xy["lon"], rep.cell_xy["lat"], 700, 470, pad=0.08)
y0, y1 = R.band_rows(reader.h)

speed = st.select_slider("Speed", options=list(C.DEMO_PLAY_SPEEDS), value=C.DEMO_PLAY_SPEEDS[0], format_func=lambda s: f"{s}x (real time)" if s == 1 else f"{s}x")
b_play, b_stop = st.columns(2)
play = b_play.button("Play from the start", type="primary", width="stretch")
b_stop.button("Stop", width="stretch")

stats_ph = st.empty()
left, right = st.columns([5, 4])
with left:
    frame_ph = st.empty()
    K.note("Amber boxes are marks the model is sure enough about (0.30 or more). Grey boxes are weaker guesses and are not counted. The thin grey line marks the part of the road the model looked at. The picture is drawn about "
           f"{C.DEMO_SHOW_FPS} times a second, but every video frame is used for counting. The video stays on this computer and nothing is saved.")
with right:
    map_ph = st.empty()
    K.map_legend([(D.AMBER, "marked by the software"), (D.INK, "car, ring: flagged cell")])
    K.ramp_legend("sequential", "0", "1", "belief that the cell holds a pothole")
st.markdown("## Flagged spots now")
prio_ph = st.empty()
st.markdown("## Spots to repair now")
rep_ph = st.empty()
check_ph = st.empty()

PRIO_COLS = ["potholes", "surface", "road_class", "C", "score", "band"]
REP_COLS = ["potholes", "surface", "road_class", "band", "cost_rs"]


def show_stats(state):
    sel = int(state["repairs"]["selected"].sum()) if len(state["repairs"]) else 0
    with stats_ph.container():
        K.stats([
            ("Video time", f"{state['t']:.0f} s of {rep.end_s:.0f} s", "Measured", "from the stored frame times"),
            ("Marks so far", D.fmt(len(state["tracks"]), "int"), "Measured", "each is counted once, after the car passes it"),
            ("Cells flagged", D.fmt(len(state["flagged"]), "int"), "Simulated", "belief of 0.5 or more"),
            ("Spots to repair", D.fmt(sel, "int"), "Demo", f"{D.fmt(state['info'].get('spent', 0), 'rs')} of {D.fmt(state['info'].get('budget', 0), 'rs')}"),
        ])


def show_map(post, tracks, pos, title):
    values = post.reindex(rep.cell_xy["cell"]).to_numpy()
    fig = F.replay_map(rep.cell_xy, values, values >= C.MATCH_FA_THRESHOLD, tracks, view, pos, title=title)
    with map_ph.container():
        K.plot(fig)


def show_lists(priority, repairs, text):
    with prio_ph.container():
        if len(priority):
            K.fixed_table(D.rename_values(priority[PRIO_COLS], road_class=D.ROAD_NAMES).rename(columns=D.COLUMN_NAMES), "Demo", text, formats={D.plain("C"): "dec2", D.plain("score"): "dec2"})
        else:
            K.note("Nothing is flagged yet.")
    with rep_ph.container():
        chosen = repairs[repairs["selected"]] if len(repairs) else repairs
        if len(chosen):
            K.fixed_table(D.rename_values(chosen[REP_COLS], road_class=D.ROAD_NAMES).rename(columns=D.COLUMN_NAMES), "Demo", "Spots picked within the budget and the crew limit.", formats={D.plain("cost_rs"): "int"})
        else:
            K.note("Nothing is picked yet.")


def show_state(image, state, pos):
    if image is not None:
        frame_ph.image(image, channels="BGR", output_format="JPEG")
    show_stats(state)
    show_map(state["post"], state["tracks"], pos, "Belief now")
    show_lists(state["priority"], state["repairs"], "One row per flagged cell, from this drive so far. Severity is Medium for every cell (Assumed).")


def show_final():
    final = rep.final()
    differs = R.differs_from_saved(final)
    last = f"d{list(rep.runs)[-1]}"
    show_map(final["post"][last], final["tracks"], None, "Belief after all three drives")
    show_lists(final["priority"], final["repairs"], "One row per flagged cell, after all three drives. Severity is Medium for every cell (Assumed).")
    with check_ph.container():
        K.verdict("The replay ends with the same lists as the saved run." if not differs else "The replay differs from the saved run: " + "; ".join(differs), "Demo",
                  "potholes, cells, ranking and repair list compared with results/phase8_45_demo")


if play:
    st.session_state.pop("replay_view", None)
    st.session_state["replay_done"] = False
    try:
        for ev in R.play(rep, reader, speed):
            if ev["position"] is not None:
                st.session_state["replay_pos"] = ev["position"]
            if ev["image"] is not None:
                st.session_state["replay_image"] = ev["image"]
            if ev["state"] is not None:
                st.session_state["replay_view"] = ev["state"]
                show_state(st.session_state.get("replay_image"), ev["state"], st.session_state.get("replay_pos"))
            elif ev["image"] is not None:
                frame_ph.image(ev["image"], channels="BGR", output_format="JPEG")
            if ev["done"]:
                st.session_state["replay_done"] = True
    finally:
        reader.close()
    if st.session_state.get("replay_done"):
        show_final()
else:
    if "replay_view" in st.session_state:
        reader.close()
        show_state(st.session_state.get("replay_image"), st.session_state["replay_view"], st.session_state.get("replay_pos"))
        if st.session_state.get("replay_done"):
            show_final()
    else:
        first = reader.read_to(0)
        reader.close()
        image = R.draw_boxes(first, rep.boxes_at(0), y0, y1, C.DEMO_DISPLAY_W / reader.w) if first is not None else None
        show_state(image, rep.state(0.0), rep.position_at(0))

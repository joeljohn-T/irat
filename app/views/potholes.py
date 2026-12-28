import common as K
import streamlit as st
from irat import clips as P
from irat import config as C
from irat import dash as D
from irat import replay as R

K.style()
K.header("Demo · a real drive in Bangladesh", "Watch it find potholes",
         "One minute of real road video from Rajshahi. Each numbered box is one count, so the same pothole is not counted again in every frame.")
K.note(D.ROADSENS_CREDIT)

gone = P.missing_inputs()
K.saved(f"{C.RS_DEMO_SCORES.name}/clips_06.csv")
scores = P.score_rows().set_index("Clip")
total = scores.loc["All six test clips"]
good = scores.loc["Good road, no potholes"]
by_chance = K.chance("script 06, X clips")
likely = K.saved("phase9_65_claim_limits/detect_clip_interval_65.csv").iloc[0]
marked = ("The potholes here were marked by eye,", "from still pictures without any boxes. So the software can be checked against them.", "Measured")
flattering = ("Do not read these two clips as the accuracy.", "They were used to set up the counting, so they flatter it.", "Measured")
fair = ("The test is six one-minute clips:" if gone else "The fair test is six other clips:", f"{D.fmt(total['Found'], 'int')} of {D.fmt(total['Clear potholes'], 'int')} clear potholes found "
        f"({D.fmt(total['Found'] / total['Clear potholes'], 'pct0')}), with {D.fmt(total['False detections'], 'int')} false detections. Boxes at random moments would match about {D.fmt(by_chance['chance_mean'], 'int')}. With only six clips, the likely range is {D.fmt(likely['low'], 'pct0')} to {D.fmt(likely['high'], 'pct0')}.", "Measured")


def fair_test(title, used):
    st.markdown(f"## {title}")
    K.fixed_table(P.score_rows(), "Measured", "Six one-minute clips from other drives, plus one minute of good road.")
    first = K.result("phase2_06/clips_06.csv")
    before = "" if first is None else (f" These clips were scored twice. The first setup found {D.fmt(first.loc[first['use'] == 'test', 'caught_sure'].sum(), 'int')} of "
                                       f"{D.fmt(first.loc[first['use'] == 'test', 'sure'].sum(), 'int')}. The setup was then improved using only {used}.")
    K.note(f"On good road the software counted {D.fmt(good['False detections'], 'int')} potholes, which is right. A clear pothole is one with a sharp broken edge. Holes that were blurred, far away or under water without a clear edge are left out of this score." + before)


if gone:
    K.warn("<b>The video player is off in this copy.</b> It needs two road video clips from RoadSens-4M. They are not in the repository, because the authors of the dataset share the videos themselves. "
           "The test results below do not need them. To turn the player on, run <span class=\"mono\">scripts/kaggle/06e_tracking_detect.py</span> and <span class=\"mono\">scripts/48_pothole_clips.py</span> on the video of drive 101.")
    K.answer([fair])
    fair_test("The test: six clips", "two other clips")
    with K.details("Details: the missing files"):
        K.note(", ".join(f'<span class="mono">{g}</span>' for g in gone))
    st.stop()

K.answer([marked, flattering, fair])

pick, pace = st.columns(2)
name = pick.selectbox("Clip", list(C.RS_DEMO_CLIPS), format_func=P.CLIP_NAMES.get)
speed = pace.select_slider("Speed", options=list(C.RS_DEMO_SPEEDS), value=1, format_func=lambda s: "1x (real time)" if s == 1 else f"{s}x")
clip = K.pothole_clip(name)
reader = R.FrameReader(P.video_file(name))
problems = P.video_problems(reader, clip)
if problems:
    reader.close()
    K.warn("<b>The clip does not match the saved boxes.</b> " + "; ".join(problems) + ". Run <span class=\"mono\">python scripts\\48_pothole_clips.py</span> again.")
    st.stop()

b_play, b_stop = st.columns(2)
play = b_play.button("Play from the start", type="primary", width="stretch")
b_stop.button("Stop", width="stretch")

stats_ph = st.empty()
left, right = st.columns([3, 2])
with left:
    frame_ph = st.empty()
    K.note("Amber: a box that was counted, with its number. Thin grey: a box seen once or lying inside a bigger box, not counted. The boxes were found earlier on a faster computer and are played back here. "
           "The video stays on this computer.")
with right:
    list_ph = st.empty()
check_ph = st.empty()


def rows(potholes):
    out = potholes.assign(at=potholes["first_s"].clip(lower=0), result=potholes["found"].map({True: "Found", False: "Missed"}))
    return out[["at", "side", "result"]].rename(columns=dict(at="Seen from (s)", side="Side", result="Result"))


def show(image, state):
    if image is not None:
        frame_ph.image(image, channels="BGR", output_format="JPEG")
    with stats_ph.container():
        K.stats([
            ("Clip time", f"{state['t']:.0f} s of {clip.end_s:.0f} s", "Measured", "from the stored frame times"),
            ("Clear potholes found", f"{state['found']} of {state['clear']}", "Measured", f"passed so far; {state['clear_total']} in the whole clip"),
            ("Counted by the software", D.fmt(state["counted"], "int"), "Measured", "includes repeats, unclear holes and false detections"),
            ("False detections", D.fmt(state["false"], "int"), "Measured", "counted where nobody marked a pothole"),
        ])
    passed = state["passed"]
    clear = passed[passed["clear"]]
    with list_ph.container():
        if len(clear):
            K.fixed_table(rows(clear.iloc[::-1]), "Measured", "Clear potholes the car has passed, newest first.", formats={"Seen from (s)": "dec1"})
        else:
            K.note("The car has not passed a clear pothole yet.")


def show_end(state):
    with check_ph.container():
        K.verdict(f"This clip: {state['found']} of {state['clear']} clear potholes found, {state['false']} false detections.", "Measured",
                  "same tracks and scores as the saved tracking test")


key = f"clip_view_{name}"
if play:
    st.session_state.pop(key, None)
    try:
        for ev in P.play(clip, reader, speed):
            image = ev["image"] if ev["image"] is not None else st.session_state.get(key, {}).get("image")
            state = ev["state"] if ev["state"] is not None else st.session_state[key]["state"]
            st.session_state[key] = dict(image=image, state=state)
            if ev["state"] is not None:
                show(image, state)
            elif ev["image"] is not None:
                frame_ph.image(ev["image"], channels="BGR", output_format="JPEG")
    finally:
        reader.close()
    show_end(state)
elif key in st.session_state:
    reader.close()
    show(st.session_state[key]["image"], st.session_state[key]["state"])
    if st.session_state[key]["state"]["done"]:
        show_end(st.session_state[key]["state"])
else:
    first = reader.read_to(0)
    reader.close()
    show(P.draw(first, clip.boxes_at(0), C.DEMO_DISPLAY_W / clip.width) if first is not None else None, clip.state(0.0))

fair_test("The fair test: six other clips", "the two clips above")

with K.details("Details: every pothole marked in this clip"):
    every = clip.potholes.assign(clear=clip.potholes["clear"].map({True: "Clear", False: "Unclear"}))
    table = rows(every)
    table.insert(2, "Marked as", every["clear"])
    K.fixed_table(table, "Measured", "Marked by eye from still pictures. A sample was checked a second time.", formats={"Seen from (s)": "dec1"})

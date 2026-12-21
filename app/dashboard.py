import common as K
import streamlit as st

st.set_page_config(page_title="IRAT", page_icon=None, layout="wide", initial_sidebar_state="expanded")

pages = {
    "IRAT": [st.Page("views/overview.py", title="Overview", url_path="overview", default=True)],
    "Tiers": [
        st.Page("views/demo.py", title="Demo: drive to repair list", url_path="demo"),
        st.Page("views/replay.py", title="Demo: replay of drive 3", url_path="replay"),
        st.Page("views/city_map.py", title="City map", url_path="city-map"),
        st.Page("views/predict.py", title="Predict", url_path="predict"),
        st.Page("views/decide.py", title="Decide", url_path="decide"),
        st.Page("views/fairness.py", title="Fairness", url_path="fairness"),
    ],
    "Reference": [st.Page("views/evidence.py", title="Evidence", url_path="evidence")],
}
page = st.navigation(pages)
K.style()
with st.sidebar:
    st.markdown("**Labels**")
    st.markdown(K.D.legend_html(), unsafe_allow_html=True)
page.run()

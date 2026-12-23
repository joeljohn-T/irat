import common as K
import streamlit as st

st.set_page_config(page_title="IRAT", page_icon=None, layout="wide", initial_sidebar_state="expanded")

pages = {
    "Start here": [
        st.Page("views/overview.py", title="Overview", url_path="overview", default=True),
        st.Page("views/compare.py", title="Minor vs major", url_path="compare"),
    ],
    "Demo (Bangladesh)": [
        st.Page("views/potholes.py", title="Watch it find potholes", url_path="potholes"),
        st.Page("views/route.py", title="Video to repair list", url_path="route"),
    ],
    "Results (Bengaluru)": [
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
    st.markdown("**Where a number comes from**")
    st.markdown(K.D.legend_html(), unsafe_allow_html=True)
page.run()

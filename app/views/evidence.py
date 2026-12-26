import common as K
import pandas as pd
import streamlit as st
from irat import dash as D

K.style()
K.header("Reference", "Evidence: where every number comes from",
         "For checking, not for reading through. It lists the label of every column, the licence of every dataset, and a fingerprint of every file in the dashboard's data bundle.")

book = K.book()
manifest = K.read_manifest()
licences = K.table("tables/licences.csv")

st.markdown(D.legend_html(), unsafe_allow_html=True)

counts = D.label_counts(book)
K.stats([(k, D.fmt(v, "int"), k, "number columns") for k, v in counts.items()])
K.note("Strongest to weakest: Measured, Simulated, Demo, Assumed. A column that mixes sources takes the weakest one.")

st.markdown("## Data licences")
K.labelled_table(licences, "licences.csv", columns=["dataset", "licence", "used_for"], height=35 * (len(licences) + 1) + 3)
st.markdown("**Credits**")
st.markdown("- Roads: OpenStreetMap contributors.\n"
            "- Rainfall: India Meteorological Department, Pune. Pai et al. (2014), Mausam 65(1), 1 to 18.\n"
            "- Chicago weather: Open-Meteo.\n"
            "- Chennai bus timetable: UngalSoththu / ChennaiGTFS.\n"
            "- Chicago pothole and 311 records: City of Chicago.")
K.note(D.ROADSENS_CREDIT)
K.note(D.CHICAGO_NOTICE)

st.markdown("## Labels by file")
files = sorted(book.frame["file"].unique())
file = st.selectbox("File", files)
rows = book.rows(file)
K.fixed_table(rows[["column", "role", "label", "note"]].reset_index(drop=True), D.weakest(rows["label"].tolist()) or "Measured",
              "Each column of the file and its label. Columns that only name a row carry no label.")

st.markdown("## How the dashboard data was built")
c = D.manifest_counts(manifest)
K.stats([("Source files hashed", D.fmt(c["sources"], "int"), "Measured", "SHA-256 of each input"),
         ("Output files", D.fmt(c["outputs"], "int"), "Measured", "all in the dashboard folder"),
         ("Code files hashed", D.fmt(c["code"], "int"), "Measured", "scripts and modules that built it")])
K.note(f"Built by script {manifest['script']} for simulated year {manifest['seed']}, starting {manifest['start_date']}. "
       "The re-run of that year was compared with the saved results before anything was written.")
K.note("These fingerprints cover the data bundle only. The pages also read result files that were saved later. Those are kept in the project's version history and have no fingerprint here.")
src = pd.DataFrame(manifest["sources"])
K.fixed_table(src, "Measured", "Every input file and its SHA-256.")

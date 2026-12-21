import common as K
import pandas as pd
import streamlit as st
from irat import dash as D

K.style()
K.header("Evidence", "Evidence: labels, licences and files",
         "Every column of every table on these pages has a label. This page lists them, the data licences, the open licence questions and the hash of every source file the bundle was built from.")

book = K.book()
manifest = K.read_manifest()
licences = K.table("tables/licences.csv")

st.markdown(D.legend_html(), unsafe_allow_html=True)

counts = D.label_counts(book)
K.stats([(k, D.fmt(v, "int"), k, "metric columns in the bundle") for k, v in counts.items()])
K.note("A column that mixes sources takes the weakest label. From strongest to weakest: Measured, Simulated, Demo, Assumed. Model predictions scored against real complaints are Measured.")

st.markdown("## Data licences")
open_rows = D.licence_open(licences)
if len(open_rows):
    st.markdown(f'<div class="warn"><b>{len(open_rows)} licence questions are still open:</b> ' + "; ".join(open_rows["dataset"].tolist()) + ".</div>", unsafe_allow_html=True)
K.labelled_table(licences, "licences.csv")

st.markdown("## Labels by file")
files = sorted(book.frame["file"].unique())
file = st.selectbox("File", files)
rows = book.rows(file)
K.fixed_table(rows[["column", "role", "label", "note"]].reset_index(drop=True), D.weakest(rows["label"].tolist()) or "Measured",
              "Each column of the file with its role and label. Key columns carry no label.")

st.markdown("## How this bundle was built")
c = D.manifest_counts(manifest)
K.stats([("Source files hashed", D.fmt(c["sources"], "int"), "Measured", "SHA-256 of each input"),
         ("Output files", D.fmt(c["outputs"], "int"), "Measured", "all in the dashboard folder"),
         ("Code files hashed", D.fmt(c["code"], "int"), "Measured", "scripts and modules that built it")])
K.note(f"Built by script {manifest['script']} for test seed {manifest['seed']}, placement {manifest['placement']}, day 0 on {manifest['start_date']}. "
       "The seed 101 re-run was compared with script 22's saved numbers before anything was written.")
src = pd.DataFrame(manifest["sources"])
K.fixed_table(src, "Measured", "Every input file and its SHA-256.")

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from irat import config as C
from irat import dash as D
from irat import dashfig as F
from irat import replay as R

APP_DIR = Path(__file__).resolve().parent


@st.cache_data(show_spinner=False)
def table(name):
    return D.read_table(name)


@st.cache_data(show_spinner=False)
def jtable(name):
    return D.read_json(name)


@st.cache_data(show_spinner=False)
def book():
    return D.Book.load()


@st.cache_data(show_spinner=False)
def geo(name):
    return D.read_json(name)


@st.cache_data(show_spinner=False)
def posterior():
    p = D.read_table("city/posterior_101_P2.csv.gz")
    return p.iloc[:, :2].copy(), p.iloc[:, 2:].to_numpy(dtype="float32")


@st.cache_data(show_spinner=False)
def potholes():
    p = D.read_table("city/potholes_101_P2.csv.gz")
    return p.iloc[:, 2:].to_numpy(dtype="int32")


@st.cache_resource(show_spinner="Reading the saved detections")
def replay():
    return R.Replay.load()


def style():
    css = (APP_DIR / "style.css").read_text()
    st.markdown(f"<style>{D.font_face_css()}{css}</style>", unsafe_allow_html=True)


def need_bundle():
    gone = D.missing_files()
    if gone:
        st.markdown('<div class="warn"><b>The data bundle is not built yet.</b> Run <span class="mono">python scripts\\46_dashboard_bundle.py</span> '
                    "and reload this page. Missing: " + ", ".join(gone) + "</div>", unsafe_allow_html=True)
        st.stop()


def header(eyebrow, title, lede):
    need_bundle()
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="lede">{lede}</div>', unsafe_allow_html=True)


def stats(items):
    st.markdown(D.stat_row_html(items), unsafe_allow_html=True)


def verdict(text, label, note=""):
    st.markdown(D.verdict_html(text, label, note), unsafe_allow_html=True)


def chip(label):
    return D.chip_html(label)


def warn(text):
    st.markdown(f'<div class="warn">{text}</div>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def caption(text):
    st.markdown(f'<div class="table-caption">{text}</div>', unsafe_allow_html=True)


def labelled_table(df, file, columns=None, height=None, formats=None, hide_index=True):
    bk = book()
    cols = list(columns) if columns is not None else list(df.columns)
    shown = D.labelled_frame(df, bk, file, cols)
    names = D.display_names(df[cols], bk, file)
    config = {}
    for c, kind in (formats or {}).items():
        fmts = {"int": "%d", "dec1": "%.1f", "dec2": "%.2f", "dec3": "%.3f", "pct": "%.1f%%", "text": None}
        if kind in fmts and fmts[kind]:
            config[names[c]] = st.column_config.NumberColumn(format=fmts[kind])
    label = D.weakest([bk.label(file, c) for c in cols if bk.role(file, c) == "metric"])
    caption("Column labels are in brackets. Weakest label in this table: " + (D.chip_html(label) if label else '<span class="no-numbers">none, this table has no numbers</span>'))
    st.dataframe(shown, hide_index=hide_index, column_config=config or None, height=height if height else "auto", width="stretch")


def fixed_table(df, label, text, formats=None, hide_index=True):
    config = {}
    fmts = {"int": "%d", "dec1": "%.1f", "dec2": "%.2f", "dec3": "%.3f"}
    for c, kind in (formats or {}).items():
        config[c] = st.column_config.NumberColumn(format=fmts[kind])
    caption(f"{text} Label: " + D.chip_html(label))
    st.dataframe(df, hide_index=hide_index, column_config=config or None, width="stretch")


def plot(fig, key=None):
    st.plotly_chart(fig, key=key, width="stretch", config=dict(displaylogo=False, modeBarButtonsToRemove=["lasso2d", "select2d"]))


def map_legend(items):
    parts = "".join(f'<span style="margin-right:16px"><span class="swatch" style="background:{c}"></span>{t}</span>' for c, t in items)
    st.markdown(f'<div class="map-legend">{parts}</div>', unsafe_allow_html=True)


def ramp_legend(kind, low, high, label):
    if kind == "sequential":
        grad = ", ".join(D.SEQUENTIAL)
    else:
        grad = ", ".join(D.DIVERGING)
    st.markdown(f'<div class="map-legend"><span class="mono">{low}</span> <span style="display:inline-block;width:120px;height:10px;vertical-align:middle;'
                f'border-radius:5px;background:linear-gradient(90deg,{grad})"></span> <span class="mono">{high}</span> &nbsp; {label}</div>', unsafe_allow_html=True)


def bengaluru_view(width=900, height=560):
    fc = geo("geo/wards.geojson")
    pts = F.geojson_points(fc)
    return D.map_view(pts[:, 0], pts[:, 1], width, height)


def read_manifest():
    return jtable("manifest.json")

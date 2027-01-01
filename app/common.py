import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from irat import checked_map as M
from irat import clips as P
from irat import compare as V
from irat import config as C
from irat import dash as D
from irat import dashfig as F
from irat import replay as R

APP_DIR = Path(__file__).resolve().parent


@st.cache_data(show_spinner=False)
def bundle_table(name):
    return D.read_table(name)


@st.cache_data(show_spinner=False)
def bundle_json(name):
    return D.read_json(name)


def need_table(name):
    if not (D.bundle_root() / name).exists():
        warn(f'<b>This page needs data that is not in this copy.</b> Missing: <span class="mono">data/dashboard/{name}</span>. '
             'Everything else still works. <span class="mono">python scripts/46_dashboard_bundle.py</span> makes the file once the earlier scripts have run.')
        st.stop()


def table(name):
    need_table(name)
    return bundle_table(name)


def jtable(name):
    need_table(name)
    return bundle_json(name)


@st.cache_resource(show_spinner=False)
def book():
    return D.Book.load()


@st.cache_resource(show_spinner=False)
def geo(name):
    return D.read_map(name)


@st.cache_resource(show_spinner=False)
def posterior():
    p = D.read_table("city/posterior_101_P2.csv.gz")
    return p.iloc[:, :2].copy(), D.frozen(p.iloc[:, 2:].to_numpy(dtype="float32"))


@st.cache_resource(show_spinner=False)
def potholes():
    p = D.read_table("city/potholes_101_P2.csv.gz")
    return D.frozen(p.iloc[:, 2:].to_numpy(dtype="int32"))


def fair_test():
    return saved(f"{C.FAIR_RESULTS.name}/methods_60.csv")


def mixed_map(mistakes="random"):
    return D.mixed_road_map(saved(D.MIXED_FILE), mistakes)


def road_kinds():
    return D.road_kind_rates(saved("phase9_65_claim_limits/detect_road_kind_65.csv"))


def good_road_alarms():
    kinds = saved("phase9_65_claim_limits/detect_road_kind_65.csv")
    return int(kinds.loc[(kinds["setting"] == "setting 1") & kinds["road"].str.startswith("good"), "top"].iloc[0])


def chance(test):
    return D.one_row(saved("phase9_65_claim_limits/detect_chance_65.csv"), test=test)


def page_facts():
    return saved_json("phase8_69_page_facts/summary_69.json")


def fair_table(map_name=D.FAIR_NAMES["map"]):
    fixed_table(D.fair_frame(fair_test()).replace({"Method": {D.FAIR_NAMES["map"]: map_name}}), "Simulated", "Every method set to about the same number of false alarms. Average of 20 simulated years, not the same years as the first test. "
                "The simple rule flags a cell when enough of the recent passes saw a pothole: 2 passes and 30% of all passes in 14 days, or 2 passes and 25% in 3 days. Only potholes a bus can see are counted. Lower is better, but a method that flags very little also has few flag changes.",
                formats={"False alarm cell-days": "int", "Potholes never found (%)": "dec1", "Repaired cells never cleared (%)": "dec1", "Pothole cell-days not flagged (%)": "dec1", "Flag changes per cell per year": "dec1"})


def claim_checks():
    return result_json(f"{C.CHK_RESULTS.name}/summary_51.json") if (C.CHK_RESULTS / "summary_51.json").exists() else None


def claim_span(values, unit="%"):
    v = sorted(round(100 * x) for x in values)
    return f"{v[0]}{unit}" if v[0] == v[-1] else f"{v[0]} to {v[-1]}{unit}"


def need_checks():
    warn("<b>Some checks on this page need one run.</b> Run <span class=\"mono\">python scripts\\51_claim_checks.py</span> once, then reload.")


@st.cache_resource(show_spinner=False)
def old_flags():
    runs = D.read_result(f"{C.CMP_RESULTS.name}/old_flags.csv.gz")
    return D.frozen(V.from_runs(runs, table("city/map_cells_101_P2.csv")["cell"].tolist(), C.SIM_DAYS))


@st.cache_resource(show_spinner=False)
def new_flags():
    return D.frozen(posterior()[1] >= C.MATCH_FA_THRESHOLD)


@st.cache_resource(show_spinner=False)
def checked_codes():
    return D.frozen(M.from_table(D.read_result(f"{M.RESULTS.name}/{M.YEAR}"), table("city/map_cells_101_P2.csv")["cell"].tolist()))


def checked_year():
    name = f"{M.RESULTS.name}/{M.YEAR}"
    if not (C.RESULTS / name).exists():
        stop_without(name)
    return checked_codes()


@st.cache_resource(show_spinner="Reading the saved detections")
def replay():
    return R.Replay.load()


@st.cache_resource(show_spinner="Reading the saved detections")
def pothole_clip(name):
    return P.Clip.load(name)


def style():
    css = (APP_DIR / "style.css").read_text()
    st.markdown(f"<style>{D.font_face_css()}{css}</style>", unsafe_allow_html=True)


def need_bundle():
    gone = D.missing_files()
    if gone:
        warn("<b>The dashboard data is not complete.</b> Download the repository again, or run <span class=\"mono\">python scripts/46_dashboard_bundle.py</span> "
             "after the earlier scripts. Missing from <span class=\"mono\">data/dashboard</span>: " + ", ".join(gone) + ".")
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


def answer(items, title="In short"):
    st.markdown(D.answer_html(items, title), unsafe_allow_html=True)


def details(title):
    return st.expander(title, expanded=False)


@st.cache_data(show_spinner=False)
def result(name):
    return D.read_result(name)


@st.cache_data(show_spinner=False)
def result_json(name):
    return D.read_json(name, C.RESULTS)


def stop_without(name):
    warn(f'<b>This page needs a saved result that is not on this computer.</b> Missing: <span class="mono">results/{name}</span>. Everything else still works.')
    st.stop()


def saved(name):
    if not (C.RESULTS / name).exists():
        stop_without(name)
    return result(name)


def saved_json(name):
    if not (C.RESULTS / name).exists():
        stop_without(name)
    return result_json(name)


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
    caption("The word in brackets says where each column comes from. Weakest label in this table: " + (D.chip_html(label) if label else '<span class="no-numbers">none, this table has no numbers</span>'))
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


@st.cache_data(show_spinner=False)
def bengaluru_view(width=900, height=560):
    fc = geo("geo/wards.geojson")
    pts = F.geojson_points(fc)
    return D.map_view(pts[:, 0], pts[:, 1], width, height)


def read_manifest():
    return jtable("manifest.json")

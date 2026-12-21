import html
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

LABELS = ("Measured", "Simulated", "Assumed", "Demo")
LABEL_CLASS = {"Measured": "measured", "Simulated": "simulated", "Assumed": "assumed", "Demo": "demo"}
LABEL_MEANING = {
    "Measured": "computed from real data",
    "Simulated": "computed on a simulated year or a simulated fleet",
    "Assumed": "an input that was chosen, not measured",
    "Demo": "shown to run the software, not a research result",
}
WEAKEST = ("Measured", "Simulated", "Demo", "Assumed")

INK = "#1A1A1A"
GREY = "#6B7280"
BG = "#FAFAF9"
PANEL = "#FFFFFF"
LINE = "#E7E5E4"
ACCENT = "#0F766E"
AMBER = "#B45309"
SEQUENTIAL = ["#F0FDFA", "#99F6E4", "#2DD4BF", "#0F766E", "#134E4A"]
DIVERGING = ["#B45309", "#F5F5F4", "#0F766E"]
FONT_DISPLAY = "Space Grotesk"
FONT_BODY = "IBM Plex Sans"
FONT_MONO = "IBM Plex Mono"
RADIUS_PX = 8
SPACING_PX = (4, 8, 16, 24, 32)

REQUIRED_FILES = ("manifest.json", "labels.csv", "city/map_cells_101_P2.csv", "city/posterior_101_P2.csv.gz", "city/potholes_101_P2.csv.gz",
                  "city/seed101_metrics.csv", "geo/wards.geojson", "geo/roads_main.geojson", "tables/licences.csv")


def bundle_root(root=None):
    return Path(root) if root is not None else Path(C.DASH_DIR)


def missing_files(root=None):
    base = bundle_root(root)
    return [f for f in REQUIRED_FILES if not (base / f).exists()]


def read_table(name, root=None):
    return pd.read_csv(bundle_root(root) / name)


def read_json(name, root=None):
    return json.loads((bundle_root(root) / name).read_text())


def weakest(labels):
    labels = [x for x in labels if x]
    return max(labels, key=WEAKEST.index) if labels else ""


def chip_html(label):
    if label not in LABELS:
        raise ValueError(f"label {label!r} is not one of {LABELS}")
    return f'<span class="chip chip-{LABEL_CLASS[label]}" title="{html.escape(LABEL_MEANING[label])}">{label}</span>'


def stat_html(name, value, label, note=""):
    note_html = f'<div class="stat-note">{html.escape(str(note))}</div>' if note else ""
    return (f'<div class="stat"><div class="stat-name">{html.escape(str(name))}</div>'
            f'<div class="stat-value">{html.escape(str(value))}</div>{chip_html(label)}{note_html}</div>')


def stat_row_html(items):
    return '<div class="stat-row">' + "".join(stat_html(*i) for i in items) + "</div>"


def verdict_html(text, label, note=""):
    note_html = f'<div class="stat-note">{html.escape(str(note))}</div>' if note else ""
    return (f'<div class="verdict"><div class="verdict-text">{html.escape(str(text))}</div>{chip_html(label)}{note_html}</div>')


def legend_html():
    return '<div class="legend">' + "".join(f'{chip_html(k)}<span class="legend-text">{html.escape(v)}</span>' for k, v in LABEL_MEANING.items()) + "</div>"


def fmt(x, kind="dec3"):
    if x is None:
        return "-"
    try:
        if pd.isna(x):
            return "-"
    except (TypeError, ValueError):
        pass
    if kind == "int":
        return f"{int(round(float(x))):,}"
    if kind == "pct":
        return f"{100 * float(x):.1f}%"
    if kind == "pct0":
        return f"{100 * float(x):.0f}%"
    if kind == "rs":
        return f"Rs {int(round(float(x))):,}"
    if kind == "dec1":
        return f"{float(x):,.1f}"
    if kind == "dec2":
        return f"{float(x):.2f}"
    if kind == "dec3":
        return f"{float(x):.3f}"
    if kind == "signed2":
        return f"{float(x):+.2f}"
    if kind == "signed3":
        return f"{float(x):+.3f}"
    if kind == "text":
        return str(x)
    raise ValueError(f"unknown format {kind!r}")


def fmt_interval(est, lo, hi, kind="dec2"):
    return f"{fmt(est, kind)} ({fmt(lo, kind)} to {fmt(hi, kind)})"


@dataclass
class Book:
    frame: pd.DataFrame

    @classmethod
    def load(cls, root=None):
        return cls(pd.read_csv(bundle_root(root) / "labels.csv", keep_default_na=False))

    def rows(self, file):
        return self.frame[self.frame["file"] == file]

    def has(self, file):
        return not self.rows(file).empty

    def label(self, file, column):
        r = self.rows(file)
        r = r[r["column"] == column]
        if r.empty:
            raise KeyError(f"{file}: no label row for column {column!r}")
        return r["label"].iloc[0]

    def role(self, file, column):
        r = self.rows(file)
        r = r[r["column"] == column]
        if r.empty:
            raise KeyError(f"{file}: no label row for column {column!r}")
        return r["role"].iloc[0]

    def note(self, file, column):
        r = self.rows(file)
        r = r[r["column"] == column]
        return "" if r.empty else r["note"].iloc[0]

    def table_label(self, file, columns=None):
        r = self.rows(file)
        r = r[r["role"] == "metric"]
        if columns is not None:
            r = r[r["column"].isin(list(columns))]
        return weakest(r["label"].tolist())

    def whole_file_label(self, file):
        r = self.rows(file)
        r = r[r["column"] == "*"]
        return "" if r.empty else r["label"].iloc[0]


def display_names(df, book, file):
    out = {}
    for c in df.columns:
        if book.role(file, c) == "key":
            out[c] = c
        else:
            out[c] = f"{c} [{book.label(file, c)}]"
    return out


def labelled_frame(df, book, file, columns=None):
    cols = list(columns) if columns is not None else list(df.columns)
    sub = df[cols].copy()
    sub.columns = [display_names(sub, book, file)[c] for c in cols]
    return sub


def missing_labels(df, book, file):
    return [c for c in df.columns if book.rows(file)[book.rows(file)["column"] == c].empty]


def lightness(hex_colour):
    r, g, b = (int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def ramp_is_monotone(colours):
    v = [lightness(c) for c in colours]
    return all(a > b for a, b in zip(v, v[1:]))


def sequential_scale():
    n = len(SEQUENTIAL) - 1
    return [[i / n, c] for i, c in enumerate(SEQUENTIAL)]


def diverging_scale():
    n = len(DIVERGING) - 1
    return [[i / n, c] for i, c in enumerate(DIVERGING)]


def map_view(lons, lats, width_px=900, height_px=560, pad=0.12):
    lons = np.asarray(lons, float)
    lats = np.asarray(lats, float)
    if lons.size == 0 or lats.size == 0:
        raise ValueError("no points to centre a map on")
    lo_x, hi_x, lo_y, hi_y = lons.min(), lons.max(), lats.min(), lats.max()
    dx = max(hi_x - lo_x, 1e-4) * (1 + 2 * pad)
    dy = max(hi_y - lo_y, 1e-4) * (1 + 2 * pad)
    mid_lat = (lo_y + hi_y) / 2
    zx = math.log2(360 * width_px / (512 * dx * 1.0))
    zy = math.log2(360 * height_px / (512 * dy / max(math.cos(math.radians(mid_lat)), 0.2)))
    return dict(lon=float((lo_x + hi_x) / 2), lat=float(mid_lat), zoom=float(max(0.0, min(zx, zy, 18.0))))


def cell_day_state(post, count, day, threshold=None):
    thr = C.MATCH_FA_THRESHOLD if threshold is None else threshold
    p = np.asarray(post)[day]
    n = np.asarray(count)[day]
    flagged = p >= thr
    has = n > 0
    return dict(posterior=p, flagged=flagged, has_pothole=has, false_alarm=flagged & ~has, missed=~flagged & has, hit=flagged & has)


def day_counts(state):
    return dict(flagged=int(state["flagged"].sum()), false_alarm=int(state["false_alarm"].sum()), hit=int(state["hit"].sum()),
                missed=int(state["missed"].sum()), with_pothole=int(state["has_pothole"].sum()))


def share_known(known, total):
    total = np.asarray(total, float)
    known = np.asarray(known, float)
    out = np.full(total.shape, np.nan)
    ok = total > 0
    out[ok] = known[ok] / total[ok]
    return out


def date_for_day(day, start=None):
    start = C.SIM_START_DATE if start is None else start
    return str((pd.Timestamp(start) + pd.Timedelta(days=int(day))).date())


def central_metric(methods, method, metric, variant="central"):
    r = methods[(methods["method"] == method) & (methods["metric"] == metric) & (methods["variant"] == variant)]
    if r.empty:
        raise KeyError((method, metric, variant))
    return r.iloc[0]


def pick_scheduler_row(grid, budget_share, crew, scheduler):
    r = grid[(np.isclose(grid["budget_share"], budget_share)) & (grid["crew"] == crew) & (grid["scheduler"] == scheduler)]
    if r.empty:
        raise KeyError((budget_share, crew, scheduler))
    return r.iloc[0]


def grid_options(grid):
    return sorted(grid["budget_share"].unique().tolist()), sorted(grid["crew"].unique().tolist())


def ward_repair_counts(selected, scheduler_column):
    if scheduler_column not in selected.columns:
        raise KeyError(scheduler_column)
    out = selected.groupby("ward_no")[scheduler_column].sum().astype(int)
    return out


def test_rows(tests, placement):
    return tests[tests["placement"] == placement].reset_index(drop=True)


def verdict_summary(summary_39):
    return summary_39["overall"]


def sc_st_ward_table(wards_35, wards_39, placement, mode):
    w = wards_39[wards_39["placement"] == placement]
    keep = ["ward_no", "trait", "in_bottom_fifth", "potholes", f"known_{mode}", f"share_{mode}"]
    out = w[keep].copy()
    out.columns = ["ward_no", "sc_st_share", "in_bottom_fifth", "potholes", "known", "known_share"]
    names = wards_35[["ward_no", "ward_name"]]
    return out.merge(names, on="ward_no", how="left")


def licence_open(licences):
    return licences[licences["status"] == "Open"]


def manifest_counts(manifest):
    return dict(sources=len(manifest["sources"]), outputs=len(manifest["outputs"]), code=len(manifest["code"]))


def label_counts(book):
    m = book.frame[book.frame["role"] == "metric"]
    return {k: int((m["label"] == k).sum()) for k in LABELS}


FONTS = (
    (FONT_DISPLAY, 500, "space-grotesk-latin-500-normal.woff2"),
    (FONT_DISPLAY, 700, "space-grotesk-latin-700-normal.woff2"),
    (FONT_BODY, 400, "ibm-plex-sans-latin-400-normal.woff2"),
    (FONT_BODY, 500, "ibm-plex-sans-latin-500-normal.woff2"),
    (FONT_BODY, 600, "ibm-plex-sans-latin-600-normal.woff2"),
    (FONT_MONO, 400, "ibm-plex-mono-latin-400-normal.woff2"),
    (FONT_MONO, 500, "ibm-plex-mono-latin-500-normal.woff2"),
)


def font_face_css(static_prefix="app/static"):
    return "".join(
        f'@font-face{{font-family:"{fam}";font-weight:{w};font-style:normal;font-display:swap;src:url("{static_prefix}/{f}") format("woff2");}}\n'
        for fam, w, f in FONTS)


def font_files():
    return sorted({f for _, _, f in FONTS})

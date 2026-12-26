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

ROADSENS_CREDIT = ("Road videos, GPS and sensor data: Khandakar et al., RoadSens-4M Dataset, figshare, doi 10.6084/m9.figshare.30341143.v3 (dataset record: CC BY 4.0). "
                   "The boxes, pothole marks and maps were added for this project.")
CHICAGO_NOTICE = ("This site provides applications using data that has been modified for use from its original source, www.cityofchicago.org, the official website of the City of Chicago. "
                  "The City of Chicago makes no claims as to the content, accuracy, timeliness, or completeness of any of the data provided at this site. "
                  "The data provided at this site is subject to change at any time. It is understood that the data provided at this site is being used at one\u2019s own risk.")
MODE_NAMES = {
    "C0": "Complaints only",
    "F0": "Bus cameras",
    "F1": "Buses + re-check van",
    "F2": "Buses + van sent by prediction",
    "F3": "Buses + complaints",
    "F4": "Buses + van + complaints",
}
RERUN_FILES = {k: f"phase7_64_rerun/{v}" for k, v in dict(tests="tests_64.csv", city="city_64.csv", wards="wards_64.csv", summary="summary_64.json").items()}
RERUN_SHARE, RERUN_METHOD, RERUN_COUNT = 0.5, "M3", "known"
RERUN_CHECKS, RERUN_WRONG, RERUN_LATE_DAYS = 200, 0.1, 14
RERUN_NAMES = {"C0": MODE_NAMES["C0"], "F0": MODE_NAMES["F0"], "F3": MODE_NAMES["F3"], "F3_late": f"Buses + complaints closed {RERUN_LATE_DAYS} days late"}
RERUN_METHODS = {"M3": "Map with photo checks", "S2": "Simple rule with photo checks"}
MIXED_FILE = "phase9_67_worn_roads/results_67.csv"
MIXED_CASE, MIXED_SETTING, MIXED_WRONG = "W50", "locked", 0.1
PLACEMENT_NAMES = {"P2": "Potholes spread evenly by road length", "P1": "Potholes spread like the 2022 city survey"}
FAIR_NAMES = {"map": "New map", "B1": "Minor project's method", "share": "Simple rule, 14 days", "share_fine": "Simple rule, 3 days"}
MAP_NAMES = {"map": "New map", "B1": "Minor project's method", "B2": "Minor method + clearing rule", "flag_all": "Flag every cell"}
CHICAGO_MODEL_NAMES = {
    "B0": "Last month",
    "B1_same_month": "Same month last year",
    "B1_mean12": "12-month average",
    "B2": "Logistic regression",
    "B3": "Boosted trees",
    "MLP": "Neural network, no graph",
    "G": "Road graph network",
}
WARD_MODEL_NAMES = {
    "B0": "Last month",
    "B1_same_month": "Same month last year",
    "B1_mean12": "12-month average",
    "Chicago": "Trained on Chicago",
    "Bengaluru": "Trained on Bengaluru",
}
SCORE_NAMES = {"spearman": "Ranking score", "top_share": "Share in the top 20 wards", "ap": "Yes/no score"}
CHANGE_NAMES = {"central": "nothing (main setting)", "C fixed at median": "detector certainty fixed at its middle value", "drop C": "detector certainty left out"}
RANKING_NAMES = {"Harm score S x T x R": "Crash-based score", "Crisp AHP": "Basic method (AHP)"}
SCHEDULER_NAMES = {"ranked list": "Ranked list", "greedy per rupee": "Best score per rupee", "OR-Tools CP-SAT": "Solver"}
VERDICT_NAMES = {
    "HELPS": "Helps",
    "HARMS": "Fails the false alarm limit",
    "NO HELP": "No help",
    "FIRM HELPS": "Helps in both layouts",
    "FIRM HARMS": "Fails the false alarm limit in both layouts",
    "PLACEMENT-DEPENDENT": "Depends on where the potholes are",
    "INCONCLUSIVE": "Not clear",
    "FIXES": "Gap closed",
    "UNRELATED": "No link",
    "DIFFERENT BLIND SPOTS": "They miss different wards",
    "GAP": "Gap",
    "NO GAP FOUND": "No gap found",
    "SAME LIST": "Same list",
    "DIFFERENT LIST": "Different list",
    "UNCLEAR": "Not clear",
    "OR-TOOLS WORTH IT": "Solver is better",
    "OPTIMAL": "Best possible answer found",
    "HOLDS": "Same pattern",
    "false alarm cell-days": "too many false alarms",
}
GAP_TEST_NAMES = {
    "T1 rho C0": "Gap with complaints only",
    "T1 rho F0": "Gap with bus cameras",
    "T1 F0 minus C0": "Change from complaints to buses",
    "T2 rho C0 vs F0": "Do both miss the same wards?",
}
WARD_TYPE_NAMES = {
    "sc_st_share": "More SC/ST residents",
    "literate_share": "Lower literacy",
    "density_per_km2": "More crowded",
    "population": "More residents",
}
WARD_MEASURE_NAMES = {
    "complaints_per_road_km": "Complaints per km of road",
    "underreport_ratio": "Complaints for each pothole in the city survey",
    "road_spend_per_road_km_rs": "Planned road spending per km",
    "bus_covered_share": "Share of roads a bus passes",
}
NEIGHBOUR_NAMES = {
    "sc_st_share": "SC/ST share of residents",
    "literate_share": "Share of residents who can read and write",
    "density_per_km2": "Residents per square km",
    "population": "Residents",
    **WARD_MEASURE_NAMES,
    "complaints_per_1000": "Complaints per 1,000 residents",
    "road_spend_per_person_rs": "Planned road spending per resident",
    "fms_per_road_km": "Potholes in the city survey per km of road",
    "bus_trips_mean": "Average bus trips per road",
    "repaired_share_ranked_list": "Share repaired, ranked list",
    "repaired_share_greedy_per_rupee": "Share repaired, best score per rupee",
    "repaired_share_OR_Tools_CP_SAT": "Share repaired, solver",
}
NEIGHBOUR_KINDS = {"trait": "Residents", "main": "Main measure", "second": "Extra measure", "descriptive": "Repair plan"}
ROAD_NAMES = {"arterial": "Main roads", "sub_arterial": "Medium roads", "other": "Small roads", "all": "All roads"}
CHENNAI_NAMES = {
    "central": "Main setting",
    "snap_100": "Stops matched within 100 m",
    "snap_500": "Stops matched within 500 m",
    "circuity_2": "Routes at most 2x the straight line",
    "circuity_5": "Routes at most 5x the straight line",
    "script 20": "Route shapes from the bus feed",
}
COLUMN_NAMES = {
    "dataset": "Dataset",
    "licence": "Licence or terms",
    "used_for": "Used for",
    "C": "Belief",
    "S": "Severity value",
    "T": "Road value",
    "score": "Score",
    "band": "Priority",
    "cell": "Cell",
    "tracks": "Detections",
    "potholes": "Potholes",
    "surface": "Surface",
    "road_class": "Road type",
    "road_matched": "Road found",
    "severity_grade": "Severity",
    "cost_rs": "Cost (Rs)",
    "selected": "Chosen for repair",
    "model": "Model",
    "versus": "Compared with",
    "metric": "Score used",
    "difference": "Difference",
    "low": "Lowest likely",
    "high": "Highest likely",
    "ap": "Yes/no score",
    "ap_low": "Yes/no, low",
    "ap_high": "Yes/no, high",
    "spearman": "Ranking score",
    "spearman_low": "Ranking, low",
    "spearman_high": "Ranking, high",
    "top_share": "Share in the top group",
    "top_share_low": "Top group, low",
    "top_share_high": "Top group, high",
    "roc_auc": "ROC-AUC",
    "mae": "Average error",
    "precision": "Share of flags that are right",
    "recall": "Share found",
    "method": "Method",
    "overlap_top10": "Same potholes in the top 10%",
    "overlap_low": "Top 10%, low",
    "overlap_high": "Top 10%, high",
    "tau_b": "Order agreement",
    "tau_low": "Order, low",
    "tau_high": "Order, high",
    "verdict": "Result",
    "compared_on": "Potholes compared",
    "budget_share": "Budget share",
    "crew": "Crew limit",
    "status": "Status",
    "gap": "Distance from best",
    "seconds": "Seconds",
    "scheduler": "Method",
    "repaired": "Repaired",
    "deep_repaired": "Deep repairs",
    "total_score": "Total score",
    "spent": "Spent (Rs)",
    "mean_severity": "Average severity",
    "wards_with_repair": "Wards with a repair",
    "binding": "Limited by",
    "variant": "What was changed",
    "gain_over_ranked": "Gain over ranked list",
    "solver_status": "Solver status",
    "solver_gap": "Distance from best",
    "mode": "Method",
    "city_known": "Known, whole city",
    "group_known": "Known, least-covered wards",
    "rho": "Link with SC/ST share",
    "rho_label": "Gap?",
    "fa": "False alarm cell-days",
    "group_diff": "Change in least-covered wards",
    "group_lo": "Change, low",
    "group_hi": "Change, high",
    "city_known_diff": "Change, whole city",
    "fa_change": "Change in false alarms",
    "why": "Reason",
    "test": "Test",
    "placement": "Pothole layout",
    "est": "Link",
    "lo": "Lowest likely",
    "hi": "Highest likely",
    "p": "p-value",
    "holm_p": "p-value, corrected",
    "label": "What was changed",
    "T1": "Gap result",
    "T2": "Blind spot result",
    "F1_verdict": "Re-check van",
    "F2_verdict": "Van sent by prediction",
    "F3_verdict": "Complaints added",
    "F4_verdict": "Van and complaints",
    "c0_rho": "Link, complaints",
    "f0_rho": "Link, buses",
    "diff": "Change",
    "variable": "Measure",
    "kind": "Kind",
    "n": "Wards",
    "dropped": "Wards left out",
    "I": "Likeness of neighbours",
    "city": "City",
    "group": "Road type",
    "road_km": "Road km",
    "covered_km": "Covered km",
    "share": "Share covered",
}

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


class SharedMap(dict):
    def __deepcopy__(self, memo):
        return self


def read_map(name, root=None):
    return SharedMap(read_json(name, root))


def frozen(values):
    out = np.asarray(values)
    out.setflags(write=False)
    return out


def read_result(name, root=None):
    path = (Path(root) if root is not None else Path(C.RESULTS)) / name
    return pd.read_csv(path) if path.exists() else None


def paved_marks(tracks):
    counts = tracks["surface"].value_counts()
    return dict(all=len(tracks), asphalt=int(counts.get("asphalt", 0)), dirt=int(counts.get("dirt", 0)))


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


def answer_html(items, title="In short"):
    rows = "".join(f'<li><b>{html.escape(str(lead))}</b> {html.escape(str(text))} {chip_html(label)}</li>' for lead, text, label in items)
    return f'<div class="answer"><div class="answer-title">{html.escape(str(title))}</div><ul>{rows}</ul></div>'


def legend_html():
    return '<div class="legend">' + "".join(f'<div class="legend-item">{chip_html(k)}<span class="legend-text">{html.escape(v)}</span></div>' for k, v in LABEL_MEANING.items()) + "</div>"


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

    def __post_init__(self):
        self.index = {}
        for file, column, role, label, note in self.frame[["file", "column", "role", "label", "note"]].itertuples(index=False):
            self.index.setdefault((file, column), (role, label, note))

    @classmethod
    def load(cls, root=None):
        return cls(pd.read_csv(bundle_root(root) / "labels.csv", keep_default_na=False))

    def rows(self, file):
        return self.frame[self.frame["file"] == file]

    def has(self, file):
        return not self.rows(file).empty

    def find(self, file, column):
        if (file, column) not in self.index:
            raise KeyError(f"{file}: no label row for column {column!r}")
        return self.index[(file, column)]

    def label(self, file, column):
        return self.find(file, column)[1]

    def role(self, file, column):
        return self.find(file, column)[0]

    def note(self, file, column):
        return self.index.get((file, column), ("", "", ""))[2]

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


def plain(code, names=None):
    return (COLUMN_NAMES if names is None else names).get(code, code)


def rename_values(df, **columns):
    out = df.copy()
    for column, names in columns.items():
        out[column] = [plain(v, names) for v in out[column]]
    return out


def display_names(df, book, file):
    out = {}
    for c in df.columns:
        if book.role(file, c) == "key":
            out[c] = plain(c)
        else:
            out[c] = f"{plain(c)} [{book.label(file, c)}]"
    return out


def labelled_frame(df, book, file, columns=None):
    cols = list(columns) if columns is not None else list(df.columns)
    sub = df[cols].copy()
    names = display_names(sub, book, file)
    sub.columns = [names[c] for c in cols]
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


def cells_near(cells, line, res):
    import h3
    driven = {h3.latlng_to_cell(a, b, res) for a, b in zip(line["lat"], line["lon"])}
    return cells["cell"].isin(driven).to_numpy()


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


def year_shares(post, count, threshold=None):
    thr = C.MATCH_FA_THRESHOLD if threshold is None else threshold
    flagged = np.asarray(post) >= thr
    has = np.asarray(count) > 0
    n_flagged, n_has = int(flagged.sum()), int(has.sum())
    return dict(right=float((flagged & has).sum() / n_flagged) if n_flagged else float("nan"),
                missed=float((has & ~flagged).sum() / n_has) if n_has else float("nan"),
                with_pothole=float(has.mean()) if has.size else float("nan"))


def place_share(values):
    v = pd.Series(np.asarray(values, float))
    return ((v.rank(method="average") - 1) / (v.notna().sum() - 1)).to_numpy() if v.notna().sum() > 1 else np.zeros(len(v))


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


def fair_metric(table, method, metric, case="central_P2"):
    r = table[(table["method"] == method) & (table["metric"] == metric) & (table["case"] == case)]
    if len(r) != 1:
        raise KeyError((method, metric, case))
    return float(r.iloc[0]["mean"])


def fair_frame(table):
    return pd.DataFrame([{"Method": name, "False alarm cell-days": fair_metric(table, m, "fa_cell_days"), "Potholes never found (%)": 100 * fair_metric(table, m, "detect_route_never"),
                          "Repaired cells never cleared (%)": 100 * fair_metric(table, m, "repair_never"), "Pothole cell-days not flagged (%)": 100 * fair_metric(table, m, "unflagged_share"),
                          "Flag changes per cell per year": fair_metric(table, m, "changes_per_cell_year")} for m, name in FAIR_NAMES.items()])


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


def share_span(frame, mode, column, scale=100, unit="%"):
    v = sorted(round(scale * x) for x in frame.loc[frame["mode"] == mode, column])
    return f"{v[0]}{unit}" if v[0] == v[-1] else f"{v[0]} to {v[-1]}{unit}"


def ward_gap_word(lo, hi, corrected_p=float("nan")):
    if pd.isna(lo) or pd.isna(hi):
        return "Not known"
    if lo <= 0 <= hi:
        return "No clear link"
    word = "Less" if hi < 0 else "More"
    return word + ", not certain" if corrected_p > 1 - C.EVAL_CONF else word


def ward_gap_rows(gaps, trait):
    g = gaps[(gaps["trait"] == trait) & gaps["measure"].isin(C.FAIR_MEASURES_MAIN)].set_index("measure").loc[list(C.FAIR_MEASURES_MAIN)].reset_index()
    return g.assign(measure=[WARD_MEASURE_NAMES[m] for m in g["measure"]], answer=[ward_gap_word(*r) for r in zip(g["lo"], g["hi"], g["holm_p"])])


def ward_gap_table(gaps):
    out = pd.DataFrame({"What was measured": [WARD_MEASURE_NAMES[m] for m in C.FAIR_MEASURES_MAIN]})
    for trait in C.FAIR_TRAITS:
        g = ward_gap_rows(gaps, trait)
        out[WARD_TYPE_NAMES[trait]] = [f"{answer} ({fmt(rho, 'signed2')})" for answer, rho in zip(g["answer"], g["rho"])]
    return out


def verdict_summary(summary_39):
    return summary_39["overall"]


def sc_st_ward_table(wards_35, wards_39, placement, mode):
    w = wards_39[wards_39["placement"] == placement]
    keep = ["ward_no", "trait", "in_bottom_fifth", "potholes", f"known_{mode}", f"share_{mode}"]
    out = w[keep].copy()
    out.columns = ["ward_no", "sc_st_share", "in_bottom_fifth", "potholes", "known", "known_share"]
    names = wards_35[["ward_no", "ward_name"]]
    return out.merge(names, on="ward_no", how="left")


def rerun_main(frame, share_column="share"):
    return frame[np.isclose(frame[share_column], RERUN_SHARE) & frame["method"].isin([RERUN_METHOD, "none"])].reset_index(drop=True)


def one_row(table, **values):
    r = table
    for column, value in values.items():
        r = r[np.isclose(r[column], value) if isinstance(value, float) else r[column] == value]
    if len(r) != 1:
        raise KeyError(f"{len(r)} rows for {values}")
    return r.iloc[0]


def mixed_road_map(results, mistakes="random"):
    return one_row(results, case=MIXED_CASE, setting=MIXED_SETTING, mistakes=mistakes, mistake_share=MIXED_WRONG)


def road_kind_rates(kinds, setting="setting 1"):
    k = kinds[kinds["setting"] == setting].set_index("road")["value"]
    return tuple(float(k[[name for name in k.index if name.startswith(word)][0]]) for word in ("good", "worn"))


def rerun_modes(city, wards, least_covered):
    c, w = rerun_main(city), rerun_main(wards)
    low = w[w["ward_no"].isin(set(least_covered))].groupby(["placement", "mode"])[["potholes", "known"]].sum()
    out = c.assign(city_known=c["known"], city_seen=c["known_strict"], city_spot=c["known_spot"], group_known=[share_known([low.loc[k, "known"]], [low.loc[k, "potholes"]])[0] for k in zip(c["placement"], c["mode"])])
    return out[["placement", "mode", "city_known", "city_seen", "city_spot", "group_known", "fa_cell_days", "checks_done"]].sort_values(["placement", "mode"], ignore_index=True)


def rerun_additions(tests):
    t = rerun_main(tests, "fixed_share")
    t = t[(t["count"] == RERUN_COUNT) & t["test"].str.endswith(" against F0")]
    return t.assign(mode=t["test"].str.replace(" against F0", "", regex=False), group_diff=t["est"], city_known_diff=t["known_diff"])[["placement", "mode", "verdict", "why", "group_diff", "city_known_diff", "fa_change"]].reset_index(drop=True)


def rerun_gap_rows(tests, placement):
    t = rerun_main(tests, "fixed_share")
    return t[(t["count"] == RERUN_COUNT) & (t["placement"] == placement) & t["test"].isin(GAP_TEST_NAMES)].reset_index(drop=True)


def rerun_steady(tests, placement):
    t = tests[(tests["placement"] == placement) & (tests["test"] == "T1 F0 minus C0")].set_index(["fixed_share", "method", "count"])
    rows = []
    for share in sorted(tests["fixed_share"].unique()):
        for method, name in RERUN_METHODS.items():
            plan, strict = t.loc[(share, method, RERUN_COUNT)], t.loc[(share, method, "known_strict")]
            rows.append({"False alarms that come back": fmt(share, "pct0"), "Method": name, "Change": plan["est"], "Lowest likely": plan["lo"], "Highest likely": plan["hi"], "Result": VERDICT_NAMES[plan["verdict"]],
                         "Bus routes only": strict["est"], "Its result": VERDICT_NAMES[strict["verdict"]]})
    return pd.DataFrame(rows)


def rerun_ward_table(wards_35, wards, placement, mode):
    w = rerun_main(wards)
    w = w[(w["placement"] == placement) & (w["mode"] == mode)]
    out = wards_35[["ward_no", "ward_name", "sc_st_share"]].merge(w[["ward_no", "potholes", "known"]], on="ward_no", how="left", validate="one_to_one")
    return out.assign(known_share=share_known(out["known"], out["potholes"]))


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

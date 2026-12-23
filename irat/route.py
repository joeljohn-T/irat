import numpy as np
import pandas as pd

from . import config as C
from . import demo as D
from . import geo

FIX_COLUMNS = ["seconds_elapsed", "location_latitude", "location_longitude"]
TABLES = ("drives", "cells", "tracks", "repairs", "route")


def sessions():
    return [s for s in C.FUSION_SESSIONS if s not in C.FUSION_NO_VIDEO]


def gps_file(session):
    return C.RS_ROUTE_GPS_DIR / f"{int(session)}.csv"


def fixes_from_rows(rows, step_s=C.RS_ROUTE_FIX_STEP_S):
    if step_s <= 0:
        raise ValueError("step_s must be positive")
    g = rows[FIX_COLUMNS].dropna()
    g = g[np.r_[True, np.diff(g["seconds_elapsed"].to_numpy(dtype=float)) > 0]] if len(g) else g
    if len(g) < 2:
        raise ValueError("need at least two GPS rows")
    t = g["seconds_elapsed"].to_numpy(dtype=float)
    keep = np.unique(np.r_[np.searchsorted(t, np.arange(t[0], t[-1], step_s)), len(t) - 1])
    g = g.iloc[keep]
    return pd.DataFrame({"fix_s": g["seconds_elapsed"].to_numpy(dtype=float), "lat": g["location_latitude"].to_numpy(dtype=float), "lon": g["location_longitude"].to_numpy(dtype=float)})


def place(tracks, fixes, session):
    out = tracks[["track", "t0", "t1", "frames", "max_score"]].reset_index(drop=True).copy()
    out.insert(0, "drive", int(session))
    lat, lon, inside, gap, ok = D.interpolate_track(fixes["fix_s"], fixes["lat"], fixes["lon"], out["t1"].to_numpy(dtype=float), C.DEMO_GPS_MAX_GAP_S)
    out["lat"], out["lon"], out["in_span"] = lat, lon, inside
    cells = np.full(len(out), None, dtype=object)
    if inside.any():
        cells[inside] = geo.hex_cells(lat[inside], lon[inside], C.H3_RESOLUTION)
    out["cell"] = cells
    out["surface"] = "not recorded"
    return out


def run_drive(session, tracks, fixes):
    pla, plo, pln = D.cut_pieces(fixes["lat"], fixes["lon"], C.SIM_STEP_M)
    return dict(drive=int(session), fixes=fixes, tracks=place(tracks, fixes, session), pieces=(pla, plo, pln), km=D.cell_km(pla, plo, pln, C.H3_RESOLUTION),
                length_km=D.track_length_km(fixes["lat"], fixes["lon"]), minutes=float(fixes["fix_s"].iloc[-1] - fixes["fix_s"].iloc[0]) / 60)


def run_map(runs):
    cells = sorted(set().union(*[set(r["km"].index) for r in runs]))
    passes = [(f"d{r['drive']}", r["km"], set(r["tracks"]["cell"].dropna())) for r in runs]
    post, n_pass = D.run_map(cells, passes, C.SIM_DETECT_PER_PASS, C.SIM_FA_PER_KM, C.MAP_PRIOR, C.MAP_Q_FLOOR, C.MAP_ODDS_CLIP)
    return cells, post.iloc[:, -1], n_pass


def cell_table(cells, belief, n_pass, runs, road_class):
    import h3
    centres = [h3.cell_to_latlng(c) for c in cells]
    tracks = pd.concat([r["tracks"] for r in runs], ignore_index=True)
    km = sum(r["km"].reindex(cells).fillna(0.0) for r in runs)
    marks = tracks.dropna(subset=["cell"]).groupby("cell").size().reindex(cells).fillna(0).astype(int)
    return pd.DataFrame({"cell": cells, "lat": [c[0] for c in centres], "lon": [c[1] for c in centres], "km": km.to_numpy(), "drives": np.asarray(n_pass),
                         "marks": marks.to_numpy(), "belief": belief.to_numpy(), "flagged": belief.to_numpy() >= C.MATCH_FA_THRESHOLD,
                         "road_class": [road_class.get(c, "none") for c in cells]})


def drive_table(runs):
    rows = [dict(drive=r["drive"], number=i + 1, minutes=r["minutes"], km=r["length_km"], marks=len(r["tracks"]), marks_per_km=len(r["tracks"]) / r["length_km"] if r["length_km"] > 0 else float("nan"),
                 cells=len(r["km"])) for i, r in enumerate(runs)]
    return pd.DataFrame(rows)


def route_table(runs):
    return pd.concat([r["fixes"][["lat", "lon"]].round(6).assign(drive=r["drive"]) for r in runs], ignore_index=True)[["drive", "lat", "lon"]]


def saved_files():
    return [C.RS_ROUTE_RESULTS / f"{t}.csv" for t in TABLES] + [C.RS_ROUTE_RESULTS / "summary_49.json"]


def mark_quality():
    s = pd.read_csv(C.RS_DEMO_SCORES / "clips_06.csv")
    s = s[s["use"] == "test"]
    return dict(marks=int(s["tracks"].sum()), false=int(s["false_tracks"].sum()), clear=int(s["sure"].sum()), found=int(s["caught_sure"].sum()))

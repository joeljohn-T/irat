import numpy as np
import pandas as pd

from . import config as C
from . import demo as D
from . import real_rates as R

RESULTS = C.RESULTS / "phase8_69_page_facts"
SUMMARY = "summary_69.json"
SCHEDULERS = {"ranked_list": "ranked list", "greedy_per_rupee": "greedy per rupee", "OR_Tools_CP_SAT": "OR-Tools CP-SAT"}


def drive_passes(route, tracks):
    out = []
    for drive, g in route.groupby("drive", sort=False):
        lat, lon, metres = D.cut_pieces(g["lat"], g["lon"], C.SIM_STEP_M)
        marked = set(tracks.loc[tracks["drive"] == drive, "cell"].dropna())
        out.append((f"d{drive}", D.cell_km(lat, lon, metres, C.H3_RESOLUTION), marked))
    return out


def belief(cells, passes, catch, false_per_km, corrected):
    if not corrected:
        return D.run_map(cells, passes, catch, false_per_km, C.MAP_PRIOR, C.MAP_Q_FLOOR, C.MAP_ODDS_CLIP)[0].iloc[:, -1].to_numpy()
    names, limit = np.asarray(cells, dtype=object), np.log(C.MAP_ODDS_CLIP)
    odds = np.full(len(names), np.log(C.MAP_PRIOR / (1.0 - C.MAP_PRIOR)))
    for _, km, marked in passes:
        k = km.reindex(names).fillna(0.0).to_numpy(float)
        seen, silent = R.pass_factors(1.0 - np.exp(-false_per_km * k), catch)
        step = np.where(np.isin(names, list(marked)), np.log(seen), np.log(silent))
        odds = np.where(k > 0, np.clip(odds + step, -limit, limit), odds)
    return 1.0 / (1.0 + np.exp(-odds))


def flagged_counts(values, marks):
    flagged, marks = np.asarray(values) >= C.MATCH_FA_THRESHOLD, np.asarray(marks)
    return dict(flagged=int(flagged.sum()), marks_in_flagged=int(marks[flagged].sum()), flagged_without_a_mark=int((marks[flagged] == 0).sum()))


def already_done(selected, status):
    done = pd.Series(status).reindex(selected["fms_row"]).isin(C.FMS_DONE_STATUS).to_numpy()
    picked = {name: selected[column].to_numpy(bool) for column, name in SCHEDULERS.items()}
    return dict(potholes=len(selected), done=int(done.sum()), picked={name: dict(repairs=int(p.sum()), done=int((p & done).sum())) for name, p in picked.items()})

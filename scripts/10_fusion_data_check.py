# ---------------------------------------------------------------------------
# IRAT major project | Tier 1 (Detect) | Phase 3, fusion: data check
# 10_fusion_data_check.py
#
# What it does: checks the 14 RoadSens-4M sessions that have video before any
#   fusion run. No model, no scoring, no threshold is set here.
#   Per session:
#     - rows, length (s), sample step (median, share within 0.01 +- 0.0015 s)
#     - IMU columns present; gravity size (should be about 9.81 m/s2)
#     - vertical acceleration = accelerometer . gravity / |gravity|, using the
#       phone's own gravity columns; its 99.9th percentile (m/s2)
#     - how far the phone turned in its mount: largest angle between the
#       10 s mean gravity direction and the session mean (degrees)
#     - pothole and bump events (label rows, same rule as script 06b)
#     - 2 s windows (FUSION_WINDOW_S in config.py) and how many overlap a
#       labelled pothole stretch
#     - path length (km) from the GPS points, one point per second
#   Between sessions: share of the shorter session's 1 s GPS points that lie
#   within ROUTE_NEAR_M (25 m, Assumed) of the other session's path. Sessions
#   linked at ROUTE_SHARE_MIN (0.30, Assumed) or more are one route group; the
#   fusion split then holds out route groups, not single sessions. (H3 cells
#   were tried first: a drive covers only 2 to 11 resolution 9 cells, so two
#   drives that merely meet end to end looked like one route.)
#   Session 99: the combined zip holds only a summary table for it, so its
#   rows are read from the isolated zip (99_combined_with_annotations_and_gis.csv).
#
# Inputs (laptop): data/processed/roadsens4m_check/unpacked/ (from script 06b),
#   data/processed/roadsens4m_check/sessions.csv (06b event counts, for a check).
#
# How to run (laptop, from D:\irat-major, inside .venv):
#     python scripts/10_fusion_data_check.py
#   Needs numpy, pandas. Takes a few seconds.
#
# Expected output in results/phase3_10_fusion_check/: sessions.csv,
#   route_overlap.csv, summary.json. End of run: "RESULT: ALL CHECKS PASSED".
#   Numbers found on 15 Dec 2026 (checks): 14 sessions, 2,918.8 s of driving,
#   sample step 0.01 s in every session.
# Paste back: the block from SUMMARY to the end.
# ---------------------------------------------------------------------------
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config  # noqa: E402

CHECK_DIR = ROOT / "data" / "processed" / "roadsens4m_check"
UNPACKED = CHECK_DIR / "unpacked"
COMBINED = UNPACKED / "combined" / "Combined CSV with GIS and Weather Data" / "Road Anomalies" / "Road Anomalies"
ISOLATED = UNPACKED / "isolated" / "Isolated Data" / "Road Anomalies" / "87-103-GIS-integrated"
OUT = ROOT / "results" / "phase3_10_fusion_check"

ACC = ["accelerometer_x", "accelerometer_y", "accelerometer_z"]
GRAV = ["gravity_x", "gravity_y", "gravity_z"]
NEEDED = ["seconds_elapsed", *ACC, *GRAV, "location_latitude", "location_longitude", "annotation_text"]
STEP_S = 0.01                  # RoadSens-4M row step
STEP_TOL_S = 0.0015
GRAVITY_MS2 = 9.81
GRAVITY_TOL_MS2 = 0.2
TURN_BLOCK_S = 10.0            # block length for the "phone turned in its mount" check
MIN_GRAVITY_MS2 = 1.0          # below this the gravity vector is not usable (no division)
# Numbers found on 15 Dec 2026 (checks only, not results)
EXPECTED_SESSIONS = 14
EXPECTED_TOTAL_S = 2918.8
EARTH_M = 6371000.0
GPS_STEP_S = 1.0             # path points kept for the route test

# script 06b owns the event rule; reuse it so both scripts count the same way
_spec = importlib.util.spec_from_file_location("rs06b", ROOT / "scripts" / "06b_roadsens_check.py")
rs06b = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs06b)


# ---------------- pure functions (tested in tests/test_fusion_data_check.py) ----------------
def session_file(session, combined=COMBINED, isolated=ISOLATED):
    """Path of a session's 0.01 s rows. Session 99's combined file is only a summary table."""
    if int(session) == 99:
        return isolated / "99-isolated-anomalies" / "99_combined_with_annotations_and_gis.csv"
    return combined / f"{int(session)}.csv"


def vertical_acc(acc, grav, min_g=MIN_GRAVITY_MS2):
    """Acceleration along gravity (m/s2), one value per row: acc . g / |g|.
    Rows whose gravity is shorter than min_g (or missing) give NaN, never a division by zero."""
    acc = np.asarray(acc, dtype=float)
    grav = np.asarray(grav, dtype=float)
    size = np.linalg.norm(grav, axis=1)
    out = np.full(len(acc), np.nan)
    ok = np.isfinite(size) & (size >= min_g)
    out[ok] = (acc[ok] * grav[ok]).sum(axis=1) / size[ok]
    return out


def max_turn_deg(times, grav, block_s=TURN_BLOCK_S):
    """Largest angle (degrees) between any block's mean gravity direction and the whole
    session's mean direction. Large values mean the phone moved in its mount."""
    times = np.asarray(times, dtype=float)
    grav = np.asarray(grav, dtype=float)
    keep = np.isfinite(times) & np.isfinite(grav).all(axis=1)
    times, grav = times[keep], grav[keep]
    if len(times) == 0:
        return float("nan")
    unit = lambda v: v / np.linalg.norm(v) if np.linalg.norm(v) > 0 else v  # noqa: E731
    whole = unit(grav.mean(axis=0))
    block = np.floor((times - times.min()) / block_s).astype(int)
    worst = 0.0
    for b in np.unique(block):
        d = unit(grav[block == b].mean(axis=0))
        cos = float(np.clip(np.dot(d, whole), -1.0, 1.0))
        worst = max(worst, float(np.degrees(np.arccos(cos))))
    return worst


def window_starts(t0, t1, length):
    """Starts of non-overlapping windows that fit fully inside [t0, t1]."""
    if length <= 0:
        raise ValueError("window length must be positive")
    if not (np.isfinite(t0) and np.isfinite(t1)) or t1 - t0 < length:
        return np.array([])
    n = int(np.floor((t1 - t0) / length + 1e-9))
    return t0 + length * np.arange(n)


def windows_hit(starts, length, events):
    """True for each window [s, s + length) that overlaps any event [a, b] (closed)."""
    starts = np.asarray(starts, dtype=float)
    hit = np.zeros(len(starts), dtype=bool)
    for a, b in events:
        hit |= (starts <= b) & (starts + length > a)
    return hit


def path_points(times, lat, lon, step_s=GPS_STEP_S):
    """One GPS point per step_s (the first row in each step), missing points dropped.
    Returns an (n, 2) array of (lat, lon) in degrees."""
    times = np.asarray(times, dtype=float)
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    ok = np.isfinite(times) & np.isfinite(lat) & np.isfinite(lon)
    times, lat, lon = times[ok], lat[ok], lon[ok]
    if len(times) == 0:
        return np.empty((0, 2))
    _, first = np.unique(np.floor((times - times.min()) / step_s), return_index=True)
    return np.column_stack([lat[first], lon[first]])


def to_metres(points, lat0):
    """(lat, lon) degrees -> local (north, east) metres around latitude lat0 (fine over a few km)."""
    p = np.radians(np.asarray(points, dtype=float))
    return np.column_stack([p[:, 0] * EARTH_M, p[:, 1] * EARTH_M * np.cos(np.radians(lat0))])


def path_km(points):
    """Length of the path through the points, in km."""
    if len(points) < 2:
        return 0.0
    m = to_metres(points, float(np.mean(points[:, 0])))
    return float(np.linalg.norm(np.diff(m, axis=0), axis=1).sum() / 1000.0)


def near_share(a, b, near_m):
    """Share of the points in a that lie within near_m of some point in b (0 if a or b is empty)."""
    if len(a) == 0 or len(b) == 0:
        return 0.0
    lat0 = float(np.mean(np.concatenate([a[:, 0], b[:, 0]])))
    ma, mb = to_metres(a, lat0), to_metres(b, lat0)
    hit = np.zeros(len(ma), dtype=bool)
    for i in range(0, len(ma), 500):                     # chunks keep memory small
        d2 = ((ma[i:i + 500, None, :] - mb[None, :, :]) ** 2).sum(axis=2)
        hit[i:i + 500] = d2.min(axis=1) <= near_m ** 2
    return float(hit.mean())


def shared_share(a, b, near_m):
    """Route share between two paths: computed for the shorter one (fewer points) against the other."""
    short, other = (a, b) if len(a) <= len(b) else (b, a)
    return near_share(short, other, near_m)


def route_groups(sessions, pairs, threshold):
    """Sessions linked by a pair share >= threshold end in one group (connected parts).
    pairs: {(s1, s2): share}. Returns {session: group number}, numbered from 1 in session order."""
    parent = {s: s for s in sessions}

    def find(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    for (a, b), share in pairs.items():
        if share >= threshold:
            parent[find(a)] = find(b)
    roots, out = {}, {}
    for s in sorted(sessions):
        r = find(s)
        roots.setdefault(r, len(roots) + 1)
        out[s] = roots[r]
    return out


# ---------------- run ----------------
def main():
    problems = []

    def check(ok, text):
        print(("OK       " if ok else "PROBLEM  ") + text)
        if not ok:
            problems.append(text)
        return ok

    OUT.mkdir(parents=True, exist_ok=True)
    w = config.FUSION_WINDOW_S
    sessions = list(config.FUSION_SESSIONS)
    check(len(sessions) == EXPECTED_SESSIONS, f"{len(sessions)} sessions with video in config.py")
    old = pd.read_csv(CHECK_DIR / "sessions.csv") if (CHECK_DIR / "sessions.csv").exists() else None

    rows, paths = [], {}
    for s in sessions:
        f = session_file(s)
        if not check(f.exists(), f"session {s}: file found ({f.name})"):
            continue
        d = pd.read_csv(f, low_memory=False)
        missing = [c for c in NEEDED if c not in d.columns]
        if not check(not missing, f"session {s}: needed columns present" + (f" (missing {missing})" if missing else "")):
            continue
        d = d.sort_values("seconds_elapsed")
        t = d["seconds_elapsed"].to_numpy(float)
        step = np.diff(t)
        acc, grav = d[ACC].to_numpy(float), d[GRAV].to_numpy(float)
        gsize = np.linalg.norm(grav, axis=1)
        vert = vertical_acc(acc, grav)
        pot = rs06b.runs(t, d["annotation_text"].tolist(), "pothole")
        bump = rs06b.runs(t, d["annotation_text"].tolist(), "bump")
        starts = window_starts(t[0], t[-1], w)
        hit = windows_hit(starts, w, pot)
        pts = path_points(t, d["location_latitude"], d["location_longitude"])
        paths[s] = pts
        rows.append(dict(
            session=s, rows=len(d), length_s=round(t[-1] - t[0], 2),
            step_median_s=round(float(np.median(step)), 4),
            step_ok_share=round(float((np.abs(step - STEP_S) <= STEP_TOL_S).mean()), 4),
            gravity_median=round(float(np.nanmedian(gsize)), 3),
            vert_p999=round(float(np.nanpercentile(np.abs(vert), 99.9)), 2),
            vert_nan_share=round(float(np.isnan(vert).mean()), 4),
            max_turn_deg=round(max_turn_deg(t, grav), 1),
            gps_share=round(float(d["location_latitude"].notna().mean()), 4),
            pothole_events=len(pot), pothole_s=round(sum(b - a for a, b in pot), 2),
            bump_events=len(bump), windows=len(starts), pothole_windows=int(hit.sum()),
            pothole_window_share=round(float(hit.mean()), 4) if len(hit) else float("nan"),
            path_km=round(path_km(pts), 2),
        ))
        r = rows[-1]
        check(abs(r["step_median_s"] - STEP_S) <= STEP_TOL_S and r["step_ok_share"] >= 0.95,
              f"session {s}: rows every {r['step_median_s']} s ({r['step_ok_share']:.1%} within tolerance)")
        check(abs(r["gravity_median"] - GRAVITY_MS2) <= GRAVITY_TOL_MS2, f"session {s}: gravity {r['gravity_median']} m/s2")
        check(r["vert_nan_share"] < 0.01, f"session {s}: vertical acceleration missing on {r['vert_nan_share']:.2%} of rows")
        check(r["gps_share"] > 0.5, f"session {s}: GPS on {r['gps_share']:.1%} of rows")
        check(r["pothole_windows"] <= r["windows"], f"session {s}: pothole windows not above windows")
        check((r["pothole_windows"] > 0) == (r["pothole_events"] > 0),
              f"session {s}: pothole windows only where pothole events exist")
        if old is not None and s in set(old["session"]):
            o = old.loc[old["session"] == s].iloc[0]
            check(int(o["pothole_events"]) == len(pot) and int(o["bump_events"]) == len(bump),
                  f"session {s}: events match script 06b ({len(pot)} pothole, {len(bump)} bump)")

    table = pd.DataFrame(rows)
    pairs, prow = {}, []
    done = sorted(paths)
    for i, a in enumerate(done):
        for b in done[i + 1:]:
            share = shared_share(paths[a], paths[b], config.ROUTE_NEAR_M)
            pairs[(a, b)] = share
            prow.append(dict(session_a=a, session_b=b, share_of_shorter=round(share, 3)))
    groups = route_groups(done, pairs, config.ROUTE_SHARE_MIN)
    table["route_group"] = table["session"].map(groups)
    overlap = pd.DataFrame(prow).sort_values("share_of_shorter", ascending=False)
    table.to_csv(OUT / "sessions.csv", index=False)
    overlap.to_csv(OUT / "route_overlap.csv", index=False)

    total_s = round(float(table["length_s"].sum()), 1)
    check(abs(total_s - EXPECTED_TOTAL_S) < 1.0, f"total driving {total_s} s (15 Dec: {EXPECTED_TOTAL_S})")
    n_groups = table["route_group"].nunique()
    with_pot = table.loc[table["pothole_events"] > 0, "session"].tolist()
    groups_with_pot = table.loc[table["pothole_events"] > 0, "route_group"].nunique()
    check(groups_with_pot >= 3, f"{groups_with_pot} route groups have pothole events (need 3+ to hold any out)")

    summary = dict(
        sessions=len(table), total_s=total_s, windows=int(table["windows"].sum()),
        pothole_windows=int(table["pothole_windows"].sum()),
        pothole_window_share=round(table["pothole_windows"].sum() / max(table["windows"].sum(), 1), 4),
        pothole_events=int(table["pothole_events"].sum()), bump_events=int(table["bump_events"].sum()),
        sessions_with_potholes=with_pot, route_groups=int(n_groups),
        route_groups_with_potholes=int(groups_with_pot),
        top_overlap=overlap.head(5).to_dict("records"), window_s=w, route_near_m=config.ROUTE_NEAR_M, route_share_min=config.ROUTE_SHARE_MIN,
        largest_session_share_of_pothole_windows=round(
            table["pothole_windows"].max() / max(table["pothole_windows"].sum(), 1), 3),
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=int))

    print("\nSUMMARY")
    cols = ["session", "length_s", "pothole_events", "bump_events", "windows", "pothole_windows",
            "vert_p999", "max_turn_deg", "path_km", "route_group"]
    print(table[cols].to_string(index=False))
    print(f"\nTotal: {summary['windows']} windows of {w} s, {summary['pothole_windows']} on a pothole stretch "
          f"({summary['pothole_window_share']:.1%}); {summary['pothole_events']} pothole events in "
          f"{len(with_pot)} sessions; largest session holds {summary['largest_session_share_of_pothole_windows']:.0%} "
          f"of pothole windows.")
    print(f"Route groups (share >= {config.ROUTE_SHARE_MIN} within {config.ROUTE_NEAR_M:.0f} m): {n_groups} ({groups_with_pot} with potholes)")
    print("Most shared pairs:")
    print(overlap.head(5).to_string(index=False))
    print("RESULT: " + ("ALL CHECKS PASSED" if not problems else "look at the PROBLEM lines"))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

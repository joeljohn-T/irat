# ---------------------------------------------------------------------------
# IRAT major project | Phase 4 (simulator and map), step 0 | Tier 2 | script 16
#
# WHAT IT DOES
#   Turns the measured false tracks into a false alarm rate PER KM for the map
#   (design approved 16 Dec 2026, currenttask section 2a).
#   1. Distance driven, from each session's phone GPS (1 s fixes, haversine; steps
#      faster than MAX_KMH dropped and counted):
#      - good road: sessions 88, 92, 100, whole video (last frame time from
#        frames_11.csv). G1 lies inside session 100, so it is not added again.
#      - test clips X1 to X6 (data/reference/tracking_clips.csv).
#   2. False tracks:
#      - good road: tracks in results/phase3_12_tracks/tracks_12.csv for 88, 92,
#        100 (3 tracks). Verdicts from data/reference/goodroad_track_checks.csv
#        (script 06f eye check). If that file is missing or a verdict is blank,
#        the rate is shown both ways (all false / none false).
#      - X1 to X6: 40 false tracks (script 06 run 2, 14 Dec 2026) = pessimistic end.
#   3. Rate r per km with a one-sided 95% Poisson upper bound, and the chance of a
#      false alarm on one pass through a cell, q = 1 - exp(-r x L), for an
#      illustration L = H3 hexagon width (flat side to flat side) at res 8/9/10.
#      In the simulator L is the real route length inside each cell.
#   No video is read here.
#
# HOW TO RUN (laptop, D:\irat-major, inside .venv)
#   python scripts\16_false_alarm_rate.py
#
# EXPECTED
#   Good road about 5.7 km (88: 1.56, 92: 1.45, 100: 2.72), X1-X6 about 2.8 km,
#   0 dropped GPS steps; without verdicts: good road 0 to 0.52 false alarms per km
#   (upper 95% 0.52 to 1.35), X1-X6 about 14 per km; then ALL CHECKS PASSED.
#   Output: results\phase4_16_false_alarms\ (distance_16.csv, rates_16.csv,
#   summary_16.json).
#
# PASTE BACK
#   Everything from "SUMMARY" to the end.
# ---------------------------------------------------------------------------
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config  # noqa: E402

CHECK = config.PROCESSED / "roadsens4m_check"
SENSOR_DIR = CHECK / "unpacked" / "combined" / "Combined CSV with GIS and Weather Data" / "Road Anomalies" / "Road Anomalies"
FRAMES_11 = CHECK / "11" / "phase3_11" / "frames_11.csv"
TRACKS_12 = config.RESULTS / "phase3_12_tracks" / "tracks_12.csv"
CLIPS = config.REFERENCE / "tracking_clips.csv"
VERDICTS = config.REFERENCE / "goodroad_track_checks.csv"
OUT = config.RESULTS / "phase4_16_false_alarms"

GOOD_SESSIONS = (88, 92, 100)               # good-road candidates (06d GOOD_POOL)
TEST_CLIPS = ("X1", "X2", "X3", "X4", "X5", "X6")
FALSE_TRACKS_X = 40                         # [Measured] script 06 run 2, X1-X6 (plan.md, Phase 2)
MAX_KMH = 120.0                             # [Assumed] faster GPS steps are jumps, dropped
EARTH_R_M = 6371008.8
CONF = 0.95                                 # one-sided Poisson bound
# H3 average hexagon edge length in km (H3 resolution table); width = edge x sqrt(3)
H3_EDGE_KM = {8: 0.461354684, 9: 0.174375668, 10: 0.065907807}
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


# ---------------- pure functions (tested in tests/test_false_alarm_rate.py) ----------------
def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_R_M * math.asin(math.sqrt(min(1.0, a)))


def per_second(rows, start, end):
    """rows: (t, lat, lon). Last fix in each whole second of [start, end]; rows with a missing value skipped.
    Returns [(second, lat, lon)] sorted by second."""
    if end < start:
        raise ValueError("window ends before it starts")
    out = {}
    for t, lat, lon in rows:
        if t is None or lat is None or lon is None or not start <= t <= end:
            continue
        out[int(math.floor(t))] = (lat, lon)
    return [(s, *out[s]) for s in sorted(out)]


def distance_km(fixes, max_kmh=MAX_KMH):
    """Sum of steps between consecutive fixes; a step faster than max_kmh is dropped.
    Returns (km, dropped steps)."""
    km, dropped = 0.0, 0
    for (s1, a1, o1), (s2, a2, o2) in zip(fixes, fixes[1:]):
        dt = s2 - s1
        if dt <= 0:
            raise ValueError("fixes must be in time order, one per second")
        m = haversine_m(a1, o1, a2, o2)
        if m / dt * 3.6 > max_kmh:
            dropped += 1
            continue
        km += m / 1000.0
    return km, dropped


def poisson_cdf(k, lam):
    """P(X <= k) for X ~ Poisson(lam)."""
    if k < 0:
        return 0.0
    if lam == 0:
        return 1.0
    term = math.exp(-lam)
    total = term
    for i in range(1, k + 1):
        term *= lam / i
        total += term
    return min(1.0, total)


def poisson_upper(k, conf=CONF):
    """One-sided upper bound on the Poisson mean after k events: P(X <= k | lam) = 1 - conf.
    k = 0 gives -ln(1 - conf) (2.996 for 95%, the rule of three)."""
    if k < 0 or not 0 < conf < 1:
        raise ValueError("k >= 0 and 0 < conf < 1")
    lo, hi = 0.0, max(10.0, 10.0 * (k + 1))
    for _ in range(200):
        mid = (lo + hi) / 2
        if poisson_cdf(k, mid) > 1 - conf:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def rate(k, km, conf=CONF):
    """(point rate per km, upper bound per km). km must be positive."""
    if km <= 0:
        raise ValueError("distance must be positive")
    return k / km, poisson_upper(k, conf) / km


def q_pass(r_per_km, length_km):
    """Chance of at least one false alarm on one pass of length_km: 1 - exp(-r x L)."""
    if r_per_km < 0 or length_km < 0:
        raise ValueError("rate and length must not be negative")
    return 1.0 - math.exp(-r_per_km * length_km)


def hex_width_km(res):
    return H3_EDGE_KM[res] * math.sqrt(3)


def count_false(verdicts, n_tracks):
    """verdicts: list of 'false'/'sure'/'unsure'/'' for the tracks. Returns (low, high) false counts:
    blanks and 'unsure' count as not false for low and false for high."""
    if len(verdicts) != n_tracks:
        raise ValueError("one verdict per track")
    bad = [v for v in verdicts if v not in ("false", "sure", "unsure", "")]
    if bad:
        raise ValueError(f"unknown verdicts {bad}")
    low = sum(v == "false" for v in verdicts)
    high = low + sum(v in ("unsure", "") for v in verdicts)
    return low, high


# ---------------- files ----------------
def read_gps(session):
    path = SENSOR_DIR / f"{session}.csv"
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                rows.append((float(r["seconds_elapsed"]), float(r["location_latitude"]), float(r["location_longitude"])))
            except (ValueError, TypeError):
                continue
    return rows


def last_frame_t(session):
    last = None
    with open(FRAMES_11, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["session"]) == session:
                last = float(r["t"])
    return last


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def main():
    for p in (SENSOR_DIR, FRAMES_11, TRACKS_12, CLIPS):
        check(p.exists(), f"input {p.relative_to(ROOT)}")
    if problems:
        print("RESULT: look at the PROBLEM lines")
        return
    dist = []
    for s in GOOD_SESSIONS:
        end = last_frame_t(s)
        check(end is not None, f"session {s}: frame times in frames_11.csv")
        fixes = per_second(read_gps(s), 0.0, end or 0.0)
        km, dropped = distance_km(fixes)
        dist.append(dict(part="good_road", name=f"S{s}", session=s, start_s=0.0, end_s=end, fixes=len(fixes),
                         km=round(km, 4), dropped_steps=dropped, mean_kmh=round(km / (end / 3600), 1) if end else ""))
    clips = {r["clip"]: r for r in csv.DictReader(open(CLIPS, encoding="utf-8"))}
    for c in TEST_CLIPS:
        r = clips[c]
        s, a, b = int(r["session"]), float(r["start_s"]), float(r["end_s"])
        fixes = per_second(read_gps(s), a, b)
        km, dropped = distance_km(fixes)
        dist.append(dict(part="test_clip", name=c, session=s, start_s=a, end_s=b, fixes=len(fixes),
                         km=round(km, 4), dropped_steps=dropped, mean_kmh=round(km / ((b - a) / 3600), 1)))
    for d in dist:
        check(d["fixes"] >= 0.9 * ((d["end_s"] or 0) - d["start_s"]), f"{d['name']}: {d['fixes']} GPS seconds "
              f"for {(d['end_s'] or 0) - d['start_s']:.0f} s")
        check(d["km"] > 0, f"{d['name']}: {d['km']:.3f} km, {d['dropped_steps']} steps dropped")

    tracks = [r for r in csv.DictReader(open(TRACKS_12, encoding="utf-8")) if int(r["session"]) in GOOD_SESSIONS]
    check(len(tracks) == 3, f"good-road tracks in tracks_12.csv: {len(tracks)} (3 expected)")
    verdict = {}
    if VERDICTS.exists():
        for r in csv.DictReader(open(VERDICTS, encoding="utf-8")):
            verdict[(int(r["session"]), int(r["track"]))] = r["verdict"].strip().lower()
    v = [verdict.get((int(t["session"]), int(t["track"])), "") for t in tracks]
    low, high = count_false(v, len(tracks))
    km_good = sum(d["km"] for d in dist if d["part"] == "good_road")
    km_x = sum(d["km"] for d in dist if d["part"] == "test_clip")
    km_100 = next(d["km"] for d in dist if d["session"] == 100 and d["part"] == "good_road")

    cases = [("session 100 only (0 tracks)", 0, km_100),
             ("good road, false = low", low, km_good),
             ("good road, false = high", high, km_good),
             ("X1-X6 pessimistic", FALSE_TRACKS_X, km_x)]
    rows = []
    for name, k, km in cases:
        r, up = rate(k, km)
        row = dict(case=name, false_tracks=k, km=round(km, 3), r_per_km=round(r, 4), upper95_per_km=round(up, 4))
        for res in (8, 9, 10):
            row[f"q_res{res}"] = round(q_pass(r, hex_width_km(res)), 4)
            row[f"q_upper_res{res}"] = round(q_pass(up, hex_width_km(res)), 4)
        rows.append(row)
    write_csv(OUT / "distance_16.csv", dist)
    write_csv(OUT / "rates_16.csv", rows)
    d_res9 = config.H3_RESOLUTION
    (OUT / "summary_16.json").write_text(json.dumps(dict(
        verdicts={f"{t['session']}-{t['track']}": x or "not checked" for t, x in zip(tracks, v)},
        km_good=round(km_good, 3), km_test_clips=round(km_x, 3), rates=rows, max_kmh=MAX_KMH, conf=CONF,
        hex_width_km={r: round(hex_width_km(r), 4) for r in (8, 9, 10)}, problems=problems,
        labels="distances and track counts Measured; verdicts by eye; MAX_KMH and straight-crossing L Assumed"),
        indent=2))

    print("\nSUMMARY (16)  false alarm rate per km for the Phase 4 map")
    for d in dist:
        print(f"{d['name']:<5} {d['part']:<9} {d['start_s']:>6}-{d['end_s']:<8} {d['km']:>6.3f} km  "
              f"{d['mean_kmh']:>5} km/h  dropped {d['dropped_steps']}")
    print(f"good road {km_good:.3f} km, X1-X6 {km_x:.3f} km")
    print("verdicts: " + ", ".join(f"{t['session']}-{t['track']} {x or 'not checked'}" for t, x in zip(tracks, v)))
    print(f"{'case':<30} {'k':>3} {'km':>6} {'r/km':>7} {'up95/km':>8} {'q res9':>7} {'q up res9':>9}")
    for r in rows:
        print(f"{r['case']:<30} {r['false_tracks']:>3} {r['km']:>6} {r['r_per_km']:>7} {r['upper95_per_km']:>8} "
              f"{r[f'q_res{d_res9}']:>7} {r[f'q_upper_res{d_res9}']:>9}")
    print(f"q uses a straight crossing of one hexagon width (res 9: {hex_width_km(9):.3f} km) [Assumed]")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

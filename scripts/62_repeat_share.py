import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import repeats as R
from irat.label_files import FileProblem, read_table, sha256_text, write_table

LABELS = [C.REFERENCE / f"false_alarm_labels_{i}.csv" for i in (1, 2)]
KEY = C.REFERENCE / "false_alarm_key.csv"
PVS = C.REFERENCE / "pvs_repeat_labels.csv"
TRACKS = C.RESULTS / "phase8_45_demo" / "tracks.csv"
OUT = C.RESULTS / "phase9_62_repeats"
PARTNER = {3: 6, 6: 9, 9: 3}
NEAR_M = 20.0
MAP_SHARE = 0.05
LIMIT_RATE = MAP_SHARE * C.RATE_FIXED_P
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def part_a():
    key = read_table(KEY, ["item", "clip", "track"])
    items = [r["item"] for r in key]
    saved = {(r["clip"], r["track"]) for r in read_table(C.RO_RESULTS / "tracks_59.csv", ["setting", "clip", "track", "kind"]) if r["setting"] == "setting 1" and r["kind"] == "false"}
    check({(r["clip"], r["track"]) for r in key} == saved, f"the {len(items)} labelled items are the {len(saved)} false alarms of script 59")
    both = []
    for path in LABELS:
        labels, bad = R.read_labels(read_table(path, R.LABEL_FIELDS), items, path.name)
        if bad:
            raise FileProblem("\n  ".join(bad))
        both.append(labels)
    one, two = both
    final = R.join_labels(one, two)
    count = Counter(final.values())
    n, top = len(items), len(items) - count["passing"]
    rows = [dict(item=i, object_1=one[i]["object"], object_2=two[i]["object"], kind_1=one[i]["kind"], kind_2=two[i]["kind"], final=final[i]) for i in items]
    write_table(OUT / "labels_62.csv", rows, list(rows[0]))
    return dict(items=n, fixed=count["fixed"], passing=count["passing"], cannot_tell=count["cannot tell"], same_kind=sum(r["kind_1"] == r["kind_2"] for r in rows), same_object=sum(r["object_1"] == r["object_2"] for r in rows),
                kappa=R.kappa([(r["kind_1"], r["kind_2"]) for r in rows]), ceiling=top / n, ceiling_upper=R.upper_limit(top, n))


def drives():
    path = C.PROCESSED / "demo" / "pvs3_track.csv.gz"
    if not path.exists():
        raise FileProblem(f"{path} is missing. It comes from  scripts\\42_pvs_demo_files.py")
    tracks = read_table(TRACKS, ["drive", "track", "lat", "lon", "surface"])
    lat0, lon0 = (float(np.mean([float(r[k]) for r in tracks])) for k in ("lat", "lon"))
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        route = [(float(r["lat"]), float(r["lon"])) for r in csv.DictReader(f)]
    xy = R.to_metres([float(r["lat"]) for r in tracks], [float(r["lon"]) for r in tracks], lat0, lon0)
    s, length = R.along(xy, R.to_metres(*zip(*route), lat0, lon0))
    return [dict(drive=int(r["drive"]), track=int(r["track"]), dirt=r["surface"] == "dirt", xy=p, s=float(a)) for r, p, a in zip(tracks, xy, s)], length


def part_b():
    tracks, length = drives()
    labels = {(int(r["drive"]), int(r["track"])): r for r in read_table(PVS, ["drive", "track", "class", "same_spot", "nearest_on_partner", "distance_m", "same_object"])}
    paved = [t for t in tracks if not t["dirt"]]
    check({(t["drive"], t["track"]) for t in paved} == set(labels), f"the {len(labels)} labelled detections are the {len(paved)} paved ones of script 45")
    rows = []
    for t in paved:
        lab = labels[(t["drive"], t["track"])]
        other = [o for o in tracks if o["drive"] == PARTNER[t["drive"]]]
        gap = [float(np.hypot(*(o["xy"] - t["xy"]))) for o in other]
        near = min(gap)
        rows.append(dict(drive=t["drive"], track=t["track"], kind=lab["class"], spot=lab["same_spot"] or f"{t['drive']}-{t['track']}", partner=PARTNER[t["drive"]], nearest_track=other[int(np.argmin(gap))]["track"],
                         distance_m=round(near, 1), candidate=near <= NEAR_M, returned=near <= NEAR_M and lab["same_object"] == "yes"))
    check(all(r["candidate"] == bool(labels[(r["drive"], r["track"])]["same_object"]) for r in rows), "every detection within 20 m was judged by eye, and no other")
    write_table(OUT / "pvs_62.csv", rows, list(rows[0]))
    false = [r for r in rows if r["kind"] == "false alarm"]
    spots = {r["spot"] for r in false}
    back = {r["spot"] for r in false if r["returned"]}
    dirt = {}
    for a, b in PARTNER.items():
        one, two = [t["s"] for t in tracks if t["drive"] == a and t["dirt"]], [t["s"] for t in tracks if t["drive"] == b]
        dirt[f"{a} to {b}"] = dict(tracks=len(one), near=R.matches(one, two, NEAR_M), by_luck=round(R.by_luck(one, two, NEAR_M, length), 1))
    k, n = len(back), len(spots)
    low, high = R.lower_limit(k, n), R.upper_limit(k, n)
    return dict(paved=len(rows), false_alarms=len(false), spots=n, candidates=sum(r["candidate"] for r in rows), returned=k, rate=k / n, rate_low=low, rate_high=high, dirt=dirt,
                verdict="REPEATS SHOWN" if low > LIMIT_RATE else "RARE ENOUGH" if high < LIMIT_RATE else "UNDECIDED")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        a, b = part_a(), part_b()
    except FileProblem as e:
        sys.exit(f"STOP: {e}")
    p = C.RATE_FIXED_P
    span = dict(low=R.share_of(b["rate_low"], p), middle=R.share_of(b["rate"], p), high=a["ceiling_upper"], high_part_b_only=R.share_of(b["rate_high"], p))
    need = R.zero_returns_needed(LIMIT_RATE)
    files = LABELS + [KEY, PVS, TRACKS]
    out = dict(script="62", label="Measured by eye; the chance that a fixed spot fools a pass is Assumed", fixed_spot_chance=p, limit_rate=LIMIT_RATE, part_a=a, part_b=b, share_range=span, zero_returns_needed=need, inputs_sha256={f.name: sha256_text(f) for f in files}, problems=problems)
    (OUT / "summary_62.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSUMMARY (62)  do false alarms repeat at the same spot?")
    print(f"Part A [Measured by eye]: {a['fixed']} fixed, {a['passing']} passing, {a['cannot_tell']} cannot tell, of {a['items']}; same class {a['same_kind']}, same word {a['same_object']}, kappa {a['kappa']:.2f}")
    print(f"  ceiling {a['ceiling']:.0%}, upper limit {a['ceiling_upper']:.0%}")
    print(f"Part B [Measured by eye]: {b['false_alarms']} false alarms at {b['spots']} spots, {b['candidates']} with a detection within {NEAR_M:.0f} m, {b['returned']} came back")
    print(f"  return rate {b['rate']:.0%}, limits {b['rate_low']:.0%} to {b['rate_high']:.0%}; the map needs at most {LIMIT_RATE:.1%}")
    for k, d in b["dirt"].items():
        print(f"  dirt road, drive {k}: {d['near']} of {d['tracks']} within {NEAR_M:.0f} m, {d['by_luck']} by luck")
    print(f"VERDICT: {b['verdict']}")
    print(f"Share at fixed spots for the simulator: low {span['low']:.0%}, middle {span['middle']:.0%}, high {span['high']:.0%} (Part B alone: {span['high_part_b_only']:.0%})")
    print(f"To show that repeats are rare: 0 returns in at least {need} false alarms")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

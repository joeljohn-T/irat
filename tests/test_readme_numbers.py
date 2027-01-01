import json
import re
from pathlib import Path

import pandas as pd
import pytest

from irat import dash as D

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
LIMITS = "phase9_65_claim_limits"


def table(name):
    return pd.read_csv(ROOT / "results" / name)


def said(text):
    assert text in README, text


def line_with(text):
    found = [line for line in README.splitlines() if text in line]
    assert len(found) == 1, text
    return found[0]


def test_detector_scores_and_speed():
    t = table("phase2_comparison/test_results.csv").set_index("model")["map50"]
    said(f"YOLOv8s {t['yolov8s']:.1f}, YOLO11s {t['yolo11s']:.1f}, RT-DETR-l {t['rtdetr-l']:.1f}")
    s = table("phase2_comparison/speed.csv").set_index("model")["fps"]
    said(f"{s['yolo11s']:.0f} images a second against {s['rtdetr-l']:.0f}")


def test_the_split_limit_stands_beside_the_scores():
    r = table("phase9_71b_same_road/run2_counts_71b.csv").set_index(["part", "other_part"]).loc[("test", "train")]
    assert r["byte_identical"] == 0 and r["images"] > 0
    row = line_with("mAP@0.5 on")
    assert f"on {r['images']:.0f} test images" in row and "likely too high for new roads" in row
    assert f"at least {r['same_road'] / r['images']:.0%} of the test images ({r['same_road']:.0f} of {r['images']:.0f}) show a stretch of road that is also in training" in row


def test_one_drive_past():
    t = table("phase8_59_ordinary_roads/rates_59.csv")
    r = D.one_row(t[t["table"] == "windows"], setting="setting 1", rate="hit rate, sure")
    said(f"{r['value']:.0%} of the clear potholes ({r['top']:.0f} of {r['bottom']:.0f})")
    c = D.one_row(table(f"{LIMITS}/detect_chance_65.csv"), test="script 59, setting 1")
    said(f"would match {c['chance_rate']:.0%}")
    good, worn = D.road_kind_rates(table(f"{LIMITS}/detect_road_kind_65.csv"))
    said(f"{good:.1f} per km on good roads, {worn:.1f} per km on worn roads")


def test_tracking_counts():
    t = table("phase2_06_run3/clips_06.csv")
    t = t[t["use"] == "test"]
    assert len(t) == 6
    said(f"{t['baseline_count'].sum():,} boxes became {t['tracks'].sum()} tracks")
    said(f"{t['caught_sure'].sum()} of the {t['sure'].sum()} clear potholes")


def test_motion_sensor_and_size():
    f = table("phase3_13_fusion/scores_13.csv")
    f = f[f["scope"] == "all sessions"].set_index("arm")["f1"]
    assert f["weighted"] <= f["camera"]
    said(f"F1 {f['weighted']:.2f} with it, {f['camera']:.2f} without")
    t = table("phase9_68_severity_fusion/results_68.csv")
    close = D.one_row(t, part="PothRGBD, 616 px, bursts resampled", what="Spearman, size against depth")
    dashcam = D.one_row(t, part="CARD, whole drives resampled", what="Spearman, size against depth")
    said(f"wider potholes are deeper (rank correlation {close['value']:.2f})")
    assert dashcam["low"] < 0 < dashcam["high"]


def test_map_at_the_same_false_alarm_level():
    t = table("phase9_60_fair_baselines/methods_60.csv")
    said(f"never finds {D.fair_metric(t, 'map', 'detect_route_never'):.0%} of the potholes on bus routes, the earlier project's zone method {D.fair_metric(t, 'B1', 'detect_route_never'):.0%}")


def test_map_with_photo_checks():
    t = table(D.MIXED_FILE)
    r, fooled = D.mixed_road_map(t), D.mixed_road_map(t, "repeat")
    said(f"flags {r['found_share']:.0%} of the days a cell holds a pothole and {r['false_share']:.0%} of the days it does not")
    said(f"road length finds {r['rule_found']:.0%}")
    said(f"becomes {fooled['false_share']:.1%}")


def test_map_on_chicago_records():
    t = table("phase9_57_chicago_replay/methods_57.csv")
    t = t[(t["world"] == "cap_180_fixed50") & (t["method"] == "M3") & (t["checks"] == 100) & (t["error"] == 0.1) & (t["source"] == "own") & (t["passes_per_route"] == 5)]
    assert sorted(t["year"]) == [2022, 2023, 2024] and (t["status"] == "scored").all()
    said(f"finds {t['found_share'].min():.0%} to {t['found_share'].max():.0%} of the pothole days with {t['false_share'].min():.0%} to {t['false_share'].max():.0%} false flags")


def test_prediction():
    c = table(f"{LIMITS}/predict_scores_65.csv").set_index("model")["ap"]
    said(f"score {c['B3']:.2f} against {c['B1_mean12']:.2f} for a 12-month average. A simple seasonal rule also scores {c['seasonal rule, 18 months']:.2f}")
    b = table(f"{LIMITS}/transfer_scores_65.csv").set_index("model")["spearman"]
    said(f"{b['Chicago']:.2f} against {b['B0']:.2f} for last month's count. A 12-month average scores {b['B1_mean12']:.2f}")


def test_repair_plan():
    g = table("phase6_33_schedule/grid_33.csv")
    g = g[g["central"]].set_index("scheduler")
    plan, ranked = g.loc["OR-Tools CP-SAT"], g.loc["ranked list"]
    said(f"repairs {plan['repaired']:,} potholes instead of {ranked['repaired']:,} and scores {plan['total_score'] / ranked['total_score'] - 1:.0%} more")
    said(f"within {100 * table(f'{LIMITS}/decide_simple_rule_65.csv')['short_of_cpsat'].max():.2f}% of the solver")
    d = json.loads((ROOT / "results" / "phase8_69_page_facts" / "summary_69.json").read_text())["repairs"]["picked"]["OR-Tools CP-SAT"]
    assert d["repairs"] == plan["repaired"] > 0
    said(f"already marked {d['done'] / d['repairs']:.0%} of the picked potholes as done")


def test_fairness():
    s = table(D.COVERAGE_FILE).set_index("group")["share"]
    said(f"{s['arterial']:.0%} of main road length, {s['sub_arterial']:.0%} of medium roads and {s['other']:.0%} of small roads")
    city = D.rerun_main(table(D.RERUN_FILES["city"])).set_index(["placement", "mode"])
    assert {round(city.loc[(p, "C0"), "known"], 2) for p in ("P1", "P2")} == {0.05}
    said("Complaints reveal 5% of potholes before repair")
    spot = [city.loc[(p, "F0"), "known_spot"] for p in ("P1", "P2")]
    said(f"confirm {min(spot):.0%} to {max(spot):.0%} at their own spot")
    gap = {p: D.rerun_gap_rows(table(D.RERUN_FILES["tests"]), p).set_index("test")["verdict"]["T1 F0 minus C0"] for p in ("P1", "P2")}
    assert gap == dict(P1="FIXES", P2="INCONCLUSIVE")
    said("yes in one layout, not clear in the other")


@pytest.mark.parametrize("name", sorted(p.name for p in (ROOT / "images").glob("*.png")))
def test_every_picture_is_used(name):
    said(f"](images/{name})")


def test_every_picture_and_folder_named_in_the_readme_exists():
    for path in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", README):
        assert (ROOT / path).is_file(), path
    folders = README.split("## Folders")[1].split("| Scripts | Step |")[0]
    for path in re.findall(r"^\| `([^`]+)` \|", folders, flags=re.M):
        assert (ROOT / path).is_dir(), path


def test_every_script_group_in_the_readme_exists():
    rows = README.split("| Scripts | Step |")[1].split("\n\n")[0]
    laptop = {p.name.split("_")[0] for p in (ROOT / "scripts").glob("*.py")}
    kaggle = {p.name.split("_")[0] for p in (ROOT / "scripts" / "kaggle").glob("*.py")}
    names = [n for first in re.findall(r"^\| (`.+?) \|", rows, flags=re.M) for n in re.findall(r"`([^`]+)`", first)]
    assert len(names) > 40
    for n in names:
        assert n.replace("kaggle/", "") in laptop | kaggle, n


def test_the_effect_of_shared_roads():
    g = table("phase9_72_road_effect/gaps_72.csv").set_index("group").loc["all test images"]
    row = line_with("Training on road that is also in the test images")
    assert g["low"] > 0 and f"by about {g['gap']:.1f} points (95% interval {g['low']:.1f} to {g['high']:.1f})" in row
    said(f"put the gain at about {g['gap']:.1f} points")
    s = table("phase9_72_road_effect/scores_72.csv")
    s = s[s["weights"] == "best"]
    size = json.loads((ROOT / "results" / "phase9_72_road_effect" / "summary_72.json").read_text())["train_sets"]
    assert {x["images"] for x in size} == {3522} and len({x["seed"] for x in size}) == 2 and "3,522 images" in row and "compared in two runs" in row
    mean = s.groupby("train_set")[["ap50_alligator_crack", "ap50_pothole"]].mean()
    more = mean.loc["random"] - mean.loc["separated"]
    assert more["ap50_alligator_crack"] > 0 > more["ap50_pothole"]
    assert "raises the scores is not known" not in README


def test_the_label_check():
    r = json.loads((ROOT / "results" / "phase9_73_label_check" / "result_73.json").read_text())
    a, blind = r["rates"]["all"], r["blind_wrong_labels"]["wrong_share"]
    row = line_with("of the validation labels are wrong")
    assert f"About {a['wrong_share']:.0%} to {blind:.0%} of the validation labels" in row and f"gave the {blind:.0%}" in row
    photos = json.loads((ROOT / "results" / "phase9_73_label_check" / "summary_73.json").read_text())["photos"]
    assert f"In {photos} random photos, {a['wrong']} of {a['labels']} labels were wrong, {a['missing']} damaged places had no label and {a['unsure']} labels could not be judged" in row
    assert "one judge" in row


def test_the_measured_complaint_gap():
    g = table("phase7_36_measured/gaps_36.csv")
    g = g[g["trait"] == "sc_st_share"].set_index("measure")
    r = g.loc["underreport_ratio"]
    assert r["verdict"] == "GAP" and r["hi"] < 0 and r["holm_p"] < 0.05
    row = line_with("Wards with a higher SC/ST share complain less")
    assert f"on average {1 - r['fifths_ratio']:.0%} fewer complaints per pothole" in row
    assert f"(ratio {r['fifths_ratio']:.2f}, 95% interval {r['fifths_lo']:.2f} to {r['fifths_hi']:.2f})" in row and row.endswith("| Measured |")
    assert g.loc["complaints_per_1000", "verdict"] == "NO GAP FOUND"
    said("Per 1,000 residents, no gap was found")
    near = table("phase7_36_measured/moran_36.csv").set_index("variable").loc["underreport_ratio"]
    assert near["I"] > 0 and near["p"] < 0.05
    said("Neighbouring wards are alike, so the interval is probably too narrow")


def test_the_complaint_gap_from_the_ward_table():
    path = ROOT / "data" / "processed" / "fairness" / "wards_35.csv"
    if not path.exists():
        pytest.skip("the ward table of script 35 is not on this computer")
    w = pd.read_csv(path)
    w = w[w["fms_potholes"] > 0].sort_values("sc_st_share", kind="stable")
    k = round(len(w) / 5)
    lowest, highest = w.head(k), w.tail(k)
    each = [(x["complaints_2022"] / x["fms_potholes"]).mean() for x in (highest, lowest)]
    total = [x["complaints_2022"].sum() / x["fms_potholes"].sum() for x in (highest, lowest)]
    assert each[1] > 0 and total[1] > 0
    row = line_with("Wards with a higher SC/ST share complain less")
    assert f"on average {1 - each[0] / each[1]:.0%} fewer" in row
    assert f"instead of averaging the wards gives {1 - total[0] / total[1]:.0%} fewer" in row

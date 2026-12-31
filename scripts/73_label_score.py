import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import label_check as L

KEYS = ROOT / "results" / "phase9_73_label_check"
VERDICTS = ROOT / "data" / "reference"
OUT = ROOT / "results" / "phase9_73_label_check"


def percent(v):
    return "  n/a" if v != v else f"{100 * v:5.1f}"


def run(keys, verdicts, out):
    summary = json.loads((keys / "summary_73.json").read_text(encoding="utf-8"))
    photos = L.join_verdicts(L.read_rows(keys / "key_photos_73.csv"), L.read_rows(verdicts / "label_verdicts_photos_73.csv"), "photo")
    labels = L.check_words(L.join_verdicts(L.read_rows(keys / "key_photo_labels_73.csv"), L.read_rows(verdicts / "label_verdicts_labels_73.csv"), "label"))
    boxes = L.check_words(L.join_verdicts(L.read_rows(keys / "key_boxes_73.csv"), L.read_rows(verdicts / "label_verdicts_boxes_73.csv"), "box"))
    counts = {(r["source"], r["class"]): int(r["boxes"]) for r in L.read_rows(keys / "counts_73.csv")}

    table = list(L.photo_table(photos, labels).values())
    names = ["wrong_share", "missing_share", "loose_share"]
    groups = {"all": None, **{c: k for k, c in enumerate(L.CLASSES)}}
    result = {g: dict(L.rates(table, k), intervals=L.intervals(table, names, k)) for g, k in groups.items()}
    reply = L.answer(result["all"])
    rough = L.rough_scores(boxes, counts, result["all"], summary["val_labels"])
    blind = dict(wrong_share=L.blind_wrong(boxes, counts), interval=L.blind_interval(boxes, counts))
    sources = {s: {w: L.weighted(boxes, counts, s, (w,)) for w in L.VERDICTS} for s in L.SOURCES}

    checks = [(len(photos) == summary["photos"], f"{len(photos)} photos judged"), (len(labels) == summary["photo_labels"], f"{len(labels)} labels on those photos judged"),
              (len(boxes) == summary["boxes"], f"{len(boxes)} mixed boxes judged"), (all(0 <= v <= 1 for k in ("precision_fixed", "recall_fixed") for v in rough[k]), "corrected scores lie between 0 and 1")]
    print("CHECKS")
    for ok, text in checks:
        print(("OK       " if ok else "PROBLEM  ") + text)

    print("\n\nSUMMARY (73)  THE ANSWER KEY: RDD2022 INDIA, VALIDATION LABELS  [Measured by eye]")
    print(f"{len(photos)} random validation photos. No test photo was opened. Limits fixed before judging [Assumed]: under {L.FEW:.0%} = FEW, {L.MANY:.0%} or more = MANY.")
    print(f"\n{'damage':<17}{'labels':>7}{'wrong %':>9}{'95% interval':>16}{'loose %':>9}{'missing':>9}{'missing %':>11}{'95% interval':>16}")
    for g, r in result.items():
        w, m = r["intervals"]["wrong_share"], r["intervals"]["missing_share"]
        print(f"{g:<17}{r['labels']:>7}{percent(r['wrong_share']):>9}{percent(w[0]) + ' to' + percent(w[1]):>16}{percent(r['loose_share']):>9}{r['missing']:>9}{percent(r['missing_share']):>11}{percent(m[0]) + ' to' + percent(m[1]):>16}")
    a = result["all"]
    print(f"Unsure from the photo: {a['unsure']} of {a['labels']} labels ({percent(a['unsure'] / a['labels']).strip()}%).")
    print(f"If every unsure case counts against the labels: wrong {percent(a['wrong_share_high']).strip()}%, missing {percent(a['missing_share_high']).strip()}%.")
    print(f"\nMIXED BOXES, judged without knowing who drew them, in % (weighted by damage type)\n{'':<12}" + "".join(f"{w:>9}" for w in L.VERDICTS))
    for s, r in sources.items():
        print(f"{s:<12}" + "".join(f"{percent(r[w]):>9}" for w in L.VERDICTS))
    print(f"Wrong labels in this blind set, weighted to all {summary['val_labels']} labels: {percent(blind['wrong_share']).strip()}% (95% interval {percent(blind['interval'][0]).strip()} to {percent(blind['interval'][1]).strip()}).")
    print("\nYOLO11s at 0.30 on validation, all damage types together")
    print(f"  against the labels as they are: precision {percent(rough['precision']).strip()}%, recall {percent(rough['recall']).strip()}%")
    low, high = ([percent(rough[k][i]).strip() for k in ("precision_fixed", "recall_fixed")] for i in (0, 1))
    print(f"  after correcting by eye: precision {low[0]} to {high[0]}%, recall {low[1]} to {high[1]}% (unsure boxes all wrong, or all right): too wide to use")
    print(f"\nANSWER: wrong labels {reply['wrong']}, missing labels {reply['missing']}. Overall: {reply['overall']}.")
    good = all(ok for ok, _ in checks)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result_73.json").write_text(json.dumps(dict(script="73", label="Measured by eye", few=L.FEW, many=L.MANY, answer=reply, rates=result, mixed_boxes=sources, blind_wrong_labels=blind, yolo11s_at_030=rough, checks_passed=good), indent=2), encoding="utf-8")
    print("ALL CHECKS PASSED" if good else "RESULT: look at the PROBLEM lines")
    return reply, result, rough


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--keys", type=Path, default=KEYS)
    p.add_argument("--verdicts", type=Path, default=VERDICTS)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    run(a.keys, a.verdicts, a.out)

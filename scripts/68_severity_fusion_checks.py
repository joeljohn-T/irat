import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import config as C
from irat import post_checks as K

S08 = K.load("s08", "08_pothrgbd_depth.py")
S09 = K.load("s09", "09_severity_grades.py")
CARD = S08.card
OUT = C.RESULTS / "phase9_68_severity_fusion"
LABEL = "post-hoc"
CODE = {g: i for i, g in enumerate(S09.GRADES)}
problems, rows = [], []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text, flush=True)
    if not ok:
        problems.append(text)
    return ok


def same(value, wanted, digits, text):
    return check(round(float(value), digits) == wanted, f"{text}: {value:.{digits}f}, audit {wanted}")


def add(part, what, value, low=float("nan"), high=float("nan"), n=None, kind="Measured"):
    rows.append(dict(part=part, what=what, value=float(value), low=low, high=high, n=n, label=f"{kind}, {LABEL}"))


def kappa_of(t):
    a, b = t["grade_depth_fhwa"].map(CODE).to_numpy(int), t["grade_size_astm"].map(CODE).to_numpy(int)
    return a, b


def link(part, t, groups, name):
    t = t[t["width_mm"].notna()].reset_index(drop=True)
    d, w = t["depth_mm"].to_numpy(float), t["width_mm"].to_numpy(float)
    a, b = kappa_of(t)
    rho, kappa = S09.spearman(d, w), S09.weighted_kappa(a, b)
    add(part, "Spearman, size against depth", rho, *K.group_interval(groups(t), lambda i: S09.spearman(d[i], w[i])), n=len(t))
    add(part, "kappa, size against depth", kappa, *K.group_interval(groups(t), lambda i: S09.weighted_kappa(a[i], b[i])), n=len(t))
    add(part, "exact agreement", (a == b).mean(), n=len(t))
    print(f"         {name}: {len(t)} compared, Spearman {rho:.3f}, kappa {kappa:.3f}, exact {np.mean(a == b):.3f}")
    return rho, kappa, float((a == b).mean())


def card_part():
    t = pd.read_csv(S09.OUT / "card_grades.csv")
    flat = K.flat_level(t["noise_mm"])
    under, thin = int((t["depth_mm"] <= flat).sum()), int((t["depth_mm"] < K.NOISE_CUT * t["noise_mm"]).sum())
    same(np.median(flat), 10.4, 1, "CARD, what flat road reads (mm, median)")
    same(t["depth_mm"].median(), 15.4, 1, "CARD, what the spots read (mm, median)")
    check((len(t), under, thin) == (192, 51, 69), f"CARD: {under} of {len(t)} spots no deeper than flat road, {thin} under 2 x noise")
    add("CARD", "flat road reads, mm", np.median(flat), n=len(t))
    add("CARD", "spots read, mm", t["depth_mm"].median(), n=len(t))
    add("CARD", "share of spots no deeper than flat road", under / len(t), n=len(t))
    add("CARD", "share of spots under 2 x noise", thin / len(t), n=len(t))
    w = t[t["width_mm"].notna()].reset_index(drop=True)
    most = int(w["sequence"].value_counts().iloc[0])
    check(most == 44, f"CARD: {most} of the {len(w)} spots with a width come from one drive")
    add("CARD", "share of spots from one drive", most / len(w), n=len(w))
    by_drive = lambda x: x["sequence"].to_numpy()
    rho, kappa, _ = link("CARD, whole drives resampled", t, by_drive, "CARD")
    same(rho, -0.085, 3, "CARD Spearman as saved by script 09")
    same(kappa, 0.008, 3, "CARD kappa as saved by script 09")
    d, n, s = (w[k].to_numpy(float) for k in ("depth_mm", "noise_mm", "width_mm"))
    add("CARD", "Spearman, noise against size", S09.spearman(n, s), n=len(w))
    for name, deep in ((f"over {K.NOISE_CUT:g} x noise", d > K.NOISE_CUT * n), (f"over {K.FIXED_CUT_MM:g} mm", d > K.FIXED_CUT_MM)):
        x, y = d[deep], s[deep]
        add("CARD, deep spots only", f"Spearman, {name}", S09.spearman(x, y), *S09.bootstrap_ci(S09.spearman, x, y), n=int(deep.sum()))
        add("CARD, deep spots only", f"Spearman, {name}, whole drives resampled", S09.spearman(x, y), *K.group_interval(w["sequence"].to_numpy()[deep], lambda i, x=x, y=y: S09.spearman(x[i], y[i])), n=int(deep.sum()))
    for name, keep in (("noise link kept", True), ("plain shuffle", False)):
        low, high = K.shuffled_interval(d, n, s, K.NOISE_CUT, S09.spearman, keep)
        add("CARD, deep spots only", f"shuffled data, over {K.NOISE_CUT:g} x noise, {name}", float("nan"), low, high)


def drives_part():
    boxes, review = pd.read_csv(S09.CARD_DIR / "boxes.csv"), pd.read_csv(S09.CARD_DIR / "review.csv")
    cameras = pd.read_csv(S09.CARD_DIR / "card_cameras.csv")
    usable = boxes["usable"] & (boxes["spot"] >= 0)
    before, mixed = boxes.loc[usable, "spot"].nunique(), K.mixed_spots(boxes)
    check((before, mixed) == (202, 6), f"CARD as saved: {before} spots before the kerb review, {mixed} mix two drives")
    removed = review.loc[review["verdict"].fillna("").astype(str).str.startswith("remove"), "spot"].astype(int)
    new = boxes.assign(spot=K.spots_per_drive(boxes, CARD.assign_spots, CARD.SAME_SPOT_M))
    check(K.mixed_spots(new) == 0, "CARD per drive: no spot mixes two drives")
    gone = sorted(new.loc[usable & boxes["spot"].isin(removed), "spot"].unique())
    t, _ = S09.card_table(new, pd.DataFrame(dict(spot=gone, verdict="remove")), cameras)
    t = S09.add_grades(t)
    check(len(t) == 198, f"CARD per drive: {len(t)} spots after the kerb review, audit 198")
    same(t["depth_mm"].median(), 15.2, 1, "CARD per drive, median depth (mm)")
    add("CARD, spots per drive", "spots read, mm", t["depth_mm"].median(), n=len(t))
    _, kappa, _ = link("CARD, spots per drive", t, lambda x: x["sequence"].to_numpy(), "CARD per drive")
    same(kappa, 0.009, 3, "CARD per drive, kappa")
    t.to_csv(OUT / "card_spots_per_drive_68.csv", index=False, float_format="%.6g")


def rgbd_rows(saved):
    files = {os.path.basename(p): p for p in S08.find_by_ext(S08.DATA, ".npy")}
    need = saved["depth_file"].unique()
    if set(need) - set(files):
        sys.exit(f"STOP: the PothRGBD depth maps are not in {S08.DATA}. Run script 08 first.")
    rng = np.random.default_rng(K.SEED)
    corner = saved.loc[saved["usable"], ["x1", "y1", "x2", "y2"]].to_numpy(float)
    sizes = corner[:, 2:] - corner[:, :2]
    holes, clear, gaps = [], [], []
    for k, (_, g) in enumerate(saved.groupby("image", sort=False)):
        depth = np.load(files[g["depth_file"].iloc[0]]).astype(np.float32)
        boxes = [tuple(b) for b in g[["x1", "y1", "x2", "y2"]].to_numpy(float)]

        def measure(box, others, fx):
            u, v, pts, _ = S08.crop_points(depth, CARD.grow(box, CARD.RING_FRAC), fx)
            return dict(CARD.measure_box(pts, u, v, box, others), image=g["image"].iloc[0], x1=box[0], y1=box[1], x2=box[2], y2=box[3])

        for i, box in enumerate(boxes):
            others = boxes[:i] + boxes[i + 1:]
            holes.append(dict(measure(box, others, K.FX_NEW), polygon=g["polygon"].iloc[i]))
            if k % 5 == 0 and g["noise_mm"].iloc[i] >= K.MIN_NOISE_MM:
                gaps.append(abs(measure(box, others, K.FX_OLD)["depth_mm"] - g["depth_mm"].iloc[i]))
        clear += [measure(b, boxes, K.FX_NEW) for b in K.clear_boxes(rng, sizes, boxes, K.CLEAR_TRIES, S08.IMAGE_W, S08.IMAGE_H)]
        if (k + 1) % 200 == 0:
            print(f"         {k + 1} pictures measured", flush=True)
    check(max(gaps) < 0.1, f"PothRGBD at {K.FX_OLD:g} px: {len(gaps)} labels measured again, largest difference from the saved file {max(gaps):.3f} mm")
    return pd.DataFrame(holes), pd.DataFrame(clear)


def with_road(t):
    return t[t["usable"].astype(bool) & (t["noise_mm"] >= K.MIN_NOISE_MM)].assign(usable=True)


def rgbd_part():
    wide = K.focal_px(K.FOV_WIDE_DEG, K.SENSOR_W, S08.IMAGE_H / K.SENSOR_H)
    check(abs(wide - K.FX_NEW) < 1, f"PothRGBD focal length for a 640 x 480 cut-out of the wide picture: {wide:.1f} px, {K.FX_NEW:g} used [Assumed]")
    print(f"         height of view: {K.view_deg(S08.IMAGE_H, K.FX_OLD):.1f} degrees at {K.FX_OLD:g} px, {K.view_deg(S08.IMAGE_H, K.FX_NEW):.1f} at {K.FX_NEW:g} px")
    saved = pd.read_csv(S08.OUT / "spots.csv")
    by_burst = lambda x: K.bursts(x["image"].tolist())
    old = S09.add_grades(S09.poth_table(saved, K.FX_OLD))
    part = f"PothRGBD, {K.FX_OLD:g} px, bursts resampled"
    a = link(part, old, by_burst, f"PothRGBD at {K.FX_OLD:g} px")
    for value, wanted, text in zip(a, (0.722, 0.313, 0.464), ("Spearman", "kappa", "exact agreement")):
        same(value, wanted, 3, f"PothRGBD at {K.FX_OLD:g} px, {text} as saved by script 09")
    holes, clear = rgbd_rows(saved)
    lost = int((holes["usable"].astype(bool) & (holes["noise_mm"] < K.MIN_NOISE_MM)).sum())
    check(lost == 1, f"PothRGBD: {lost} label fills the whole picture and has no road round it; left out at {K.FX_NEW:g} px")
    new = S09.add_grades(S09.poth_table(with_road(holes), K.FX_NEW))
    part_new = f"PothRGBD, {K.FX_NEW:g} px, bursts resampled"
    b = link(part_new, new, by_burst, f"PothRGBD at {K.FX_NEW:g} px")
    for value, wanted, text in zip(b, (0.72, 0.42, 0.55), ("Spearman", "kappa", "exact agreement")):
        same(value, wanted, 2, f"PothRGBD at {K.FX_NEW:g} px, {text}")
    for p, t in ((part, old), (part_new, new)):
        add(p, "median width, mm", t["width_mm"].median(), n=int(t["width_mm"].notna().sum()))
        add(p, "median depth, mm", t["depth_mm"].median(), n=len(t))
    same(new["width_mm"].median(), 444, 0, f"PothRGBD at {K.FX_NEW:g} px, median width (mm)")
    middle = new["depth_mm"].median()
    check(abs(middle - 36.1) < 0.1, f"PothRGBD at {K.FX_NEW:g} px, median depth (mm): {middle:.1f}, audit 36.1 with the label that has no road round it")

    clear = S09.poth_table(with_road(clear).assign(polygon=0), K.FX_NEW)
    clear = clear[clear["width_mm"].notna()].reset_index(drop=True)
    cd, cw = clear["depth_mm"].to_numpy(float), clear["width_mm"].to_numpy(float)
    rho = S09.spearman(cd, cw)
    add("PothRGBD, boxes on clear road", "Spearman, size against depth", rho, *K.group_interval(by_burst(clear), lambda i: S09.spearman(cd[i], cw[i])), n=len(clear))
    small, large = cw < 100, cw > 700
    for name, m in (("under 100 mm wide", small), ("over 700 mm wide", large)):
        add("PothRGBD, boxes on clear road", f"median depth, {name}, mm", np.median(cd[m]), n=int(m.sum()))
    check(rho > 0.5 and np.median(cd[large]) > 5 * np.median(cd[small]), f"PothRGBD, {len(clear)} boxes on clear road: Spearman {rho:.2f}, {np.median(cd[small]):.1f} mm when small, {np.median(cd[large]):.1f} mm when large ({large.sum()} boxes)")
    w = new[new["width_mm"].notna()]
    off = S09.add_grades(w.assign(depth_mm=w["depth_mm"] - K.flat_by_width(cw, cd, w["width_mm"])))
    taken = "PothRGBD, clear road taken off, bursts resampled"
    add(taken, "median depth, mm", off["depth_mm"].median(), n=len(off))
    left = link(taken, off, by_burst, "PothRGBD, clear road taken off")
    check(left[0] > 0.5, f"PothRGBD: size and depth still rise together after that, Spearman {left[0]:.2f}, median depth {off['depth_mm'].median():.1f} mm")
    new.to_csv(OUT / "pothrgbd_616_68.csv", index=False, float_format="%.6g")
    clear.drop(columns="polygon").to_csv(OUT / "clear_road_68.csv", index=False, float_format="%.6g")


def fusion_part():
    p = pd.read_csv(C.RESULTS / "phase3_13_fusion" / "predictions_13.csv")
    for name, q, wanted in (("all sessions", p, (0.363, 0.323)), ("without session 101", p[p["session"] != 101], (0.298, 0.289))):
        call, label, session = (q[k].to_numpy() for k in ("call_camera", "label", "session"))
        everything = np.ones(len(q), bool)
        same(K.f1(call, label), wanted[0], 3, f"Fusion, {name}, camera F1")
        same(K.f1(everything, label), wanted[1], 3, f"Fusion, {name}, F1 of calling every window a pothole")
        part = f"Fusion, {name}, sessions resampled"
        for what, fn in (("camera F1", lambda i: K.f1(call[i], label[i])), ("everything-is-a-pothole F1", lambda i: K.f1(everything[i], label[i])), ("camera minus everything", lambda i: K.f1_gap(call[i], label[i]))):
            add(part, what, fn(np.arange(len(q))), *K.group_interval(session, fn), n=len(q))
    alike, passed = int((p["call_camera"] == p["call_weighted"]).sum()), p["call_imu"].mean()
    check((alike, round(passed, 2)) == (1231, 0.87), f"Fusion: {passed:.0%} of windows pass the motion limit; weighted equals camera in {alike:,} of {len(p):,}")
    add("Fusion", "share of windows over the motion limit", passed, n=len(p))
    add("Fusion", "share of windows where weighted equals camera", alike / len(p), n=len(p))
    add("Fusion", "motion sensor AUROC inside sessions", K.auroc_inside(p["imu_peak"], p["label"], p["session"]), n=len(p))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    card_part()
    drives_part()
    fusion_part()
    rgbd_part()
    table = pd.DataFrame(rows)
    assumed = table["part"].str.startswith("PothRGBD")
    table.loc[assumed, "label"] = f"Measured (focal length Assumed), {LABEL}"
    table.to_csv(OUT / "results_68.csv", index=False, float_format="%.6g")
    (OUT / "summary_68.json").write_text(json.dumps(dict(script="68", label=f"Measured, {LABEL}; PothRGBD focal length Assumed", focal_px=dict(saved=K.FX_OLD, used=K.FX_NEW), runs=K.RUNS, seed=K.SEED, problems=problems), indent=2), encoding="utf-8")
    print(f"\nSUMMARY (68)  [Measured, {LABEL}; PothRGBD focal length Assumed]  value (95% interval)")
    for part, g in table.groupby("part", sort=False):
        print(part)
        for r in g.itertuples():
            value = "" if np.isnan(r.value) else f"{r.value:.3f}"
            span = "" if np.isnan(r.low) else f" ({r.low:.2f} to {r.high:.2f})"
            print(f"   {r.what}: {value}{span}" + ("" if pd.isna(r.n) else f"  n={int(r.n)}"))
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

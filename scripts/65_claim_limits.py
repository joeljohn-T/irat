import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import claim_limits as K
from irat import config as C
from irat import fairness_run as FR
from irat import fairness_stats as FS
from irat import ordinary_roads as O
from irat import schedule as S
from irat.label_files import read_table

OUT = C.RESULTS / "phase9_65_claim_limits"
CHICAGO = C.PROCESSED / "chicago"
RES64 = C.RESULTS / "phase7_64_rerun"
MODELS = ("B1_mean12", "B2", "B3", "MLP", "G")
SPAN = ("train", "val", "test")
GOOD_DRIVES = (88, 92, 100)
WINDOW_TABLE = "windows"
SETTINGS = ("setting 1", "setting 2")
problems = []


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text, flush=True)
    if not ok:
        problems.append(text)
    return ok


def iv(r, digits=3, sign=True):
    f = f"{'+' if sign else ''}.{digits}f"
    return f"{r['value']:{f}} ({r['low']:{f}} to {r['high']:{f}})"


def save(rows, name):
    d = pd.DataFrame(rows)
    d.to_csv(OUT / name, index=False, float_format="%.6g")
    return d


def panel_counts():
    cols = ["cell", "target_month", "split", "y_count"]
    parts = [c[c["split"].isin(SPAN)] for c in pd.read_csv(CHICAGO / "panel_res9_monthly.csv.gz", usecols=cols, chunksize=200_000, dtype={"cell": str, "target_month": str, "split": str})]
    d = pd.concat(parts, ignore_index=True)
    check(d["target_month"].max() == f"{C.TEST_YEARS[1]}-12" and set(d["split"]) == set(SPAN), f"Chicago counts read up to {d['target_month'].max()}; the held-back months stay unread")
    return K.month_matrix(d, "cell", "target_month", "y_count")


def predict(b):
    wide = panel_counts()
    keys = {"cell": str, "target_month": str}
    val = pd.read_csv(CHICAGO / "val_predictions_27.csv.gz", dtype=keys)
    test = pd.read_csv(CHICAGO / "test_predictions_29.csv.gz", dtype=keys)
    for name, d in (("2021", val), ("test", test)):
        check(np.array_equal(K.look_up(wide, d["cell"], d["target_month"]), d["y_count"].to_numpy(float)), f"{name}: {len(d):,} saved rows hold the panel's own counts")

    def score(d, x, rank=None):
        m = b.monthly_scores(d["target_month"].to_numpy(), d["y_count"].to_numpy(float), d["y_any"].to_numpy(float), x, x if rank is None else rank)
        return dict(ap=b.Ranked(d["y_any"], x).ap(), top_share=float(m["top_share"].mean()), ap_inside_month=float(m["ap"].mean())), m

    grid = []
    for h in K.HALF_LIVES:
        r, _ = score(val, K.look_up(K.rule_scores(wide, h, True), val["cell"], val["target_month"]))
        grid.append(dict(half_life_months=h, **{f"{k}_2021": v for k, v in r.items()}))
    grid = save(grid, "predict_half_life_65.csv")
    picks = {"by AP": int(grid.loc[grid["ap_2021"].idxmax(), "half_life_months"]), "by top 10%": int(grid.loc[grid["top_share_2021"].idxmax(), "half_life_months"])}

    level = K.last_year_level(wide.to_numpy(float), list(wide.columns))[:-1]
    at = wide.columns.get_indexer(test["target_month"])
    scores = {m: (test[f"{m}_score"].to_numpy(float), test[f"{m}_count"].to_numpy(float)) for m in MODELS}
    seasonal = test["B1_mean12_score"].to_numpy(float) * level[at]
    scores["mean12 x last year's season"] = (seasonal, seasonal)
    rules = {}
    for how, h in picks.items():
        name = f"seasonal rule, {h} months"
        x = K.look_up(K.rule_scores(wide, h, True), test["cell"], test["target_month"])
        scores[name] = (x, x)
        rules[name] = how

    saved = pd.read_csv(C.RESULTS / "phase5_29_test" / "metrics_29.csv").set_index("model")
    index = pd.factorize(test["target_month"], sort=True)[0]
    draws = b.month_draws(index.max() + 1, C.BOOTSTRAP_N)
    point, boot, rows = {}, {}, []
    for name, (x, rank) in scores.items():
        point[name], m = score(test, x, rank)
        m = m.sort_values("month")
        boot[name] = dict(ap=b.bootstrap_ap(b.Ranked(test["y_any"], x), index, draws), top_share=m["top_share"].to_numpy()[draws].mean(axis=1), ap_inside_month=m["ap"].to_numpy()[draws].mean(axis=1))
        r = dict(model=name)
        for k, v in point[name].items():
            r[k] = v
            r[k + "_low"], r[k + "_high"] = b.interval(boot[name][k])
        rows.append(r)
        if name in saved.index:
            check(abs(r["ap"] - saved.loc[name, "ap"]) < 5e-4 and abs(r["top_share"] - saved.loc[name, "top_share"]) < 5e-4, f"{name}: AP {r['ap']:.4f} and top-10% share {r['top_share']:.4f} equal script 29")
    metrics = save(rows, "predict_scores_65.csv")
    diffs = []
    for rule in rules:
        for m in ("B2", "B3", "MLP", "G"):
            for k in ("ap", "top_share", "ap_inside_month"):
                lo, hi = b.interval(boot[m][k] - boot[rule][k])
                diffs.append(dict(model=m, versus=rule, half_life_chosen=rules[rule], metric=k, value=point[m][k] - point[rule][k], low=lo, high=hi))
    return dict(picks=picks, metrics=metrics, diffs=save(diffs, "predict_differences_65.csv"))


def transfer(b, t30):
    early = pd.read_csv(C.PROCESSED / "transfer_rehearsal_30" / "transfer_predictions_30.csv.gz", dtype={"target_month": str})
    test = pd.read_csv(C.PROCESSED / "bengaluru" / "transfer_predictions_30.csv.gz", dtype={"target_month": str})
    before = early.assign(target_month=[f"{int(m[:4]) - 1}{m[4:]}" for m in early["target_month"]], y_count=early["B1_same_month_count"])
    keep = ["ward_no", "target_month", "y_count"]
    wide = K.month_matrix(pd.concat([before[keep], early[keep], test[keep]], ignore_index=True), "ward_no", "target_month", "y_count")
    check(wide.shape == (198, 48) and not wide.isna().any().any(), f"complaints of {wide.shape[0]} wards, {wide.columns[0]} to {wide.columns[-1]}, no gap")
    same = test["target_month"].str[:4] == "2023"
    check(np.array_equal(K.look_up(wide, test["ward_no"][same], [f"2022{m[4:]}" for m in test["target_month"][same]]), test["B1_same_month_count"][same].to_numpy(float)), "2022 counts equal what script 30 used for 2023")
    recent = early[early["target_month"] == "2022-01"]
    check(np.allclose(K.look_up(wide.T.rolling(12).mean().T.dropna(axis=1), recent["ward_no"], ["2021-12"] * len(recent)), recent["B1_mean12_count"], atol=1e-4), "the 12-month mean of 2021 equals script 30's")

    def ranks(d, x):
        return t30.per_month(d["target_month"].to_numpy(), d["y_count"].to_numpy(float), d["y_any"].to_numpy(float), {"x": (x, x)}, t30.TOP_WARDS).sort_values("month")

    grid = []
    for h in K.WARD_HALF_LIVES:
        m = ranks(early, K.look_up(K.rule_scores(wide, h, False), early["ward_no"], early["target_month"]))
        grid.append(dict(half_life_months=h, spearman_2022=m["spearman"].mean(), top20_2022=m["top_share"].mean()))
    grid = save(grid, "transfer_half_life_65.csv")
    h = int(grid.loc[grid["spearman_2022"].idxmax(), "half_life_months"])
    name = f"ward average, {h}-month half-life"
    preds = {m: test[f"{m}_count"].to_numpy(float) for m in ("B0", "B1_mean12", "Chicago", "Bengaluru")}
    preds[name] = K.look_up(K.rule_scores(wide, h, False), test["ward_no"], test["target_month"])
    saved = pd.read_csv(C.RESULTS / "phase5_30_transfer" / "metrics_30.csv").set_index("model")
    by = {n: ranks(test, x) for n, x in preds.items()}
    draws = b.month_draws(test["target_month"].nunique(), C.BOOTSTRAP_N)
    rows, diffs = [], []
    for n, m in by.items():
        r = dict(model=n)
        for k in ("spearman", "top_share"):
            r[k] = float(m[k].mean())
            r[k + "_low"], r[k + "_high"] = b.interval(m[k].to_numpy()[draws].mean(axis=1))
        rows.append(r)
        if n in saved.index:
            check(abs(r["spearman"] - saved.loc[n, "spearman"]) < 5e-4, f"{n}: Spearman {r['spearman']:.4f} equals script 30")
        if n != name:
            for k in ("spearman", "top_share"):
                d = m[k].to_numpy() - by[name][k].to_numpy()
                lo, hi = b.interval(d[draws].mean(axis=1))
                diffs.append(dict(model=n, versus=name, metric=k, value=float(d.mean()), low=lo, high=hi))
    return dict(half_life=h, metrics=save(rows, "transfer_scores_65.csv"), diffs=save(diffs, "transfer_differences_65.csv"))


def window_stretches(s59):
    wins = s59.windows()
    holes = s59.labels(C.RW_LABELS, wins)
    drives = {w["session"] for w in wins.values()}
    rows = [[r for r in s59.S12.read_csv(C.RO_BOXES / f) if int(r["session"]) in drives] for f in ("frames_11.csv", "detections_11.csv")]
    frames, boxes, widths, _ = s59.S12.group_by_session(*rows)
    out = {n: [] for n in SETTINGS}
    for w, win in wins.items():
        s = win["session"]
        stretch = [f for f in s59.S12.frame_list(frames[s], boxes.get(s, {})) if win["lo"] - 1e-9 <= f[1] < win["hi"] - 1e-9]
        for name, tracks, _ in s59.track_stretch(stretch, holes[w], widths[s]):
            slim = [dict(id=t["id"], t0=t["t0"], t1=t["t1"], places=t["places"]) for t in tracks]
            out[name].append(dict(clip=w, tracks=slim, holes=holes[w], **{k: win[k] for k in ("a", "b", "lo", "hi")}))
    return out


def clip_stretches():
    clips = {r["clip"]: r for r in read_table(C.REFERENCE / "tracking_clips.csv", ["clip", "session", "start_s", "end_s"])}
    tracks, holes = (pd.read_csv(C.RO_CLIP_RESULTS / f) for f in ("tracks_06.csv", "potholes_06.csv"))
    out = []
    for c in [c for c in C.RO_TEST_CLIPS if c.startswith("X")]:
        lo, hi = float(clips[c]["start_s"]), float(clips[c]["end_s"])
        t = [dict(id=r.track, t0=r.t0, t1=r.t1, places=set(r.places.split())) for r in tracks[tracks["clip"] == c].itertuples()]
        h = [dict(pothole_id=r.pothole_id, first_s=r.first_s, last_s=r.last_s, place=r.place, sure=r.sure == "yes") for r in holes[holes["clip"] == c].itertuples()]
        out.append(dict(clip=c, tracks=t, holes=h, lo=lo, hi=hi, a=-np.inf, b=np.inf))
    return out


def detect(s59):
    sets = {f"script 59, {n}": v for n, v in window_stretches(s59).items()}
    sets["script 06, X clips"] = clip_stretches()
    known = {"script 59, setting 1": (36, 58), "script 59, setting 2": (33, 58), "script 06, X clips": (33, 68)}
    chance = []
    for name, v in sets.items():
        found = sum(K.hits(s["tracks"], s["holes"], s["a"], s["b"], C.RO_TOL_S) for s in v)
        sure = sum(h["sure"] and O.owns(h, s["a"], s["b"]) for s in v for h in s["holes"])
        check((found, sure) == known[name], f"{name}: {found} of {sure} sure potholes found, as saved")
        luck = K.chance_hits(v, C.RO_TOL_S, K.SHIFT_RUNS, K.SHIFT_SEED)
        lo, hi = np.percentile(luck, [2.5, 97.5])
        chance.append(dict(test=name, found=found, sure=sure, rate=found / sure, chance_mean=luck.mean(), chance_low=lo, chance_high=hi, chance_rate=luck.mean() / sure, runs_reaching_real=int((luck >= found).sum()), rate_above_chance=K.above_chance(found, luck.mean(), sure)))
    save(chance, "detect_chance_65.csv")

    d = pd.read_csv(C.RO_RESULTS / "drives_59.csv")
    d = d[d["table"] == WINDOW_TABLE]
    roads, one_out = [], []
    for n in SETTINGS:
        t = d[d["setting"] == n]
        for road, part in (("good, drives 88, 92, 100", t[t["session"].isin(GOOD_DRIVES)]), ("worn, the other seven", t[~t["session"].isin(GOOD_DRIVES)]), ("all ten", t)):
            r = K.group_ratio(part["false_alarms"], part["km"], C.RO_BOOT_RUNS, C.RO_BOOT_SEED, C.RO_CONF)
            lo, hi = K.count_interval(r["top"], r["bottom"], C.RO_CONF)
            roads.append(dict(setting=n, road=road, sure=int(part["sure"].sum()), hits=int(part["hits"].sum()), **r, count_low=lo, count_high=hi))
        for s, v in zip(t["session"], K.leave_one_out(t["hits"], t["sure"])):
            one_out.append(dict(setting=n, drive_left_out=int(s), hit_rate=v))
    roads, one_out = save(roads, "detect_road_kind_65.csv"), save(one_out, "detect_leave_one_out_65.csv")
    clips = pd.read_csv(C.RO_CLIP_RESULTS / "clips_06.csv")
    clips = clips[clips["clip"].str.startswith("X")]
    wide = K.group_ratio(clips["caught_sure"], clips["sure"], K.CLIP_BOOT_RUNS, C.RO_BOOT_SEED, C.RO_CONF)
    check((wide["top"], wide["bottom"], wide["groups"]) == (33, 68, 6), "X clips: 33 of 68 in 6 clips")
    save([dict(rate="hit rate, X clips, whole clips resampled", **wide)], "detect_clip_interval_65.csv")
    return dict(chance=chance, roads=roads, one_out=one_out, clips=wide)


def decide(s33):
    raw = pd.read_csv(s33.IN_POTHOLES)
    p = raw[~raw["cost_outlier"].astype(bool)].reset_index(drop=True)
    cost, ids = S.to_int_costs(p["cost_rs"]), p["fms_row"].to_numpy()
    full = int(cost.sum())
    grid = pd.read_csv(C.RESULTS / "phase6_33_schedule" / "grid_33.csv")
    seeds = pd.read_csv(C.RESULTS / "phase6_33_schedule" / "seeds_33.csv").set_index("seed")
    rows = []

    def one(seed, share, cap, best, ranked):
        score = S.to_int_scores(s33.scores_for(p, seed)["crisp"])
        budget = S.budget_from_share(full, share)
        sel, price = K.price_rule(score, cost, ids, budget, cap)
        listed = int(score[S.ranked_list(score, cost, ids, budget, cap)].sum()) / C.SCORE_SCALE
        got = int(score[sel].sum()) / C.SCORE_SCALE
        rows.append(dict(seed=seed, budget_share=share, crew=cap, price_per_rupee=price, simple_rule=got, cpsat=best, ranked_list=ranked, inside_limits=bool(cost[sel].sum() <= budget and sel.sum() <= cap), ranked_as_saved=abs(listed - ranked) < 0.01, short_of_cpsat=1 - got / best, gain_over_ranked=got / ranked - 1, cpsat_gain_over_ranked=best / ranked - 1))

    first = C.CONF_SEEDS[0]
    totals = grid.pivot(index=["budget_share", "crew"], columns="scheduler", values="total_score")
    for (share, cap), r in totals.iterrows():
        one(first, share, int(cap), r["OR-Tools CP-SAT"], r["ranked list"])
    for seed in C.CONF_SEEDS[1:]:
        one(seed, C.BUDGET_CENTRAL, C.CREW_CENTRAL, seeds.loc[seed, "cpsat"], seeds.loc[seed, "ranked"])
    d = save(rows, "decide_simple_rule_65.csv")
    check(bool(d["inside_limits"].all()), f"the simple rule stays inside budget and crew in all {len(d)} cases")
    check(bool(d["ranked_as_saved"].all()), "the ranked list gives script 33's totals again")
    check(bool((d["short_of_cpsat"] > -1e-5).all()), "the simple rule never beats the proven best")
    return d


def fairness():
    tab = pd.read_csv(C.FAIR_DIR / "wards_35.csv").sort_values("ward_no").reset_index(drop=True)
    pairs = pd.read_csv(C.FAIR_DIR / "neighbours_35.csv").to_numpy().tolist()
    table, tests = pd.read_csv(RES64 / "wards_64.csv"), pd.read_csv(RES64 / "tests_64.csv")
    wards = tab["ward_no"].to_numpy()
    x = FR.orientation(C.FAIR_PRIMARY_TRAIT) * tab[C.FAIR_PRIMARY_TRAIT].to_numpy(float)
    cover = tab[C.FAIR_COVERAGE_MEASURE].to_numpy(float)
    rows = []
    for place in C.FAIR_PLACEMENTS:
        t = table[(table["placement"] == place) & np.isclose(table["share"], 0.5) & ((table["mode"] == "C0") | ((table["method"] == "M3") & (table["mode"] == "F0")))]
        for count in ("known", "known_strict"):
            pot, share = K.ward_shares(t, wards, count)
            use = (pot > 0) & np.isfinite(x)
            single = FS.boot_indices(int(use.sum()), C.BOOTSTRAP_N, C.FAIR_BOOT_SEED)
            est, boots = K.gap_change(x[use], share["C0"][use], share["F0"][use], single)
            lo, hi, _, _ = FS.interval(boots, C.EVAL_CONF)
            old = tests[(tests["placement"] == place) & np.isclose(tests["fixed_share"], 0.5) & (tests["method"] == "M3") & (tests["count"] == count) & (tests["test"] == "T1 F0 minus C0")].iloc[0]
            check(max(abs(est - old["est"]), abs(lo - old["lo"]), abs(hi - old["hi"])) < 1e-6, f"{place}, {count}: {est:+.3f} ({lo:+.3f} to {hi:+.3f}) equals script 64")
            follows = float(FS.spearman_rows(cover[use][None], share["F0"][use][None])[0])
            rows.append(dict(placement=place, count=count, resampled="single wards", blocks=int(use.sum()), grouping=0, value=est, low=lo, high=hi, link_with_bus_cover=follows))
            for n in K.BLOCK_COUNTS:
                for g in range(K.BLOCK_GROUPINGS):
                    rng = np.random.default_rng([K.BLOCK_SEED, n, g])
                    block = K.neighbour_blocks(wards[use], pairs, n, rng)
                    _, boots = K.gap_change(x[use], share["C0"][use], share["F0"][use], K.block_draws(block, C.BOOTSTRAP_N, rng))
                    lo, hi, _, _ = FS.interval(boots, C.EVAL_CONF)
                    rows.append(dict(placement=place, count=count, resampled="blocks of neighbouring wards", blocks=n, grouping=g + 1, value=est, low=lo, high=hi, link_with_bus_cover=follows))
    return save(rows, "fairness_blocks_65.csv")


def show_predict(r):
    print("\nPREDICT  Chicago 2022 to 2024 [Measured, post-hoc: the rule was thought of after the test was opened]")
    print(f"half-life picked on 2021: {r['picks']['by AP']} months by AP, {r['picks']['by top 10%']} months by top-10% share")
    for m in r["metrics"].itertuples():
        print(f"  {m.model:<30} AP {m.ap:.3f}   top 10% {m.top_share:.3f}   AP inside a month {m.ap_inside_month:.3f}")
    for d in r["diffs"].to_dict("records"):
        if d["model"] in ("B3", "G"):
            print(f"  {d['model']:<3} minus {d['versus']:<27} {d['metric']:<16} {iv(d, 4)}")


def show_transfer(r):
    print("\nTRANSFER  Bengaluru 2023 to 2024 [Measured, post-hoc]")
    print(f"half-life picked on 2022: {r['half_life']} months")
    for m in r["metrics"].itertuples():
        print(f"  {m.model:<32} Spearman {m.spearman:.3f}   top 20 wards {m.top_share:.3f}")
    for d in r["diffs"].to_dict("records"):
        if d["metric"] == "spearman":
            print(f"  {d['model']:<10} minus {d['versus']}: {iv(d, 3)}")


def show_detect(r):
    print("\nDETECT [Measured by eye labels, post-hoc]")
    for c in r["chance"]:
        print(f"  {c['test']:<22} {c['found']} of {c['sure']} = {c['rate']:.0%}; by chance {c['chance_mean']:.1f} ({c['chance_low']:.0f} to {c['chance_high']:.0f}) = {c['chance_rate']:.0%}; above chance {c['rate_above_chance']:.0%}; random runs that reach the real number: {c['runs_reaching_real']} of {K.SHIFT_RUNS}")
    for v in r["roads"].to_dict("records"):
        print(f"  {v['setting']}, {v['road']:<26} {v['top']:.0f} false alarms on {v['bottom']:.2f} km = {iv(v, 1, False)} per km with drives resampled, {v['count_low']:.1f} to {v['count_high']:.1f} from the count alone; sure potholes {v['sure']}")
    one = r["one_out"][r["one_out"]["setting"] == "setting 1"]["hit_rate"]
    print(f"  setting 1 hit rate with one drive left out: {one.min():.0%} to {one.max():.0%}")
    print(f"  X clips 33 of 68, whole clips resampled: {r['clips']['value']:.0%} ({r['clips']['low']:.0%} to {r['clips']['high']:.0%})")


def show_decide(d):
    print("\nDECIDE [Simulated: real potholes and costs, assumed budget and crews]")
    c = d[(d["budget_share"] == C.BUDGET_CENTRAL) & (d["crew"] == C.CREW_CENTRAL)]
    f = c.iloc[0]
    print(f"  central: ranked list {f['ranked_list']:,.1f}, simple rule {f['simple_rule']:,.1f} ({f['gain_over_ranked']:+.1%}), CP-SAT {f['cpsat']:,.1f} ({f['cpsat_gain_over_ranked']:+.1%})")
    print(f"  simple rule short of CP-SAT: at most {c['short_of_cpsat'].max():.2%} over 20 draws, at most {d['short_of_cpsat'].max():.2%} over all {len(d)} cases")


def show_fairness(d):
    print("\nFAIRNESS  bus fleet minus complaints, link with SC/ST share, M3, 50% fixed [Simulated, post-hoc]")
    for (place, count), t in d.groupby(["placement", "count"], sort=False):
        s, g = t[t["grouping"] == 0].iloc[0], t[t["grouping"] > 0]
        print(f"  {place} {count:<13} single wards {iv(s, 2)}; neighbouring wards together: typical {g['low'].median():+.2f} to {g['high'].median():+.2f}, reaches zero in {(g['low'] <= 0).sum()} of {len(g)} groupings (" + ", ".join(f"{n} blocks {(q['low'] <= 0).sum()}" for n, q in g.groupby("blocks")) + f"); link of the fleet's share with bus cover {s['link_with_bus_cover']:.2f}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    b, t30, s33, s59 = load("s27_for_65", "27_chicago_baselines.py"), load("s30_for_65", "30_bengaluru_transfer.py"), load("s33_for_65", "33_schedule.py"), load("s59_for_65", "59_ordinary_roads.py")
    p, t, d, r, f = predict(b), transfer(b, t30), detect(s59), decide(s33), fairness()
    (OUT / "summary_65.json").write_text(json.dumps(dict(script="65", picks=p["picks"], ward_half_life=t["half_life"], problems=problems, label="post-hoc checks on saved results: Predict, transfer and Detect Measured; Decide and Fairness Simulated; half-life grids, shift test and block sizes Assumed"), indent=2), encoding="utf-8")
    print("\n\nSUMMARY (65)  what the main claims rest on")
    show_predict(p)
    show_transfer(t)
    show_detect(d)
    show_decide(r)
    show_fairness(f)
    print(f"\nminutes {(time.time() - t0) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from irat import chicago_truth as T
from irat import config as C

FOLDER = C.PROCESSED / "chicago"
BENGALURU = C.RESULTS / "phase4_22_test" / "runs" / "central.csv"
MAIN_COLUMNS = [f"m_{c}" for c in T.MAIN_ROADS]
NAMES = {"cap_90": "closed after 90 days at the latest (main case)", "as_recorded": "closed on the recorded day", "cap_30": "closed after 30 days at the latest"}
problems = []


def check(ok, text):
    print(("OK       " if ok else "PROBLEM  ") + text)
    if not ok:
        problems.append(text)
    return ok


def pct(x):
    return "n/a" if x is None else f"{x:.1%}"


def bengaluru_share():
    if not BENGALURU.exists():
        return None
    t = pd.read_csv(BENGALURU)
    f = t[t["method"] == "flag_all"]
    return None if f.empty else 1.0 - T.share(f["fa_cell_days"].sum(), f["flagged_cell_days"].sum())


def patched_check(table, months):
    raw, gone = T.read_months(C.CHICAGO_RAW / "patched", months, T.PATCH_COLUMNS)
    have = [m for m in months if m not in gone]
    out = np.array([None] * len(table), dtype=object)
    if not have:
        return None, out, pd.DataFrame()
    p = T.parse_patched(raw)
    pxy = T.to_metres(p["lat"], p["lon"])
    pick = np.flatnonzero(table["created_date"].dt.strftime("%Y-%m").isin(have).to_numpy())
    sub = table.iloc[pick]
    xy = T.to_metres(sub["lat"], sub["lon"])
    near, gap = T.patch_match(xy, sub["closed_at"], pxy, p["done"])
    mixed = pxy[np.random.default_rng(C.CHICAGO_PATCH_SEED).permutation(len(pxy))]
    chance, _ = T.patch_match(xy, sub["closed_at"], mixed, p["done"])
    out[pick] = near
    same = gap <= C.CHICAGO_PATCH_SAME_S
    by = pd.DataFrame({"month": sub["created_date"].dt.strftime("%Y-%m"), "potholes": 1, "near": near, "same": same, "chance": chance})
    by = by.groupby("month").agg(potholes=("potholes", "size"), patch_record_share=("near", "mean"), same_second_share=("same", "mean"), shuffled_dates_share=("chance", "mean")).reset_index()
    info = dict(months=len(have), first_month=have[0], last_month=have[-1], patch_records=int(len(raw)), patch_records_with_place=int(len(p)), potholes=int(len(sub)),
                patch_record_share=T.share(near.sum(), len(sub)), same_second_share=T.share(same.sum(), len(sub)), same_second_of_matched=T.share(same.sum(), near.sum()),
                shuffled_dates_share=T.share(chance.sum(), len(sub)), median_holes_per_record=float(p["holes"].median()) if len(p) else None)
    return info, out, by


def main():
    t0 = time.time()
    months = T.month_list(*C.CHICAGO_TRUTH_MONTHS)
    test_years = list(range(C.TEST_YEARS[0], C.TEST_YEARS[1] + 1))
    years = [C.VAL_YEAR] + test_years
    raw, gone = T.read_months(C.CHICAGO_RAW / "311_new", months, T.RAW_COLUMNS)
    if gone:
        sys.exit("Missing 311 months: " + ", ".join(gone))
    rep = T.parse_reports(raw)
    pieces = pd.read_csv(FOLDER / "road_pieces_chicago.csv.gz")
    cells = pd.read_csv(FOLDER / f"road_cells_res{C.H3_RESOLUTION}.csv.gz")
    print(f"{len(rep):,} reports in {len(months)} months, {len(cells):,} road cells, {len(pieces):,} road pieces")
    check(bool((rep["created"].dt.strftime("%Y-%m") == raw["file_month"]).all()), "every report lies in the month of its file")
    check(bool((pieces["piece_id"].to_numpy() == np.arange(len(pieces))).all()), "road pieces are in order")
    check(set(pieces["cell"]) == set(cells["cell"]), "road pieces and road cells name the same cells")

    reason, own = T.drop_reasons(rep, cells["cell"])
    all_years = sorted(rep["year"].dropna().astype(int).unique())
    drops = T.drop_table(rep["year"], reason, all_years)
    check(int(drops["reports"].sum()) == len(rep) and bool((drops[list(T.REASONS)].sum(axis=1) == drops["reports"]).all()), "every report is kept or has one drop reason")
    fast = reason == "closed_within_1_day"
    instant = fast & (rep["open_days"].to_numpy() * 24.0 <= C.CHICAGO_TRUTH_INSTANT_HOURS)
    drops["of_these_within_1_hour"] = [int((instant & (rep["year"] == y).to_numpy()).sum()) for y in all_years]
    house = rep["origin"].eq("Generated In House").to_numpy()
    phone = rep["origin"].eq("Phone Call").to_numpy()

    kept = reason == T.KEPT
    k = rep[kept].reset_index(drop=True)
    idx, dist = T.nearest_piece(k["lat"], k["lon"], pieces["lat"], pieces["lon"])
    table = pd.DataFrame({"sr_number": k["sr_number"], "origin": k["origin"], "created_at": k["created"], "closed_at": k["closed"], "created_date": k["created"].dt.normalize(),
                          "closed_date": k["closed"].dt.normalize(), "open_days": k["open_days"], "lat": k["lat"], "lon": k["lon"], "cell": own[kept], "piece_idx": idx,
                          "piece_id": pieces["piece_id"].to_numpy()[idx], "piece_cell": pieces["cell"].to_numpy()[idx], "feature_class": pieces["feature_class"].to_numpy()[idx], "piece_dist_m": dist})
    check(bool((table["closed_date"] > table["created_date"]).all()), "every kept pothole exists on at least one whole day")
    check(table["sr_number"].is_unique, f"{len(table):,} potholes kept, request numbers unique")
    created_year = table["created_date"].dt.year.to_numpy()

    last_day = pd.Period(months[-1], freq="M").end_time.normalize()
    late_day = last_day + pd.Timedelta(days=int(C.CHICAGO_LONG_OPEN_DAYS))
    days = T.closing_days(table["closed_date"], table["open_days"], late_day)
    batches = T.batch_days(days)
    batches["list_complete"] = batches["day"] <= last_day
    by_month = T.closing_months(table["closed_date"], table["open_days"], last_day)
    table["batch_closing"] = table["closed_date"].isin(batches["day"])
    table["long_open"] = table["open_days"] > C.CHICAGO_LONG_OPEN_DAYS

    patched, matched, patched_months = patched_check(table, months)
    table["patch_record"] = matched

    bins_year = [m for m in T.month_list(f"{C.VAL_YEAR}-01", f"{C.VAL_YEAR}-12") if not (C.CHICAGO_RAW / "patched" / f"{m}.csv.gz").exists()]
    bins, bins_drop, bins_text = None, None, f"unavailable: {len(bins_year)} of 12 patched months of {C.VAL_YEAR} are missing here"
    if not bins_year:
        mine = created_year == C.VAL_YEAR
        bins = T.share_by_open_time(table["open_days"][mine], pd.Series(matched)[mine].astype(bool))
        bins_drop = T.first_drop(bins)
        if bins_drop is None:
            bins_text = f"no group falls below {C.CHICAGO_PATCH_DROP:.0%} of the first one: this check gives no support for a cap"
        else:
            bins_text = f"the first group below {C.CHICAGO_PATCH_DROP:.0%} of the first one starts at {bins_drop:g} days: " + ("this agrees with the 90 day cap" if bins_drop == C.CHICAGO_LONG_OPEN_DAYS else "this does NOT agree with the 90 day cap")

    main_dist, other_dist = T.road_gap(table["lat"], table["lon"], pieces)
    check(bool(np.allclose(np.minimum(main_dist, other_dist), dist)), "the nearer of main road and other road is the nearest road piece")
    table["main_road_dist_m"], table["other_road_dist_m"] = main_dist, other_dist
    table["road_tie"] = np.abs(main_dist - other_dist) < C.CHICAGO_TIE_GAP_M
    for case, cap in T.CASES.items():
        if cap is not None:
            table[f"repair_{case}"] = T.repair_dates(table, case)
    check(bool((table["repair_cap_90"] <= table["closed_date"]).all() and (table["repair_cap_30"] <= table["repair_cap_90"]).all() and (table["repair_cap_30"] > table["created_date"]).all()), "capped repair days come after the report and never after the recorded day")
    batch_capped = T.repair_dates(table).where(~table["batch_closing"], T.repair_dates(table, "cap_30"))

    limits = C.CHICAGO_SNAP_REPORT_M
    far = [T.share((dist > m).sum(), len(dist)) for m in limits]
    dist_rows = []
    for y in all_years + ["all"]:
        d = dist if y == "all" else dist[created_year == y]
        dist_rows.append(dict(year=y, **T.quantiles(d), **{f"beyond_{m:g}_m": T.share((d > m).sum(), len(d)) for m in limits}))
    open_rows = [dict(year=y, **T.quantiles(table["open_days"][created_year == y]), long_open_share=T.share(int(table["long_open"][created_year == y].sum()), int((created_year == y).sum()))) for y in all_years]

    order = pd.Index(cells["cell"])
    piece_cell = order.get_indexer(table["piece_cell"])
    own_cell = order.get_indexer(table["cell"])
    check(bool((piece_cell >= 0).all() and (own_cell >= 0).all()), "every pothole has a road cell")
    main_road = (cells[MAIN_COLUMNS].sum(axis=1) > 0).to_numpy()
    road_km = float(cells["road_m"].sum() / 1000.0)
    year_rows, share_rows, daily = [], [], []
    for y in years:
        in_year = created_year == y
        for case in list(T.CASES) + ["cap_90_and_30_on_bulk_days"]:
            tr = T.year_truth(table, y, case) if case in T.CASES else T.year_truth(table, y, repair=batch_capped)
            rows = tr["row"].to_numpy()
            count = T.year_counts(tr, piece_cell[rows], y, len(cells))
            check(int(count.sum()) == int((np.minimum(tr["repair_day"], T.year_days(y)) - tr["appear_day"]).sum()), f"{y}, {case}: pothole-days add up")
            full, roads = T.key_shares(count), T.key_shares(count, main_road)
            share_rows.append(dict(year=y, use="tune" if y == C.VAL_YEAR else "test", case=case, main_case=case == T.MAIN_CASE, potholes_in_year=len(tr), open_on_1_january=int(tr["initial"].sum()),
                                   standing_per_day=full["standing_per_day"], standing_per_road_km=T.share(full["standing_per_day"], road_km), cells_ever_share=full["cells_ever"], cell_days_share=full["cell_days"],
                                   cell_days_share_by_report_place=T.key_shares(T.year_counts(tr, own_cell[rows], y, len(cells)))["cell_days"], main_road_cells=roads["cells"], main_road_cells_ever_share=roads["cells_ever"],
                                   main_road_cell_days_share=roads["cell_days"]))
            if case in T.CASES:
                daily.append(pd.DataFrame({"date": pd.date_range(f"{y}-01-01", periods=T.year_days(y)).strftime("%Y-%m-%d"), "case": case, "standing": count.sum(axis=1), "cells_with_a_pothole_share": (count > 0).mean(axis=1)}))
            if case == "as_recorded":
                age = (pd.Timestamp(f"{y}-01-01") - table["created_date"].iloc[rows[tr["initial"].to_numpy()]]).dt.days
                old_stock, late = T.share(int((age > 184).sum()), len(age)), int((table["closed_date"].iloc[rows] > last_day).sum())
        year_rows.append(dict(year=y, use="tune" if y == C.VAL_YEAR else "test", kept_reported_in_year=int(in_year.sum()), capped_at_90_days=int((in_year & (table["closed_date"] > table["repair_cap_90"]).to_numpy()).sum()),
                              capped_at_30_days=int((in_year & (table["closed_date"] > table["repair_cap_30"]).to_numpy()).sum()), median_open_days=float(table["open_days"][in_year].median()),
                              january_stock_older_than_184_days=old_stock, closed_after_last_file_month=late))
    shares = pd.DataFrame(share_rows)
    wide = shares.pivot(index="case", columns="year", values="cell_days_share").loc[list(T.CASES) + ["cap_90_and_30_on_bulk_days"]]
    check(bool((wide.loc["cap_30"] <= wide.loc["cap_90"]).all() and (wide.loc["cap_90"] <= wide.loc["as_recorded"]).all()), "a tighter cap never raises the share")
    yt = pd.DataFrame(year_rows)
    bengaluru = bengaluru_share()
    few = [y for y in test_years if int(yt.set_index("year").loc[y, "kept_reported_in_year"]) < C.CHICAGO_TRUTH_MIN_POTHOLES]

    same_piece = T.overlap_share(table["piece_idx"], table["created_date"], table["closed_date"])
    spot = table["lat"].round(6).astype(str) + "," + table["lon"].round(6).astype(str)
    same_spot = T.overlap_share(spot, table["created_date"], table["closed_date"])

    C.CHICAGO_TRUTH_RESULTS.mkdir(parents=True, exist_ok=True)
    save = table.drop(columns=["created_at", "closed_at"]).copy()
    save["created_date"] = save["created_date"].dt.strftime("%Y-%m-%d")
    save["closed_date"] = save["closed_date"].dt.strftime("%Y-%m-%d")
    for case in ("cap_90", "cap_30"):
        save[f"repair_{case}"] = save[f"repair_{case}"].dt.strftime("%Y-%m-%d")
    metres = ["open_days", "piece_dist_m", "main_road_dist_m", "other_road_dist_m"]
    save[metres] = save[metres].round(3)
    save.to_csv(C.CHICAGO_TRUTH_FILE, index=False, compression="gzip")
    again = T.load_truth()
    check(len(again) == len(table) and bool((again["created_date"] == table["created_date"]).all()) and bool((again["piece_idx"] == table["piece_idx"]).all()), "the saved table reads back the same")
    out = C.CHICAGO_TRUTH_RESULTS
    yt.to_csv(out / "years_55.csv", index=False)
    shares.to_csv(out / "shares_55.csv", index=False)
    by_month.to_csv(out / "closing_months_55.csv", index=False)
    if bins is not None:
        bins.to_csv(out / "patched_by_open_time_55.csv", index=False)
    drops.to_csv(out / "drops_55.csv", index=False)
    pd.DataFrame(open_rows).to_csv(out / "open_time_55.csv", index=False)
    pd.DataFrame(dist_rows).to_csv(out / "distance_55.csv", index=False)
    batches.to_csv(out / "batch_days_55.csv", index=False)
    pd.concat(daily, ignore_index=True).to_csv(out / "daily_55.csv", index=False)
    if len(patched_months):
        patched_months.to_csv(out / "patched_55.csv", index=False)
    summary = dict(script="55", first_month=months[0], last_month=months[-1], reports=len(rep), kept=len(table), road_cells=len(cells), road_km=road_km, main_case=T.MAIN_CASE, shares=share_rows, years=year_rows, drops=drops.to_dict("records"),
                   fast_closings=dict(within_1_day=int(fast.sum()), within_1_hour=int(instant.sum()), phone_call_share=T.share((fast & phone).sum(), fast.sum()), generated_in_house_share=T.share((fast & house).sum(), fast.sum())),
                   distance={f"beyond_{m:g}_m": f for m, f in zip(limits, far)}, distance_median_m=float(np.median(dist)), other_cell_than_piece_share=float((table["cell"] != table["piece_cell"]).mean()),
                   same_piece_overlap_share=same_piece, same_spot_overlap_share=same_spot,
                   long_open=dict(potholes=T.share(int(table["long_open"].sum()), len(table)), open_days=T.share(float(table.loc[table["long_open"], "open_days"].sum()), float(table["open_days"].sum()))),
                   road_tie_share=float(table["road_tie"].mean()), patch_records_by_open_time=dict(year=C.VAL_YEAR, result=bins_text, first_drop_from_days=bins_drop, table=None if bins is None else bins.to_dict("records")),
                   batch=dict(days=len(batches), days_after_the_last_file_month=int((~batches["list_complete"]).sum()), closings=int(table["batch_closing"].sum()), closings_open_over_90_days=int((table["batch_closing"] & table["long_open"]).sum())),
                   closing_months=by_month.to_dict("records"), patched=patched, bengaluru_cell_days_share=bengaluru, test_years_below_minimum=few, problems=problems,
                   labels="311 reports, closing dates and patch records Measured (Chicago Data Portal); roads Measured (OpenStreetMap, ODbL); report date as formation date, closing date as repair date, the 1 day rule, the 90 and 30 day caps and the batch rule Assumed; Bengaluru share Simulated")
    (out / "summary_55.json").write_text(json.dumps(summary, indent=2, default=lambda v: v.item() if hasattr(v, "item") else str(v)))

    print("\nSUMMARY (55)  real potholes in Chicago  [311 data Measured; report date = formation, closing date = repair Assumed]")
    print("\nreports by year of report, with one drop reason each")
    print(drops.set_index("year").T.to_string())
    print("\nyears of the test")
    print(yt.set_index("year").T.to_string(float_format=lambda v: f"{v:,.3f}"))
    print("\nopen time in days, kept potholes")
    print(pd.DataFrame(open_rows).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\ndistance to the nearest road piece midpoint: median {np.median(dist):.1f} m, beyond {limits[0]:g} m {pct(far[0])}, beyond {limits[1]:g} m {pct(far[1])}")
    print(f"closed within 1 day: {int(fast.sum()):,}, of these within 1 hour {int(instant.sum()):,}; phone calls {pct(T.share((fast & phone).sum(), fast.sum()))}, generated in house {pct(T.share((fast & house).sum(), fast.sum()))}")
    print(f"days that look like bulk closing: {len(batches)}, with {int(table['batch_closing'].sum()):,} closings, all kept; {int((~batches['list_complete']).sum())} of the days are in early {last_day.year + 1}")
    print(f"  after {last_day:%Y-%m-%d} this list is INCOMPLETE: reports made in {last_day.year + 1} are not loaded, so totals are too low and long waits look too common")
    top = by_month.sort_values("long_closings", ascending=False).head(6)
    print("  months with most closings of reports open over 90 days (complete to " + f"{late_day:%Y-%m-%d}): " + ", ".join(f"{m} {n:,}" for m, n in zip(top["month"], top["long_closings"])))
    print(f"open for more than {C.CHICAGO_LONG_OPEN_DAYS:g} days: {pct(T.share(int(table['long_open'].sum()), len(table)))} of the potholes, {pct(T.share(float(table.loc[table['long_open'], 'open_days'].sum()), float(table['open_days'].sum())))} of all open days")
    print(f"reported while another report on the same road piece was open: {pct(same_piece)}; at the same point: {pct(same_spot)}")
    if patched is None:
        print("no patched file found")
    else:
        print(f"patch records, {patched['months']} month(s) {patched['first_month']} to {patched['last_month']}: {pct(patched['patch_record_share'])} of {patched['potholes']:,} potholes have one within "
              f"{C.CHICAGO_PATCH_WITHIN_M:g} m and {C.CHICAGO_PATCH_WITHIN_DAYS:g} days ({pct(patched['shuffled_dates_share'])} with the repair dates shuffled); same second as the closing: {pct(patched['same_second_share'])}")
    print(f"nearest main road and nearest other road within {C.CHICAGO_TIE_GAP_M:g} m of each other: {pct(float(table['road_tie'].mean()))} of the potholes")
    print(f"\npatch records by open time, {C.VAL_YEAR} only: {bins_text}")
    if bins is not None:
        print(bins.drop(columns="from_days").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nKEY NUMBER  share of cell-days with an open pothole, all road cells")
    for case in T.CASES:
        print(f"  {NAMES[case]:<47} " + "  ".join(f"{y} {pct(v)}" for y, v in wide.loc[case].items()))
    print(f"  {'main case, bulk closing days capped at 30 days':<47} " + "  ".join(f"{y} {pct(v)}" for y, v in wide.loc["cap_90_and_30_on_bulk_days"].items()))
    ever = shares[shares["main_case"]].set_index("year")["cells_ever_share"]
    print("  share of road cells that ever hold one, main case: " + "  ".join(f"{y} {pct(v)}" for y, v in ever.items()))
    print(f"  Bengaluru's {pct(bengaluru)} is for bus route cells only: compare it with the route cells of script 56, not with these numbers")
    print("STOP: test years with fewer than " + f"{C.CHICAGO_TRUTH_MIN_POTHOLES:,} potholes: {few}" if few else f"no STOP: every test year has at least {C.CHICAGO_TRUTH_MIN_POTHOLES:,} potholes")
    print(f"\nminutes {(time.time() - t0) / 60:.1f}")
    print("PROBLEMS: " + ("none" if not problems else "; ".join(problems)))
    print("ALL CHECKS PASSED" if not problems else "RESULT: look at the PROBLEM lines")


if __name__ == "__main__":
    main()

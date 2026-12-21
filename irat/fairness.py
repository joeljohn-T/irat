import numpy as np
import pandas as pd
import shapely


def ratio(a, b):
    a = pd.Series(a, dtype=float)
    b = pd.Series(b, dtype=float)
    return a / b.where(b != 0)


def load_complaint_rows(grievances, ward_names, years):
    cols = ["Sub Category", "Grievance Date", "Ward Name", "Grievance Mode"]
    d = pd.read_csv(grievances, usecols=cols, dtype=str)
    d = d[d["Sub Category"] == "Potholes"].copy()
    d["date"] = pd.to_datetime(d["Grievance Date"], errors="coerce")
    d = d[d["date"].dt.year.between(*years)]
    names = pd.read_csv(ward_names).set_index("complaint_name")["ward_no"]
    d["ward_no"] = d["Ward Name"].map(names)
    d["mode"] = d["Grievance Mode"].fillna("(blank)")
    return d[["date", "ward_no", "mode"]].reset_index(drop=True)


def mode_table(rows, citizen):
    t = rows.groupby("mode").agg(complaints=("date", "size"), no_ward=("ward_no", lambda s: int(s.isna().sum())))
    t["citizen"] = t.index.isin(citizen)
    return t.sort_values("complaints", ascending=False).reset_index()


def complaints_by_year(rows, citizen, years, ward_ids):
    d = rows[rows["mode"].isin(citizen) & rows["ward_no"].notna()].copy()
    d["year"] = d["date"].dt.year
    d["ward_no"] = d["ward_no"].astype(int)
    t = d.groupby(["ward_no", "year"]).size().unstack(fill_value=0)
    cols = list(range(years[0], years[1] + 1))
    t = t.reindex(index=ward_ids, columns=cols, fill_value=0).fillna(0).astype(int)
    t.columns = [f"citizen_{y}" for y in cols]
    t.index.name = "ward_no"
    return t.reset_index()


def road_by_ward(pieces, classes=("arterial", "sub_arterial", "other")):
    L = pieces.groupby("ward_no")["length_m"].sum() / 1000.0
    by = pieces.pivot_table(index="ward_no", columns="road_class", values="length_m", aggfunc="sum", fill_value=0) / 1000.0
    by = by.reindex(columns=list(classes), fill_value=0.0)
    out = pd.DataFrame({"road_km": L})
    for c in classes:
        out[f"road_km_{c}"] = by[c]
    return out.reset_index()


def bus_by_ward(pieces, trips, column):
    if len(pieces) != len(trips) or not (pieces["piece_id"].to_numpy() == trips["piece_id"].to_numpy()).all():
        raise ValueError("road pieces and piece_trips are in a different order")
    L = pieces["length_m"].to_numpy(float)
    T = np.nan_to_num(trips[column].to_numpy(float))
    d = pd.DataFrame({"ward_no": pieces["ward_no"].to_numpy(), "L": L, "covered": L * (T > 0), "trip_m": T * L})
    g = d.groupby("ward_no").sum()
    out = pd.DataFrame({"bus_covered_km": g["covered"] / 1000.0, "bus_covered_share": ratio(g["covered"], g["L"]),
                        "bus_trips_mean": ratio(g["trip_m"], g["L"])})
    return out.reset_index()


def repairs_by_ward(sel, schedulers, ward_ids):
    g = sel.groupby("ward_no")
    out = pd.DataFrame({"kept_potholes_33": g.size()}).reindex(ward_ids).fillna(0).astype(int)
    for s in schedulers:
        out[f"repaired_{s}"] = g[s].sum().reindex(ward_ids).fillna(0).astype(int)
    for s in schedulers:
        out[f"repaired_share_{s}"] = ratio(out[f"repaired_{s}"], out["kept_potholes_33"]).to_numpy()
    out.index.name = "ward_no"
    return out.reset_index()


def predictions_by_ward(pred, first_month):
    d = pred[pred["target_month"] >= first_month]
    g = d.groupby("ward_no")
    out = pd.DataFrame({
        "pred_months": g.size(),
        "pred_chicago_count": g["Chicago_count"].mean(),
        "pred_chicago_score": g["Chicago_score"].mean(),
        "pred_bengaluru_count": g["Bengaluru_count"].mean(),
        "pred_mean12_count": g["B1_mean12_count"].mean(),
        "target_complaints_2023_24": g["y_count"].sum(),
    })
    return out.reset_index()


def ward_neighbours(geoms, ward_ids, gap_m):
    arr = np.asarray(list(geoms), dtype=object)
    ids = np.asarray(list(ward_ids))
    tree = shapely.STRtree(arr)
    rows = []
    for i, g in enumerate(arr):
        for j in tree.query(g.buffer(gap_m), predicate="intersects"):
            if j != i and g.distance(arr[j]) <= gap_m:
                rows.append((int(ids[i]), int(ids[j])))
    out = pd.DataFrame(rows, columns=["ward_no", "neighbour_no"])
    return out.sort_values(["ward_no", "neighbour_no"]).reset_index(drop=True)


def neighbour_degree(nb, ward_ids):
    return nb.groupby("ward_no").size().reindex(list(ward_ids), fill_value=0)


def assemble(ward_table, road, bus, weights, by_year, repairs, preds, underreport_year=2022):
    t = ward_table.copy()
    for part in (road, bus, weights, by_year, repairs, preds):
        t = t.merge(part, on="ward_no", how="left", validate="one_to_one")
    t["complaints_per_road_km"] = ratio(t["complaints_2020_24"], t["road_km"]).to_numpy()
    t["underreport_ratio"] = ratio(t["complaints_2022"] if underreport_year == 2022 else t[f"citizen_{underreport_year}"], t["fms_potholes"]).to_numpy()
    t["road_spend_per_road_km_rs"] = ratio(t["road_spend_rs"], t["road_km"]).to_numpy()
    return t

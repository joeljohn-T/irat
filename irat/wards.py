"""
IRAT major project | Tier 5 (Fairness) | one row per Bengaluru ward.

Joins are always on ward NUMBER. Ward names are spelled differently in every
source, so names are converted through data/reference/ward_name_map.csv.
"""
import geopandas as gpd
import pandas as pd

from irat import config as C


def load_wards():
    """198 wards with census counts and areas recomputed from the map."""
    g = gpd.read_file(C.WARD_MAP)
    if g.crs is None:
        g = g.set_crs(4326)
    g["ward_no"] = g["WARD_NO"].astype(int)
    g["geometry"] = g.geometry.make_valid()
    # The census file lists ward 164 as 34,535 sq km, so its area column is not used
    g["area_km2"] = g.to_crs(C.UTM_BENGALURU).area / 1e6
    out = g[["ward_no", "WARD_NAME", "area_km2", "geometry"]].rename(columns={"WARD_NAME": "ward_name"})
    out["population"] = g["POP_TOTAL"].astype(int)
    out["households"] = g["TOT_HH"].astype(int)
    out["sc_st_share"] = (g["POP_SC"] + g["POP_ST"]) / g["POP_TOTAL"]
    out["literate_share"] = g["POP_LIT"] / g["POP_TOTAL"]
    out["worker_share"] = g["POP_WORK"] / g["POP_TOTAL"]
    out["density_per_km2"] = out["population"] / out["area_km2"]
    return out.sort_values("ward_no").reset_index(drop=True)


def load_complaints():
    """Pothole complaints 2020 to 2024 with ward number. Staff names are never read."""
    cols = ["Sub Category", "Grievance Date", "Ward Name", "Grievance Mode"]
    d = pd.read_csv(C.GRIEVANCES, usecols=cols, dtype=str)
    d = d[d["Sub Category"] == "Potholes"].copy()
    d["date"] = pd.to_datetime(d["Grievance Date"], errors="coerce")
    d = d[d["date"].dt.year.between(*C.COMPLAINT_YEARS)]
    names = pd.read_csv(C.WARD_NAMES).set_index("complaint_name")["ward_no"]
    d["ward_no"] = d["Ward Name"].map(names)
    d["citizen"] = d["Grievance Mode"].isin(C.CITIZEN_CHANNELS)
    return d[["date", "ward_no", "citizen"]]


def load_logged_potholes(wards):
    """Fix My Street 2022 records with the ward found from coordinates."""
    d = pd.read_csv(C.FIX_MY_STREET, low_memory=False)
    d["open_date"] = pd.to_datetime(d["Open_Date"], format="%d/%m/%Y")
    pts = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d["Longitude"], d["Latitude"]), crs=4326)
    hit = gpd.sjoin(pts, wards[["ward_no", "geometry"]], how="left", predicate="within")
    hit = hit[~hit.index.duplicated()]
    return pd.DataFrame(hit.drop(columns=["geometry", "index_right"]))


def load_road_spending():
    """Planned road spending per ward, 2018 to 2023, in rupees."""
    d = pd.read_csv(C.WORK_ORDERS, dtype=str)
    d = d[d["Ward No"].str.fullmatch(r"\d+", na=False)]
    num = lambda c: pd.to_numeric(d[c].str.replace(",", ""), errors="coerce").fillna(0)
    return pd.Series((num("Roads and Infrastructure") + num("Roads and Drains")).to_numpy(),
                     index=d["Ward No"].astype(int), name="road_spend_rs")


def build_ward_table():
    """Join every source. Returns the table and the numbers used to check it."""
    wards, comp = load_wards(), load_complaints()
    logged, spend = load_logged_potholes(wards), load_road_spending()
    t = pd.DataFrame(wards.drop(columns="geometry")).set_index("ward_no")
    count = lambda d: d.groupby("ward_no").size().reindex(t.index).fillna(0).astype(int)

    y22 = comp["date"].dt.year == 2022
    t["complaints_2020_24"] = count(comp[comp["citizen"]])
    t["complaints_2020_24_all_channels"] = count(comp)
    t["complaints_2022"] = count(comp[comp["citizen"] & y22])
    t["complaints_per_1000"] = 1000 * t["complaints_2020_24"] / t["population"]

    accepted = logged["Status"] != "Rejected"
    job = (logged["Type_of_Wo"] == "Pothole") & (logged["Area__in_s"] > 0)
    t["logged_2022"] = count(logged)
    t["logged_2022_not_rejected"] = count(logged[accepted])
    t["pothole_jobs_2022"] = count(logged[job])
    t["pothole_job_cost_rs"] = logged[job].groupby("ward_no")["Total_Esti"].sum().reindex(t.index).fillna(0)

    t["road_spend_rs"] = spend.reindex(t.index)
    t["road_spend_per_person_rs"] = t["road_spend_rs"] / t["population"]
    checks = {
        "complaints": len(comp), "complaints_citizen": int(comp["citizen"].sum()),
        "complaints_no_ward": int(comp["ward_no"].isna().sum()),
        "logged": len(logged), "logged_no_ward": int(logged["ward_no"].isna().sum()),
        "label_agrees": float((logged["Ward_Name"].str.extract(r"\((\d+)\)")[0].astype(float) == logged["ward_no"]).mean()),
    }
    return t.reset_index(), checks

import numpy as np
import pandas as pd

from irat import config as C
from irat import sim_truth as S

STREAM = 37


def load_inputs():
    pieces = pd.read_csv(C.PROCESSED / "osm" / "road_pieces.csv.gz")
    fms = pd.read_csv(C.FIX_MY_STREET, dtype=str)
    return dict(pieces=pieces, counts=S.fms_ward_counts(fms), standing=len(S.fms_potholes(fms)), probs={})


def piece_probs(inp, mode):
    if mode not in inp["probs"]:
        pieces = inp["pieces"]
        inp["probs"][mode] = S.piece_probabilities(pieces["ward_no"].to_numpy(), pieces["length_m"].to_numpy(), mode, inp["counts"])
    return inp["probs"][mode]


def truth_for(seed, mode, inp, repair_median=None, arrival_scale=None, monsoon_mult=None):
    repair_median = C.SIM_REPAIR_MEDIAN_DAYS if repair_median is None else repair_median
    arrival_scale = C.SIM_ARRIVAL_SCALE if arrival_scale is None else arrival_scale
    monsoon_mult = C.SIM_MONSOON_MULT if monsoon_mult is None else monsoon_mult
    mean = S.mean_from_median(repair_median)
    months = S.day_months(C.SIM_START_DATE, C.SIM_DAYS)
    rates = S.arrival_rates(inp["standing"], mean, arrival_scale, months, C.SIM_MONSOON_MONTHS, monsoon_mult)
    return S.make_truth(seed, piece_probs(inp, mode), inp["standing"], mean, rates, arrival_scale)


def ward_index(ward_nos, pieces):
    order = pd.Index(np.sort(np.asarray(ward_nos)))
    idx = order.get_indexer(pieces["ward_no"].to_numpy())
    if (idx < 0).any():
        raise ValueError("a road piece has a ward number that is not in the ward list")
    return order, idx


def target_per_year(table, years=None, dup_share=None):
    years = C.FAIR_COMPLAINT_YEARS if years is None else years
    dup_share = C.COMPLAINT_DUP_SHARE if dup_share is None else dup_share
    if not 0 < dup_share <= 1:
        raise ValueError("dup_share must be in (0, 1]")
    cols = [f"citizen_{y}" for y in years]
    return table[cols].mean(axis=1).to_numpy(float) * dup_share


def days_standing(appear, repair, days):
    return np.clip(np.minimum(np.asarray(repair, np.int64), days) - np.asarray(appear, np.int64), 0, None)


def expected_by_ward(ward_idx, m, h, n_wards, n_seeds):
    h = np.asarray(h, float)
    hh = h[ward_idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        term = -np.expm1(np.where(m > 0, m * np.log1p(-hh), 0.0))
    term = np.where(hh >= 1.0, (m > 0).astype(float), term)
    return np.bincount(ward_idx, weights=term, minlength=n_wards) / n_seeds


def solve_hazard(ward_idx, m, target, n_wards, n_seeds, tol=None, iters=60):
    tol = C.COMPLAINT_CALIB_TOL if tol is None else tol
    target = np.asarray(target, float)
    cap = expected_by_ward(ward_idx, m, np.ones(n_wards), n_wards, n_seeds)
    lo, hi = np.zeros(n_wards), np.ones(n_wards)
    for _ in range(iters):
        mid = (lo + hi) / 2
        e = expected_by_ward(ward_idx, m, mid, n_wards, n_seeds)
        up = e < target
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    h = (lo + hi) / 2
    reach = target <= cap
    h = np.where(target <= 0, 0.0, np.where(reach, h, 1.0))
    exp = expected_by_ward(ward_idx, m, h, n_wards, n_seeds)
    with np.errstate(divide="ignore", invalid="ignore"):
        matched = np.where(target > 0, np.abs(exp - target) <= tol * target, exp <= 0)
    return h, exp, cap, matched


def complaint_days(seed, appear, repair, ward_idx, h, days=None):
    days = C.SIM_DAYS if days is None else days
    appear = np.asarray(appear, np.int64)
    repair = np.asarray(repair, np.int64)
    hh = np.asarray(h, float)[ward_idx]
    rng = np.random.default_rng([seed, STREAM])
    u = 1.0 - rng.random(len(appear))
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.floor(np.log(u) / np.log1p(-hh)) + 1.0
    g = np.where(hh >= 1.0, 1.0, np.where(hh <= 0.0, np.inf, g))
    day = np.where(np.isfinite(g), appear + np.minimum(g, 1e9).astype(np.int64) - 1, -1)
    ok = (day >= 0) & (day < np.minimum(repair, days))
    return np.where(ok, day, -1).astype(np.int64)


def counts_by_ward(cday, ward_idx, n_wards):
    got = np.asarray(cday) >= 0
    return np.bincount(np.asarray(ward_idx)[got], minlength=n_wards)


def known_share_by_ward(cday, ward_idx, n_wards):
    ward_idx = np.asarray(ward_idx)
    n = np.bincount(ward_idx, minlength=n_wards).astype(float)
    k = np.bincount(ward_idx[np.asarray(cday) >= 0], minlength=n_wards).astype(float)
    out = np.full(n_wards, np.nan)
    np.divide(k, n, out=out, where=n > 0)
    return out, n

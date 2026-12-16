"""
IRAT major project | Phase 4 | simulated potholes (truth), used by script 19 and the scripts after it.

A pothole sits on one road piece, appears on a day and is repaired on a later day (it exists on the days
appear_day <= t < repair_day). No growth. Everything here is a plain function of its inputs and a seed, so
a run can be repeated exactly. Numbers that are not measured are [Assumed] in config.py.
"""
import math

import numpy as np
import pandas as pd

FMS_DONE = ("Work Done", "Resolved", "Work Done with Addendum")


def mean_from_median(median_days):
    """Mean repair delay of an exponential delay with the given median: median / ln 2."""
    if median_days <= 0:
        raise ValueError("median must be positive")
    return median_days / math.log(2)


def day_months(start_date, days):
    """Calendar month (1 to 12) of every simulated day."""
    return pd.date_range(start_date, periods=days, freq="D").month.to_numpy()


def arrival_rates(standing, mean_delay, scale, months, monsoon_months, mult):
    """Expected new potholes per day for the whole city. In steady state arrivals x mean delay = stock, so
    the base rate is scale x standing / mean delay; in the monsoon months it is multiplied by `mult`."""
    if mean_delay <= 0:
        raise ValueError("mean delay must be positive")
    base = scale * standing / mean_delay
    return base * np.where(np.isin(months, list(monsoon_months)), float(mult), 1.0)


# ---------------- Fix My Street 2022 ----------------
def parse_fms_ward(ward_name):
    """Ward number from 'Anjanapura (196)'; NaN when the text has no number in brackets at the end."""
    return pd.to_numeric(ward_name.astype(str).str.extract(r"\((\d+)\)\s*$")[0], errors="coerce")


def fms_potholes(fms):
    """FMS rows that are potholes and not Rejected or Transferred, with their ward number."""
    p = fms[(fms["Type_of_Wo"] == "Pothole") & ~fms["Status"].isin(["Rejected", "Transferred"])].copy()
    p["ward_no"] = parse_fms_ward(p["Ward_Name"])
    return p


def fms_ward_counts(fms):
    """Number of FMS potholes per ward number (rows without a ward number are not counted)."""
    p = fms_potholes(fms)
    return p.dropna(subset=["ward_no"]).groupby(p["ward_no"].astype("Int64")).size().rename("fms_potholes")


def fms_done_by(fms, days_list, censor_date="2022-06-18"):
    """Share of FMS potholes repaired by each day count: Kaplan-Meier on (opened -> last status date), done =
    Work Done / Resolved / Work Done with Addendum; open ones are censored at the export date. Last status
    date = 'commentdat'. [Measured, a survival estimate; the real repair date is not in the file]."""
    p = fms_potholes(fms)
    opened = pd.to_datetime(p["Open_Date"], format="%d/%m/%Y", errors="coerce")
    last = pd.to_datetime(p["commentdat"], format="%d/%m/%Y", errors="coerce")
    done = p["Status"].isin(FMS_DONE)
    dur = ((last.where(done, pd.Timestamp(censor_date)) - opened).dt.days).clip(lower=0)
    t = pd.DataFrame({"t": dur, "e": done.astype(int)}).dropna()
    n = len(t)
    surv, S = {}, 1.0
    for day, g in t.sort_values("t").groupby("t"):
        ev = int(g["e"].sum())
        if ev:
            S *= 1.0 - ev / n
        n -= len(g)
        surv[int(day)] = S
    days = np.array(sorted(surv))
    out = {}
    for k in days_list:
        ks = days[days <= k]
        out[k] = 1.0 - (surv[int(ks[-1])] if len(ks) else 1.0)
    return out


# ---------------- where potholes go ----------------
def piece_probabilities(ward_no, length_m, mode, ward_counts=None):
    """Probability that a new pothole lands on each road piece (sums to 1).
    P2: even per road km, so proportional to piece length.
    P1: a ward gets its share of the FMS potholes (wards without FMS potholes get none); inside the ward
        proportional to piece length. Wards in FMS without road pieces are left out and the rest renormalised."""
    w = np.asarray(ward_no)
    L = np.asarray(length_m, float)
    if (L <= 0).any():
        raise ValueError("piece lengths must be positive")
    if mode == "P2":
        return L / L.sum()
    if mode != "P1":
        raise ValueError("mode must be P1 or P2")
    ward_len = pd.Series(L).groupby(w).sum()
    cnt = ward_counts.reindex(ward_len.index).fillna(0).astype(float)
    if cnt.sum() <= 0:
        raise ValueError("no FMS potholes in any ward with road")
    share = cnt / cnt.sum()
    p = L * share.reindex(w).to_numpy() / ward_len.reindex(w).to_numpy()
    return p / p.sum()


def draw_pieces(rng, probs, n):
    """n piece indices drawn with the given probabilities (one cumulative sum and one search)."""
    cdf = np.cumsum(probs)
    cdf /= cdf[-1]
    return np.minimum(np.searchsorted(cdf, rng.random(n), side="right"), len(probs) - 1)


# ---------------- the truth of one run ----------------
def make_truth(seed, probs, standing, mean_delay, rates, scale=1.0):
    """Potholes of one simulated year.
    standing: standing potholes at day 0 before scale (FMS); rates: expected new potholes per day (len = days;
    day 0 is the starting stock, arrivals begin on day 1); mean_delay: mean days to repair (daily chance 1/mean,
    so the delay is geometric, the discrete exponential; a pothole that exists on day 0 has the same remaining
    delay, as the exponential has no memory).
    Draw order is fixed (stock, arrivals, delays, places), so for one seed P1 and P2 differ only in places.
    Returns DataFrame: piece_idx, appear_day, repair_day (first day it no longer exists), initial."""
    if mean_delay < 1.0:
        raise ValueError("mean delay must be at least 1 day")
    rates = np.asarray(rates, float)
    days = len(rates)
    rng = np.random.default_rng(seed)
    n0 = int(rng.poisson(scale * standing))
    per_day = rng.poisson(np.where(np.arange(days) == 0, 0.0, rates))
    appear = np.concatenate([np.zeros(n0, np.int32), np.repeat(np.arange(days, dtype=np.int32), per_day)])
    life = rng.geometric(1.0 / mean_delay, size=len(appear)).astype(np.int64)
    piece = draw_pieces(rng, probs, len(appear)).astype(np.int32)
    return pd.DataFrame({"piece_idx": piece, "appear_day": appear, "repair_day": (appear + life).astype(np.int64),
                         "initial": np.arange(len(appear)) < n0})


def stock_by_day(appear_day, repair_day, days):
    """Number of potholes that exist on each day 0..days-1."""
    diff = np.zeros(days + 1, np.int64)
    np.add.at(diff, np.clip(np.asarray(appear_day), 0, days), 1)
    np.add.at(diff, np.clip(np.asarray(repair_day), 0, days), -1)
    return np.cumsum(diff)[:days]

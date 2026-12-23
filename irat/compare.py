import numpy as np
import pandas as pd

from . import config as C
from . import dash as D

NEVER = 10 ** 6
OUTCOMES = ("new_only", "both", "old_only", "neither")
OUTCOME_NAMES = {
    "new_only": "Only the new map clears it",
    "both": "Both maps clear it",
    "old_only": "Only the old map clears it",
    "neither": "Neither map clears it",
}
FILES = ("old_flags.csv.gz", "daily.csv", "repairs.csv", "examples.csv", "summary_50.json")


def saved_files():
    return [C.CMP_RESULTS / f for f in FILES]


def next_true(m):
    t = np.arange(m.shape[0])[:, None]
    return np.minimum.accumulate(np.where(m, t, NEVER)[::-1], axis=0)[::-1]


def outcome(old_clears, new_clears):
    return np.where(new_clears, np.where(old_clears, "both", "new_only"), np.where(old_clears, "old_only", "neither"))


def repair_events(old, new, count):
    old, new, count = np.asarray(old, bool), np.asarray(new, bool), np.asarray(count)
    if not old.shape == new.shape == count.shape:
        raise ValueError("the two maps and the pothole counts must have the same shape")
    day, cell = np.nonzero((count[1:] == 0) & (count[:-1] > 0))
    day = day + 1
    both = old[day - 1, cell] & new[day - 1, cell]
    day, cell = day[both], cell[both]
    refill = next_true(count > 0)[day, cell]
    off_old, off_new = next_true(~old)[day, cell], next_true(~new)[day, cell]
    old_clears, new_clears = off_old < np.minimum(refill, NEVER), off_new < np.minimum(refill, NEVER)
    return pd.DataFrame(dict(day=day, cell=cell, empty_until=np.minimum(refill, count.shape[0]), empty_days=np.minimum(refill, count.shape[0]) - day,
                             old_clears=old_clears, new_clears=new_clears, old_days=np.where(old_clears, off_old - day, -1), new_days=np.where(new_clears, off_new - day, -1),
                             outcome=outcome(old_clears, new_clears)))


def shares(events):
    n = len(events)
    counts = {k: int((events["outcome"] == k).sum()) for k in OUTCOMES}
    return dict(repairs=n, counts=counts, old_cleared=int(events["old_clears"].sum()), new_cleared=int(events["new_clears"].sum()),
                old_share=float(events["old_clears"].mean()) if n else float("nan"), new_share=float(events["new_clears"].mean()) if n else float("nan"))


def typical(events, days):
    rows = []
    inside = events[(events["day"] >= C.CMP_BEFORE_DAYS) & (events["day"] + C.CMP_AFTER_DAYS < days)]
    for k in OUTCOMES:
        g = inside[inside["outcome"] == k]
        if g.empty:
            continue
        rows.append(g.assign(off=(g["empty_days"] - g["empty_days"].median()).abs()).sort_values(["off", "day", "cell"]).iloc[0])
    return pd.DataFrame(rows).drop(columns="off").reset_index(drop=True) if rows else events.iloc[:0]


def example_days(picked, old, new, count, post, n_pass):
    parts = []
    for r in picked.itertuples():
        t = np.arange(r.day - C.CMP_BEFORE_DAYS, r.day + C.CMP_AFTER_DAYS + 1)
        parts.append(pd.DataFrame(dict(outcome=r.outcome, day=t, from_repair=t - r.day, potholes=count[t, r.cell], passes=n_pass[t, r.cell], belief=np.round(post[t, r.cell].astype(float), C.DASH_POST_DECIMALS),
                                       old_flag=old[t, r.cell], new_flag=new[t, r.cell])))
    return pd.concat(parts, ignore_index=True)


def to_runs(flags, cells):
    f = np.asarray(flags, bool).astype(np.int8)
    edge = np.diff(np.vstack([np.zeros((1, f.shape[1]), np.int8), f, np.zeros((1, f.shape[1]), np.int8)]), axis=0).T
    c0, start = np.nonzero(edge == 1)
    c1, end = np.nonzero(edge == -1)
    if not (c0 == c1).all():
        raise ValueError("flag runs do not pair up")
    return pd.DataFrame(dict(cell=np.asarray(cells, dtype=object)[c0], start=start, end=end))


def from_runs(runs, cells, days):
    pos = pd.Series(np.arange(len(cells)), index=list(cells))
    if not runs["cell"].isin(pos.index).all():
        raise ValueError("a flagged cell is not on the map")
    edge = np.zeros((days + 1, len(cells)), np.int32)
    c = pos.loc[runs["cell"]].to_numpy()
    np.add.at(edge, (runs["start"].to_numpy(), c), 1)
    np.add.at(edge, (runs["end"].to_numpy(), c), -1)
    return np.cumsum(edge, axis=0)[:days] > 0


def daily(old, new, count):
    has = np.asarray(count) > 0
    out = dict(day=np.arange(len(has)), with_pothole=has.sum(axis=1))
    for name, f in (("old", np.asarray(old, bool)), ("new", np.asarray(new, bool))):
        out[f"{name}_flagged"] = f.sum(axis=1)
        out[f"{name}_false"] = (f & ~has).sum(axis=1)
        out[f"{name}_missed"] = (~f & has).sum(axis=1)
    return pd.DataFrame(out)


def missed_share(table, name):
    total = int(table["with_pothole"].sum())
    return float(table[f"{name}_missed"].sum() / total) if total else float("nan")


def day_state(flags, count, day):
    return D.cell_day_state(np.asarray(flags)[day:day + 1].astype(float), np.asarray(count)[day:day + 1], 0)


def spans(values):
    v = np.r_[False, np.asarray(values, bool), False].astype(np.int8)
    d = np.diff(v)
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))

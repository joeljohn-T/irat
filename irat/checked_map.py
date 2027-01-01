import numpy as np
import pandas as pd

from . import config as C

SEED = 321
CASE = "W50"
SETTING = "locked"
MISTAKES = "random"
RESULTS = C.RESULTS / "phase8_74_checked_map"
YEAR = "year_321.csv.gz"
SUMMARY = "summary_74.json"
FLAG, POTHOLE, VISIBLE = 1, 2, 4


def pack(flags, count, count_visible):
    flags, there, seen = (np.asarray(x) > 0 for x in (flags, count, count_visible))
    if not flags.shape == there.shape == seen.shape:
        raise ValueError("the tables have different sizes")
    if (seen & ~there).any():
        raise ValueError("a cell cannot hold a visible pothole without a pothole")
    return (FLAG * flags + POTHOLE * there + VISIBLE * seen).astype(np.uint8)


def unpack(codes):
    codes = np.asarray(codes, np.uint8)
    if codes.max(initial=0) > FLAG + POTHOLE + VISIBLE:
        raise ValueError("unknown code")
    return tuple((codes & bit) > 0 for bit in (FLAG, POTHOLE, VISIBLE))


def to_table(codes, cells, dates):
    if codes.shape != (len(dates), len(cells)):
        raise ValueError("the codes do not fit the days and the cells")
    return pd.concat([pd.DataFrame(dict(day=np.arange(len(dates)), date=list(dates))), pd.DataFrame(codes, columns=list(cells))], axis=1)


def from_table(table, cells):
    if list(table.columns[2:]) != list(cells):
        raise ValueError("the saved cells differ from the cells on the map")
    return table.iloc[:, 2:].to_numpy(np.uint8)


def share(top, bottom):
    return float(top) / float(bottom) if bottom else float("nan")


def year_numbers(codes):
    flag, there, seen = unpack(codes)
    return dict(found_share=share((flag & seen).sum(), seen.sum()), false_share=share((flag & ~there).sum(), (~there).sum()), fa_cell_days=int((flag & ~there).sum()), flagged_cell_days=int(flag.sum()))


def day_state(codes, day):
    flag, there, seen = unpack(np.asarray(codes)[day])
    return dict(flagged=flag, has_pothole=there, false_alarm=flag & ~there, missed=there & ~flag, hit=flag & there, out_of_sight=there & ~seen & ~flag)


def saved_row(rows):
    r = rows[(rows["case"] == CASE) & (rows["setting"] == SETTING) & (rows["mistakes"] == MISTAKES) & (rows["seed"] == SEED)]
    if len(r) != 1:
        raise ValueError("script 67 has no single row for this year")
    return r.iloc[0]

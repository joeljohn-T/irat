import colorsys
import re

from . import config as C
from . import dash as D

STREAMLIT_RED = (255, 75, 75)
STREAMLIT_BLUE = (28, 131, 225)
BOOTSTRAP_BLUE = (13, 110, 253)
DEFAULT_COLOURS = {"streamlit red": STREAMLIT_RED, "streamlit blue": STREAMLIT_BLUE, "bootstrap blue": BOOTSTRAP_BLUE}
PAGES = ("overview", "compare", "potholes", "route", "city-map", "predict", "decide", "fairness", "evidence")
RETIRED_PAGES = ("demo", "replay")
HUE_BUCKET_DEG = 40
SATURATION_MIN = 0.25


def parse_rgb(text):
    m = re.match(r"rgba?\(\s*(\d+)[,\s]+(\d+)[,\s]+(\d+)(?:[,\s/]+([\d.]+%?))?\s*\)", text.strip())
    if not m:
        return None
    r, g, b = (int(m.group(i)) for i in (1, 2, 3))
    a = m.group(4)
    if a is not None:
        alpha = float(a[:-1]) / 100 if a.endswith("%") else float(a)
        if alpha == 0:
            return None
    return (r, g, b)


def is_default_colour(rgb, tol=6):
    return [n for n, c in DEFAULT_COLOURS.items() if all(abs(a - b) <= tol for a, b in zip(rgb, c))]


def is_pure_black_on_white(fg, bg):
    return fg == (0, 0, 0) and bg == (255, 255, 255)


def hue_of(rgb):
    h, s, v = colorsys.rgb_to_hsv(*(x / 255 for x in rgb))
    if s < SATURATION_MIN or v < 0.15:
        return None
    return h * 360


def hue_buckets(colours, width=HUE_BUCKET_DEG):
    hues = sorted(h for h in (hue_of(c) for c in colours) if h is not None)
    if not hues:
        return []
    groups = [[hues[0]]]
    for h in hues[1:]:
        if h - groups[-1][-1] <= width / 2:
            groups[-1].append(h)
        else:
            groups.append([h])
    if len(groups) > 1 and groups[0][0] + 360 - groups[-1][-1] <= width / 2:
        groups[0] = groups.pop() + groups[0]
    return [sum(g) / len(g) % 360 for g in groups]


def ramp_greyscale_ok():
    return D.ramp_is_monotone(D.SEQUENTIAL)


def result_row(page, width, check, passed, detail):
    outcome = "N/A" if passed is None else ("PASS" if passed else "FAIL")
    return dict(page=page, width=width, check=check, result=outcome, detail=detail)


def hue_check(colours):
    found = hue_buckets(colours)
    return len(found) <= C.DASH_MAX_HUES, found

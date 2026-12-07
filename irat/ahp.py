"""
IRAT major project | Tier 4 (Decide) | crisp AHP baseline from the minor project.

Chang's fuzzy AHP and TOPSIS are added beside this in Phase 6. This file only
has to reproduce the locked minor-project numbers.
"""
import numpy as np
from scipy.stats import spearmanr

from irat import config as C


def weights_and_cr(pairwise=C.AHP_PAIRWISE):
    """Weights from column normalisation, and the consistency ratio."""
    m = np.asarray(pairwise, dtype=float)
    n = len(m)
    w = (m / m.sum(axis=0)).mean(axis=1)
    lam = np.mean((m @ w) / w)
    return w, (lam - n) / (n - 1) / C.AHP_RANDOM_INDEX[n]


def criteria(zones):
    """Severity, traffic and confidence scores (0 to 1) as one array."""
    severity = zones["avg_severity"].map(C.SEVERITY_SCORE).fillna(C.SEVERITY_SCORE["Unknown"])
    return np.column_stack([severity, zones["traffic_density"], zones["zone_confidence"].clip(0, 1)])


def label(score):
    if score >= C.PRIORITY_HIGH:
        return "High"
    return "Medium" if score >= C.PRIORITY_MEDIUM else "Low"


def sensitivity(x, weights=C.AHP_WEIGHTS, changes=(-0.2, -0.1, 0.1, 0.2)):
    """Rank correlation with the baseline after changing one weight at a time."""
    base = np.asarray(weights, dtype=float)
    out = []
    for i in range(len(base)):
        for c in changes:
            w = base.copy()
            w[i] *= 1 + c
            out.append(spearmanr(x @ base, x @ (w / w.sum()))[0])
    return np.array(out)

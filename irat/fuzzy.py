import numpy as np
from scipy.stats import kendalltau

from irat import config as C

SCORE_DECIMALS = 12


def fuzzy_matrix(pairwise, spread):
    base = np.asarray(pairwise, dtype=float)
    n = len(base)
    out = np.ones((n, n, 3))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            x = base[i, j]
            if x > 1:
                out[i, j] = (max(x - spread, 1.0), x, x + spread)
            elif x < 1:
                y = base[j, i]
                lo, mid, hi = max(y - spread, 1.0), y, y + spread
                out[i, j] = (1 / hi, 1 / mid, 1 / lo)
    return out


def _possibility(a, b):
    if a[1] >= b[1]:
        return 1.0
    if b[0] >= a[2]:
        return 0.0
    denom = (a[1] - a[2]) - (b[1] - b[0])
    return 0.0 if denom == 0 else (b[0] - a[2]) / denom


def chang_weights(pairwise=C.AHP_PAIRWISE, spread=1.0):
    m = fuzzy_matrix(pairwise, spread)
    rows = m.sum(axis=1)
    tot = rows.sum(axis=0)
    s = np.column_stack([rows[:, 0] / tot[2], rows[:, 1] / tot[1], rows[:, 2] / tot[0]])
    n = len(s)
    d = np.array([min(_possibility(s[i], s[k]) for k in range(n) if k != i) for i in range(n)])
    total = d.sum()
    return d / total if total > 0 else np.full(n, 1.0 / n)


def buckley_weights(pairwise=C.AHP_PAIRWISE, spread=1.0):
    m = fuzzy_matrix(pairwise, spread)
    r = np.exp(np.log(m).mean(axis=1))
    tot = r.sum(axis=0)
    w = np.column_stack([r[:, 0] / tot[2], r[:, 1] / tot[1], r[:, 2] / tot[0]]).mean(axis=1)
    return w / w.sum()


def weighted_score(x, w):
    return np.asarray(x, dtype=float) @ np.asarray(w, dtype=float)


def topsis_score(x, w):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return np.zeros(0)
    norm = np.sqrt((x ** 2).sum(axis=0))
    r = np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)
    v = r * np.asarray(w, dtype=float)
    best, worst = v.max(axis=0), v.min(axis=0)
    d_best = np.sqrt(((v - best) ** 2).sum(axis=1))
    d_worst = np.sqrt(((v - worst) ** 2).sum(axis=1))
    total = d_best + d_worst
    return np.divide(d_worst, total, out=np.full(len(x), 0.5), where=total > 0)


def harm_score(s, t, r):
    return np.asarray(s, dtype=float) * np.asarray(t, dtype=float) * np.asarray(r, dtype=float)


def top_count(n, share=C.TOP_K):
    return 0 if n == 0 else max(1, int(round(share * n)))


def topk_weights(score, k):
    s = np.asarray(score, dtype=float)
    n = len(s)
    out = np.zeros(n)
    if k <= 0 or n == 0:
        return out
    k = min(k, n)
    cut = np.partition(s, n - k)[n - k]
    out[s > cut] = 1.0
    tied = s == cut
    out[tied] = (k - out.sum()) / tied.sum()
    return out


def overlap(wa, wb):
    total = float(np.sum(wa))
    return float("nan") if total <= 0 else float(np.minimum(wa, wb).sum() / total)


def tau_b(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(kendalltau(a, b)[0])


def verdict(low, high, bound):
    if not np.isfinite(low) or not np.isfinite(high):
        return "NOT COMPUTED"
    if low >= bound:
        return "SAME LIST"
    if high < bound:
        return "DIFFERENT LIST"
    return "UNCLEAR"

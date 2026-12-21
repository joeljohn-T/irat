import numpy as np
from scipy import sparse
from scipy.stats import rankdata

TINY = 1e-9


def corr_rows(x, y, w=None):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    w = np.ones_like(x) if w is None else np.asarray(w, float)
    sw = w.sum(axis=1, keepdims=True)
    dx = x - (w * x).sum(axis=1, keepdims=True) / sw
    dy = y - (w * y).sum(axis=1, keepdims=True) / sw
    cov = (w * dx * dy).sum(axis=1)
    den = np.sqrt((w * dx * dx).sum(axis=1) * (w * dy * dy).sum(axis=1))
    out = np.full(len(cov), np.nan)
    np.divide(cov, den, out=out, where=den > TINY)
    return out


def spearman_rows(x, y):
    return corr_rows(rankdata(x, axis=1), rankdata(y, axis=1))


def weighted_spearman_rows(x, y, w):
    return corr_rows(rankdata(x, axis=1), rankdata(y, axis=1), w)


def partial_spearman_rows(x, y, z):
    rxy, rxz, ryz = spearman_rows(x, y), spearman_rows(x, z), spearman_rows(y, z)
    den = np.sqrt(np.clip((1 - rxz ** 2) * (1 - ryz ** 2), 0, None))
    out = np.full(len(rxy), np.nan)
    np.divide(rxy - rxz * ryz, den, out=out, where=den > TINY)
    return out


def group_size(m, q):
    return max(1, int(np.floor(m / q + 0.5)))


def fifths_ratio_rows(t, y, q):
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    k = group_size(t.shape[1], q)
    order = np.argsort(-t, axis=1, kind="stable")
    ys = np.take_along_axis(y, order, axis=1)
    top = ys[:, :k].mean(axis=1)
    bottom = ys[:, -k:].mean(axis=1)
    out = np.full(len(top), np.nan)
    np.divide(top, bottom, out=out, where=bottom != 0)
    return out


def boot_indices(m, n_boot, seed):
    return np.random.default_rng(seed).integers(0, m, size=(n_boot, m))


def interval(boots, conf):
    b = np.asarray(boots, float)
    ok = b[~np.isnan(b)]
    if len(ok) == 0:
        return np.nan, np.nan, np.nan, len(b)
    lo, hi = np.percentile(ok, [50 * (1 - conf), 50 * (1 + conf)])
    p = min(1.0, 2 * min((np.sum(ok <= 0) + 1) / (len(ok) + 1), (np.sum(ok >= 0) + 1) / (len(ok) + 1)))
    return float(lo), float(hi), float(p), int(len(b) - len(ok))


def verdict(lo, hi, directional):
    if np.isnan(lo) or np.isnan(hi):
        return "UNDEFINED"
    if directional:
        return "GAP" if hi < 0 else ("REVERSE" if lo > 0 else "NO GAP FOUND")
    return "NEGATIVE" if hi < 0 else ("POSITIVE" if lo > 0 else "NO LINK")


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def row_standardised(pairs, ward_ids):
    ids = list(ward_ids)
    pos = {w: i for i, w in enumerate(ids)}
    sub = pairs[pairs["ward_no"].isin(pos) & pairs["neighbour_no"].isin(pos)].drop_duplicates()
    r = sub["ward_no"].map(pos).to_numpy()
    c = sub["neighbour_no"].map(pos).to_numpy()
    A = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(ids), len(ids)))
    deg = np.asarray(A.sum(axis=1)).ravel()
    has = deg > 0
    A = A[has][:, has]
    W = (sparse.diags(1.0 / deg[has]) @ A).tocsr()
    return W, [w for w, h in zip(ids, has) if h]


def moran_test(values, pairs, n_perm, seed):
    v = values.dropna()
    W, kept = row_standardised(pairs, list(v.index))
    out = dict(n=len(kept), dropped=len(v) - len(kept), I=np.nan, p=np.nan)
    if len(kept) < 3:
        return out
    z = rankdata(v.loc[kept].to_numpy(float))
    zc = z - z.mean()
    den = float((zc ** 2).sum())
    if den <= TINY:
        return out
    obs = float(zc @ (W @ zc) / den)
    rng = np.random.default_rng(seed)
    P = np.stack([rng.permutation(zc) for _ in range(n_perm)])
    sim = ((W @ P.T).T * P).sum(axis=1) / den
    out["I"] = obs
    out["p"] = float((1 + np.sum(sim >= obs - 1e-12)) / (n_perm + 1))
    return out

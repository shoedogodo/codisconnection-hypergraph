"""Co-disconnection hypergraph construction (paper Sec. III-B, Algorithm 1).

A hyperedge groups atlas regions whose WMH-related disconnection co-varies across
participants beyond total lesion burden.
"""
import numpy as np


def zcol(S):
    """Standardise each column (region) to mean 0, SD 1."""
    S = np.asarray(S, float)
    return (S - S.mean(0)) / (S.std(0) + 1e-9)


def residualize_global(S, train=None):
    """Regress each region's disconnection on [1, global disconnection] and standardise.

    S : (n, R) regional disconnection (e.g. SDC). Global disconnection g_i is the row mean.
    train : optional index array; coefficients and scaling are estimated on these rows only.
    """
    S = np.asarray(S, float)
    tr = np.arange(len(S)) if train is None else np.asarray(train)
    g = S.mean(1, keepdims=True)
    X = np.column_stack([np.ones(len(S)), g])
    B = np.linalg.lstsq(X[tr], S[tr], rcond=None)[0]
    Rs = S - X @ B
    return (Rs - Rs[tr].mean(0)) / (Rs[tr].std(0) + 1e-9)


def codisconnection_matrix(S, train=None):
    """Residual co-disconnection matrix C (R x R): correlation of residualised regional disconnection."""
    Rs = residualize_global(S, train)
    tr = np.arange(len(S)) if train is None else np.asarray(train)
    return np.nan_to_num(np.corrcoef(Rs[tr].T))


def _kmeans_numpy(F, k, n_init=20, seed=0, iters=300):
    """k-means++ fallback used only when scikit-learn is unavailable."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        cent = [F[rng.integers(len(F))]]
        for _ in range(k - 1):
            d = np.min([((F - c) ** 2).sum(1) for c in cent], 0)
            cent.append(F[rng.choice(len(F), p=d / d.sum())])
        cent = np.array(cent)
        for _ in range(iters):
            lab = ((F[:, None] - cent[None]) ** 2).sum(2).argmin(1)
            new = np.array([F[lab == j].mean(0) if (lab == j).any() else cent[j] for j in range(k)])
            if np.allclose(new, cent):
                break
            cent = new
        inertia = ((F - cent[lab]) ** 2).sum()
        if best is None or inertia < best[0]:
            best = (inertia, lab)
    return best[1]


def build_hypergraph(S, k, n_init=20, seed=0, train=None, C=None):
    """Learn k disjoint co-disconnection hyperedges.

    Clusters the rows of the co-disconnection matrix C (each row is a region's
    co-disconnection profile) with k-means++ (n_init initialisations, lowest inertia).
    Returns integer labels (R,), hyperedge j = {r : labels[r] == j}.
    The paper used scikit-learn KMeans(k, n_init=20, random_state=0).
    """
    if C is None:
        C = codisconnection_matrix(S, train)
    try:
        from sklearn.cluster import KMeans
        return KMeans(k, n_init=n_init, random_state=seed).fit_predict(C)
    except ImportError:
        return _kmeans_numpy(C, k, n_init, seed)


def incidence(labels):
    """Incidence matrix H (R x k) of a partition: H[r, j] = 1 if region r is in hyperedge j."""
    labels = np.asarray(labels)
    return np.eye(labels.max() + 1)[labels]


def hyperedge_features(S, labels):
    """Mean disconnection of each hyperedge's member regions: X = S H De^-1, shape (n, k)."""
    labels = np.asarray(labels)
    M = np.zeros((labels.max() + 1, len(labels)))
    M[labels, np.arange(len(labels))] = 1
    M /= M.sum(1, keepdims=True)
    return np.asarray(S, float) @ M.T


def hgnn_operator(H, w=None):
    """HGNN propagation operator Dv^-1/2 H W De^-1 H^T Dv^-1/2 (works for any incidence H)."""
    H = np.asarray(H, float)
    w = np.ones(H.shape[1]) if w is None else np.asarray(w, float)
    dv = (H * w).sum(1)
    de = H.sum(0)
    return (H * w / de) @ H.T / np.sqrt(np.outer(dv, dv))


def adjusted_rand_index(a, b):
    """Adjusted Rand index between two partitions."""
    from math import comb
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    ct = {}
    for x, y in zip(a, b):
        ct[(x, y)] = ct.get((x, y), 0) + 1
    s = sum(comb(v, 2) for v in ct.values())
    A = sum(comb(int((a == u).sum()), 2) for u in set(a))
    B = sum(comb(int((b == u).sum()), 2) for u in set(b))
    e = A * B / comb(n, 2)
    return (s - e) / ((A + B) / 2 - e)

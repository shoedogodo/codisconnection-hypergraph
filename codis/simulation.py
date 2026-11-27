"""Planted-signal simulation in real disconnection data (paper Sec. IV-F).

A phenotype is planted as the summed residual disconnection of a set of 'true' regions
plus noise; maps from two cohorts are compared for cross-cohort replication and for
localisation (AUC) of the planted regions.
"""
import numpy as np
from .hypergraph import residualize_global
from .maps import tstats


def auc(score, truth):
    from scipy.stats import rankdata
    rk = rankdata(score)
    n1 = truth.sum()
    n0 = len(truth) - n1
    return (rk[truth].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def truth_set(kind, C_ref, rng, n_regions=246):
    """'tract' (a seed and its 9 most co-disconnected regions in C_ref), 'single' or 'random10'."""
    if kind == 'single':
        return np.array([rng.integers(n_regions)])
    if kind == 'tract':
        s = rng.integers(n_regions)
        return np.argsort(-C_ref[s])[:10]
    if kind == 'random10':
        return rng.choice(n_regions, 10, replace=False)
    raise ValueError(kind)


def plant(S_res, truth, rho, n, rng):
    """Draw n participants and a phenotype explaining a fraction rho of variance."""
    i = rng.choice(len(S_res), n, replace=False) if n < len(S_res) else np.arange(len(S_res))
    S = S_res[i]
    sig = S[:, truth].sum(1)
    sig = (sig - sig.mean()) / sig.std()
    y = np.sqrt(rho) * sig + np.sqrt(1 - rho) * rng.standard_normal(len(sig))
    return S - S.mean(0), y - y.mean()


def run(sdc_a, sdc_b, operators, kind='tract', rho=0.02, n=300, reps=80, seed=70):
    """Return dict operator -> mean replication and mean AUC over replicates.

    operators : dict name -> (R x R) operator; use np.eye(R) for regions.
    The tract-like truth is defined on cohort b's co-disconnection matrix.
    """
    rng = np.random.default_rng(seed)
    Sa, Sb = residualize_global(sdc_a), residualize_global(sdc_b)
    Cb = np.corrcoef(Sb.T)
    out = {o: {'rep': [], 'auc': []} for o in operators}
    for _ in range(reps):
        T = truth_set(kind, Cb, rng, Sa.shape[1])
        truth = np.zeros(Sa.shape[1], bool)
        truth[T] = True
        (Xa, ya), (Xb, yb) = plant(Sa, T, rho, n, rng), plant(Sb, T, rho, n, rng)
        for o, A in operators.items():
            ta, tb = tstats(Xa @ A.T, ya, 2), tstats(Xb @ A.T, yb, 2)
            out[o]['rep'].append(np.corrcoef(ta, tb)[0, 1])
            out[o]['auc'].append(auc(np.abs(ta), truth))
    return {o: {m: float(np.nanmean(v)) for m, v in d.items()} for o, d in out.items()}

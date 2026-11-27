"""Pre-specified replication protocol (paper Sec. III-D, Algorithm 2).

Stage 1 (discovery cohort only): choose k by the split-half reliability gain of
co-disconnection hyperedges over size-matched random partitions.
Stage 2 (one confirmatory pass): test the frozen hypergraph across cohorts against
regions, anatomical groupings and random partitions.
"""
import numpy as np
from .hypergraph import build_hypergraph, hyperedge_features
from .maps import prepare, tstats, Replicator

GRID = (6, 8, 10, 15, 20, 30, 40, 60, 80, 120)


def _r(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def choose_k(cohort, phenotypes, grid=GRID, splits=40, n_random=8, seed=0, verbose=True):
    """Return (k_star, curve) using the discovery cohort only.

    For each k: learn the hypergraph, compute split-half reliability of hyperedge maps
    (averaged over phenotypes and random halves), subtract the same for size-matched
    random partitions, and pick the k with the largest gain.
    """
    rng = np.random.default_rng(seed)
    pre = {ph: prepare(cohort, ph) for ph in phenotypes}
    S_all = cohort.sdc if cohort.mask is None else cohort.sdc[cohort.mask]
    curve = {}
    for k in grid:
        lab = build_hypergraph(S_all, k)
        rand_labs = [rng.permutation(lab) for _ in range(n_random)]
        co, ra = [], []
        for s in range(splits):
            for ph in phenotypes:
                S, y, p = pre[ph]
                i = rng.permutation(len(y))
                A, B = i[: len(i) // 2], i[len(i) // 2:]
                co.append(_r(tstats(hyperedge_features(S[A], lab), y[A], p), tstats(hyperedge_features(S[B], lab), y[B], p)))
                rl = rand_labs[s % n_random]
                ra.append(_r(tstats(hyperedge_features(S[A], rl), y[A], p), tstats(hyperedge_features(S[B], rl), y[B], p)))
        curve[k] = dict(codis=float(np.nanmean(co)), random=float(np.nanmean(ra)), gain=float(np.nanmean(co) - np.nanmean(ra)))
        if verbose:
            print(f'  k={k:>3}  split-half r={curve[k]["codis"]:.3f}  random={curve[k]["random"]:.3f}  gain={curve[k]["gain"]:.3f}', flush=True)
    k_star = max(curve, key=lambda k: curve[k]['gain'])
    return k_star, curve


def frozen_test(discovery, replication, phenotypes, labels, anatomy, n_random=2048, n_boot=1024, seed=0):
    """Confirmatory test of a frozen partition across cohorts.

    anatomy : dict name -> labels (e.g. from codis.anatomy.groupings()).
    Returns observed mean replication, baselines, random-partition null and bootstrap CIs of
    the differences hyperedges minus each baseline.
    """
    rng = np.random.default_rng(seed)
    rep = Replicator(discovery, replication, phenotypes)
    obs = rep.mean_r(labels)
    base = {'region': rep.mean_r(None), **{nm: rep.mean_r(l) for nm, l in anatomy.items()}}
    null = np.array([rep.mean_r(rng.permutation(labels)) for _ in range(n_random)])
    diffs = {nm: [] for nm in base}
    for _ in range(n_boot):
        idx = {ph: (rng.integers(0, len(rep.pre[ph][0][1]), len(rep.pre[ph][0][1])),
                    rng.integers(0, len(rep.pre[ph][1][1]), len(rep.pre[ph][1][1]))) for ph in phenotypes}
        c = rep.mean_r(labels, idx)
        for nm in base:
            diffs[nm].append(c - rep.mean_r(None if nm == 'region' else anatomy[nm], idx))
    return dict(k=int(labels.max() + 1), hyperedges=obs, **base,
                random_mean=float(null.mean()), random_p95=float(np.percentile(null, 95)),
                p_random=float((np.sum(null >= obs) + 1) / (len(null) + 1)), n_random=n_random,
                delta_ci={nm: np.percentile(v, [2.5, 50, 97.5]).tolist() for nm, v in diffs.items()}, n_boot=n_boot)

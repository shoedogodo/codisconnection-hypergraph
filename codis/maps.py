"""Region- and hyperedge-level phenotype maps and cross-cohort replication (paper Sec. III-C/D).

A map is the vector of t-statistics of a phenotype in linear models of disconnection,
adjusted for age, age^2, sex (age or sex dropped when it is the phenotype) and global
disconnection. A hyperedge map uses the mean disconnection of each hyperedge instead of
each region.
"""
import numpy as np
from .hypergraph import zcol, hyperedge_features


class Cohort:
    """Container for one cohort.

    sdc : (n, 246) regional structural disconnection
    age, sex : (n,)
    phenotypes : dict name -> (n,) array (NaN for missing)
    mask : optional boolean (n,) subset (e.g. after-exclusion cohort)
    """

    def __init__(self, sdc, age, sex, phenotypes, mask=None, name=''):
        self.sdc = np.asarray(sdc, float)
        self.age = np.asarray(age, float)
        self.sex = np.asarray(sex, float)
        self.phenotypes = {k: np.asarray(v, float) for k, v in phenotypes.items()}
        self.mask = None if mask is None else np.asarray(mask, bool)
        self.name = name

    @classmethod
    def from_npz(cls, path, name='', use_mask=False):
        """Load the input format documented in data/README.md."""
        d = np.load(path, allow_pickle=False)
        ph = {k[3:]: d[k] for k in d.files if k.startswith('ph_')}
        mask = d['retained'] if (use_mask and 'retained' in d.files) else None
        return cls(d['sdc'], d['age'], d['sex'], ph, mask, name)


def _design(cohort, phenotype, extra=None):
    age, sex = cohort.age, cohort.sex
    if phenotype == 'age':
        C = np.column_stack([sex])
    elif phenotype == 'sex':
        C = np.column_stack([age, age ** 2])
    else:
        C = np.column_stack([age, age ** 2, sex])
    if extra is not None:
        C = np.column_stack([C, extra])
    return C


def prepare(cohort, phenotype, extra=None, adjust_global=True):
    """Residualise disconnection and phenotype on the covariates (QR projection).

    Returns (S_res, y_res, n_params) for fast t-statistics.
    extra : optional additional covariates (n, q), e.g. education.
    """
    y = cohort.phenotypes[phenotype] if isinstance(phenotype, str) else np.asarray(phenotype, float)
    name = phenotype if isinstance(phenotype, str) else 'x'
    C = _design(cohort, name, extra)
    ok = np.isfinite(y) & np.isfinite(C).all(1)
    if cohort.mask is not None:
        ok &= cohort.mask
    S = zcol(cohort.sdc[ok])
    C = C[ok]
    if adjust_global:
        C = np.column_stack([C, S.mean(1)])
    y = y[ok]
    X = np.column_stack([np.ones(len(y)), C])
    Q, _ = np.linalg.qr(X)
    return S - Q @ (Q.T @ S), y - Q @ (Q.T @ y), X.shape[1] + 1


def tstats(S_res, y_res, n_params):
    """t-statistic of the phenotype for every column of S_res (exact OLS after residualisation)."""
    n = len(y_res)
    yy = y_res @ y_res
    b = (y_res @ S_res) / yy
    e2 = (S_res ** 2).sum(0) - b ** 2 * yy
    return b / np.sqrt(np.maximum(e2, 1e-12) / (n - n_params) / yy)


def phenotype_map(cohort, phenotype, labels=None, extra=None, prepared=None):
    """Region map (labels=None) or hyperedge map of one phenotype."""
    S, y, p = prepared if prepared is not None else prepare(cohort, phenotype, extra)
    if labels is not None:
        S = hyperedge_features(S, labels)
    return tstats(S, y, p)


def all_maps(cohort, phenotypes, labels=None):
    return {ph: phenotype_map(cohort, ph, labels) for ph in phenotypes}


def replication(maps_a, maps_b):
    """Per-phenotype Pearson correlation between two cohorts' maps, and their mean."""
    r = {ph: float(np.corrcoef(maps_a[ph], maps_b[ph])[0, 1]) for ph in maps_a}
    return float(np.mean(list(r.values()))), r


class Replicator:
    """Caches residualised data of two cohorts so that many partitions can be scored quickly."""

    def __init__(self, cohort_a, cohort_b, phenotypes):
        self.phenotypes = list(phenotypes)
        self.pre = {ph: (prepare(cohort_a, ph), prepare(cohort_b, ph)) for ph in self.phenotypes}

    def mean_r(self, labels=None, boot_idx=None):
        """Mean cross-cohort map correlation for a partition (None = 246 regions).

        boot_idx : optional dict ph -> (idx_a, idx_b) of resampled rows (bootstrap).
        """
        v = []
        for ph in self.phenotypes:
            (Sa, ya, pa), (Sb, yb, pb) = self.pre[ph]
            if boot_idx is not None:
                ia, ib = boot_idx[ph]
                Sa, ya, Sb, yb = Sa[ia], ya[ia], Sb[ib], yb[ib]
            if labels is not None:
                Sa, Sb = hyperedge_features(Sa, labels), hyperedge_features(Sb, labels)
            v.append(np.corrcoef(tstats(Sa, ya, pa), tstats(Sb, yb, pb))[0, 1])
        return float(np.mean(v))

"""Risk-factor fingerprints (paper Sec. IV-G): geometry of phenotype maps and shared axes."""
import numpy as np


def similarity_geometry(maps_a, maps_b, phenotypes):
    """Correlation between the two cohorts' between-phenotype map-similarity matrices."""
    Wa = np.corrcoef(np.array([maps_a[p] for p in phenotypes]))
    Wb = np.corrcoef(np.array([maps_b[p] for p in phenotypes]))
    iu = np.triu_indices(len(phenotypes), 1)
    return float(np.corrcoef(Wa[iu], Wb[iu])[0, 1])


def axes(maps, phenotypes, orient_pos='lacune', orient_neg='hdl'):
    """First two principal axes of the (normalised) phenotype maps of one cohort.

    Signs are fixed so that `orient_pos` loads positively on axis 1 and `orient_neg`
    negatively on axis 2. Returns (v1, v2, explained variance ratios).
    """
    X = np.array([maps[p] / np.linalg.norm(maps[p]) for p in phenotypes])
    U, s, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    v1, v2 = Vt[0], Vt[1]
    if orient_pos in maps and v1 @ maps[orient_pos] < 0:
        v1 = -v1
    if orient_neg in maps and v2 @ maps[orient_neg] > 0:
        v2 = -v2
    return v1, v2, (s ** 2 / (s ** 2).sum())


def pooled_scores(maps_a, maps_b, phenotypes):
    """Pooled PCA of both cohorts' normalised maps (for the fingerprint-axes plot)."""
    X = np.array([maps_a[p] / np.linalg.norm(maps_a[p]) for p in phenotypes] +
                 [maps_b[p] / np.linalg.norm(maps_b[p]) for p in phenotypes])
    mu = X.mean(0)
    U, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return (X - mu) @ Vt[:2].T, s ** 2 / (s ** 2).sum()

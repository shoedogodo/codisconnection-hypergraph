"""Generate two synthetic cohorts in the input format of data/README.md.

The real cohorts cannot be shared. This creates data with the same structure so the
pipeline can be run end to end:
    python scripts/make_demo_data.py
    python scripts/run_analysis.py --a data/demo_a.npz --b data/demo_b.npz --quick

Disconnection is generated from a global burden factor plus six 'bundle' factors, each
shared by a block of regions, so that co-disconnection hyperedges exist. Some phenotypes
load on specific bundles.
"""
import os

import numpy as np

R, K = 246, 6
rng0 = np.random.default_rng(2026)
BLOCK = rng0.permutation(np.repeat(np.arange(K), int(np.ceil(R / K)))[:R])   # same bundles in both cohorts


def cohort(n, seed):
    rng = np.random.default_rng(seed)
    age = rng.normal(62, 10, n)
    sex = rng.integers(0, 2, n).astype(float)
    htn = (rng.random(n) < 1 / (1 + np.exp(-(age - 60) / 8))).astype(float)
    ldl = rng.normal(2.7, 0.7, n)
    glob = 0.03 * (age - 62) + 0.4 * htn + rng.normal(0, 1, n)
    bundles = rng.normal(0, 1, (n, K))
    bundles[:, 5] += 0.5 * htn            # 'hypertension bundle'
    bundles[:, 2] += 0.4 * (ldl - 2.7)    # 'lipid bundle'
    S = 0.6 * glob[:, None] + 0.8 * bundles[:, BLOCK] + rng.normal(0, 1, (n, R))
    S = np.clip(0.05 + 0.02 * S, 0, None)  # disconnection is a non-negative fraction
    moca = 26 - 0.08 * (age - 62) - 1.5 * bundles[:, 5] - 2 * glob + rng.normal(0, 2, n)
    lac = (rng.random(n) < 1 / (1 + np.exp(-(glob - 1)))).astype(float)
    return dict(sdc=S, age=age, sex=sex, ph_age=age, ph_sex=sex, ph_htn=htn, ph_ldl=ldl,
                ph_lacune=lac, ph_moca=moca, retained=(rng.random(n) < 0.8).astype(np.int8))


if __name__ == '__main__':
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, 'demo_a.npz'), **cohort(900, 1))
    np.savez(os.path.join(d, 'demo_b.npz'), **cohort(600, 2))
    print('wrote data/demo_a.npz and data/demo_b.npz')

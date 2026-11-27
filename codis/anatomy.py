"""Anatomical comparison groupings on the Brainnetome 246-region atlas.

brainnetome246.csv lists, for each region (atlas order 1..246): name, hemisphere,
gyrus (24 atlas gyri, bilateral), lobe (7, bilateral) and its left-right homologous pair (123).
"""
import csv
import os
import numpy as np

_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'brainnetome246.csv')


def atlas_table():
    with open(_CSV) as f:
        return list(csv.DictReader(f))


def _encode(values):
    uniq = list(dict.fromkeys(values))
    return np.array([uniq.index(v) for v in values])


def groupings(atlas_gyri=False):
    """Return dict with integer labels for 'lobe' (7), 'gyrus' and 'homolog' (123 left-right pairs).

    By default 'gyrus' groups regions by the prefix of their name (25 groups: the lateral
    occipital cortex is split into OcG and sOcG, the medial occipital cortex is Cun), which is
    the grouping used in the paper. atlas_gyri=True uses the 24 gyri of the Brainnetome table.
    """
    t = atlas_table()
    gyr = [r['gyrus'] for r in t] if atlas_gyri else [r['roi'].split('_')[0] for r in t]
    return {'lobe': _encode([r['lobe'] for r in t]),
            'gyrus': _encode(gyr),
            'homolog': _encode([r['homolog_pair'] for r in t])}


def region_names():
    return [r['roi'] for r in atlas_table()]

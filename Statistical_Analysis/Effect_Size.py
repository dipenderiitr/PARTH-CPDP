import numpy as np
import pandas as pd
from ._core import METRICS, BASELINES, target_scores, wide_scores


def vargha_delaney(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or not a.size or not b.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Expected two nonempty finite vectors')
    sorted_b = np.sort(b)
    below = np.searchsorted(sorted_b, a, side='left')
    at_or_below = np.searchsorted(sorted_b, a, side='right')
    return float(np.sum(below + 0.5*(at_or_below-below)) / (a.size*b.size))


def effect_magnitude(a12):
    if not np.isfinite(a12) or not 0 <= a12 <= 1:
        raise ValueError('A12 must lie in [0, 1]')
    displayed = round(float(a12), 2)
    symmetric = round(max(displayed, 1-displayed), 2)
    return 'N' if symmetric < 0.56 else 'S' if symmetric < 0.64 else 'M' if symmetric < 0.71 else 'L'


def effect_sizes(rows, score_decimals=2, expected_targets=None):
    df = target_scores(rows, expected_targets, score_decimals)
    records = []
    for metric in METRICS:
        wide = wide_scores(df, metric)
        for method in BASELINES:
            a12 = vargha_delaney(wide.PARTH, wide[method])
            records.append(dict(metric=metric, baseline=method, A12=a12, A12_display=round(a12, 2), magnitude=effect_magnitude(a12), direction='PARTH' if a12 > .5 else method if a12 < .5 else 'equal', n_targets=len(wide)))
    return pd.DataFrame(records)

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata
from ._core import METRICS, METHODS, target_scores, wide_scores, validate_alpha


def friedman_test(rows, alpha=0.05, score_decimals=2, expected_targets=None):
    validate_alpha(alpha)
    df = target_scores(rows, expected_targets, score_decimals)
    tests, ranks, target_ranks = [], [], []
    for metric in METRICS:
        wide = wide_scores(df, metric)
        values = wide.to_numpy(float)
        r = rankdata(-values, axis=1, method='average')
        if np.all(values == values[:, :1]):
            statistic, p_value = 0.0, 1.0
        else:
            statistic, p_value = map(float, friedmanchisquare(*values.T))
        tests.append(dict(metric=metric, statistic=statistic, p_value=p_value, n_targets=len(wide), n_methods=len(METHODS), degrees_of_freedom=len(METHODS)-1, significant=bool(p_value < alpha)))
        ranks.extend(dict(metric=metric, method=m, average_rank=float(v), n_targets=len(wide)) for m, v in zip(METHODS, r.mean(axis=0)))
        for (family, target), rr in zip(wide.index, r):
            target_ranks.extend(dict(metric=metric, family=family, target=target, method=m, rank=float(v)) for m, v in zip(METHODS, rr))
    return {'Friedman': pd.DataFrame(tests), 'Average_ranks': pd.DataFrame(ranks), 'Target_ranks': pd.DataFrame(target_ranks)}

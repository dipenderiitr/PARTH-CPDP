import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from ._core import METRICS, BASELINES, target_scores, wide_scores, paired_arrays, validate_alpha
from .Friedman_Test import friedman_test


def benjamini_hochberg(p_values):
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not p.size or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Expected finite p-values in [0, 1]')
    order = np.argsort(p, kind='stable')
    adjusted = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p)+1))[::-1])[::-1]
    result = np.empty_like(p)
    result[order] = np.clip(adjusted, 0, 1)
    return result


def paired_wilcoxon(a, b, difference_decimals=None):
    a, b = paired_arrays(a, b)
    d = a - b
    if difference_decimals is not None:
        d = np.round(d, difference_decimals)
    if np.all(d == 0):
        return 0.0, 1.0
    args = (a, b) if difference_decimals is None else (d,)
    options = dict(zero_method='wilcox', correction=False, alternative='two-sided')
    try:
        test = wilcoxon(*args, method='asymptotic', **options)
    except ValueError as exc:
        if 'method' not in str(exc).lower():
            raise
        test = wilcoxon(*args, method='approx', **options)
    return float(test.statistic), float(test.pvalue)


def wilcoxon_bh_test(rows, alpha=0.05, score_decimals=2, difference_decimals=None, expected_targets=None):
    validate_alpha(alpha)
    df = target_scores(rows, expected_targets, score_decimals)
    omnibus = friedman_test(df, alpha, None)['Friedman'].set_index('metric').significant.to_dict()
    results = []
    for metric in METRICS:
        wide = wide_scores(df, metric)
        records = []
        for method in BASELINES:
            a, b = wide.PARTH.to_numpy(), wide[method].to_numpy()
            statistic, p_value = paired_wilcoxon(a, b, difference_decimals)
            d = a-b if difference_decimals is None else np.round(a-b, difference_decimals)
            records.append(dict(metric=metric, baseline=method, statistic=statistic, p_value=p_value, n_targets=len(wide), nonzero_pairs=int(np.count_nonzero(d)), difference_decimals=difference_decimals, omnibus_significant=bool(omnibus[metric])))
        for record, adjusted in zip(records, benjamini_hochberg([r['p_value'] for r in records])):
            record['BH_p'] = float(adjusted)
            record['significant'] = bool(adjusted < alpha)
            record['passes_both_tests'] = bool(adjusted < alpha and record['omnibus_significant'])
        results.extend(records)
    return pd.DataFrame(results)

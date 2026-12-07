import numpy as np
import pandas as pd
from scipy.stats import rankdata
from ._core import METRICS, BASELINES, target_scores, wide_scores, paired_arrays


def matched_pairs_rank_biserial(a, b, difference_decimals=2):
    a, b = paired_arrays(a, b)
    d = a-b
    if difference_decimals is not None:
        d = np.round(d, difference_decimals)
    nz = d[d != 0]
    if not len(nz):
        return 0.0
    ranks = rankdata(np.abs(nz), method='average')
    return float(np.dot(ranks, np.sign(nz)) / ranks.sum())


def paired_performance(rows, score_decimals=2, difference_decimals=2, expected_targets=None):
    df = target_scores(rows, expected_targets, score_decimals)
    summaries, differences = [], []
    for metric in METRICS:
        wide = wide_scores(df, metric)
        for method in BASELINES:
            a, b = wide.PARTH.to_numpy(), wide[method].to_numpy()
            d = a-b
            if difference_decimals is not None:
                d = np.round(d, difference_decimals)
            summaries.append(dict(metric=metric, baseline=method, mean_difference=float(d.mean()), median_difference=float(np.median(d)), SD_difference=float(d.std(ddof=1)), Q1_difference=float(np.quantile(d,.25)), Q3_difference=float(np.quantile(d,.75)), rank_biserial=matched_pairs_rank_biserial(a,b,difference_decimals), n_targets=len(d), nonzero_pairs=int(np.count_nonzero(d)), wins=int((d>0).sum()), ties=int((d==0).sum()), losses=int((d<0).sum())))
            differences.extend(dict(metric=metric, baseline=method, family=f, target=t, PARTH=float(x), baseline_score=float(y), difference=float(z)) for (f,t),x,y,z in zip(wide.index,a,b,d))
    return {'Paired_summary':pd.DataFrame(summaries), 'Paired_differences':pd.DataFrame(differences)}

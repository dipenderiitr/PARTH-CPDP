import numpy as np
import pandas as pd
from ._core import METRICS, METHODS, BASELINES, target_scores, wide_scores


def performance_summary(rows, score_decimals=2, expected_targets=None):
    df = target_scores(rows, expected_targets, score_decimals)
    overall = df.groupby('method')[list(METRICS)].mean().reindex(METHODS).reset_index()
    display = overall.copy()
    display[list(METRICS)] = display[list(METRICS)].round(2)
    family = df.groupby(['family','method'],sort=False,as_index=False)[list(METRICS)].mean()
    counts = df[['family','target']].drop_duplicates().groupby('family').size()
    family['n_targets'] = family.family.map(counts)
    wins, improvements, best = [], [], []
    for metric in METRICS:
        wide = wide_scores(df, metric)
        means = display.set_index('method')[metric]
        p = float(means['PARTH'])
        for method in BASELINES:
            a, b = wide.PARTH.to_numpy(), wide[method].to_numpy()
            wins.append(dict(metric=metric, baseline=method, wins=int((a>b).sum()), ties=int((a==b).sum()), losses=int((a<b).sum()), n_targets=len(wide)))
            v = float(means[method])
            improvements.append(dict(metric=metric, baseline=method, PARTH=p, baseline_mean=v, absolute_improvement=round(p-v,2), relative_improvement_pct=round(100*(p-v)/v,2) if v>0 else np.nan))
        value = float(means.loc[list(BASELINES)].max())
        best.append(dict(metric=metric, PARTH=p, best_baseline=value, best_methods='; '.join(m for m in BASELINES if means[m]==value), absolute_improvement=round(p-value,2), relative_improvement_pct=round(100*(p-value)/value,2) if value>0 else np.nan))
    return {'Overall':overall, 'Overall_display':display, 'By_family':family, 'Win_tie_loss':pd.DataFrame(wins), 'Relative_improvement':pd.DataFrame(improvements), 'Best_baseline':pd.DataFrame(best)}

import numpy as np
import pandas as pd
from ._core import METRICS, score_table, complete_aggregate


def performance_uncertainty(run_rows, expected_targets, seeds=range(30), ddof=1):
    if ddof not in (0,1):
        raise ValueError('ddof must be zero or one')
    seeds=tuple(seeds)
    if len(seeds)<=ddof:
        raise ValueError('Insufficient repetitions for the requested SD')
    df=pd.DataFrame(run_rows)
    if 'method' in df:
        df=df[df.method=='PARTH'].copy()
    elif 'variant' in df:
        df=df[df.variant=='PARTH'].copy()
    df=score_table(df,('family','target','seed'))
    means,_=complete_aggregate(df,expected_targets,seeds,())
    if len(means)<=ddof:
        raise ValueError('Insufficient target projects for the requested SD')
    within=df.groupby(['family','target'],sort=False)[list(METRICS)].std(ddof=ddof).reset_index()
    within=within.rename(columns={m:f'{m}_SD' for m in METRICS})
    summary=[]
    for metric in METRICS:
        summary.append({'metric':metric,'SD_across_target_means':float(means[metric].std(ddof=ddof)), 'SD_across_all_runs':float(df[metric].std(ddof=ddof)), 'mean_within_target_SD':float(within[f'{metric}_SD'].mean()),'n_targets':len(means),'n_runs':len(df),'ddof':ddof})
    if 'numerical_mode' in df:
        within['numerical_mode']=df.numerical_mode.iloc[0]
        for row in summary:
            row['numerical_mode']=df.numerical_mode.iloc[0]
    return {'By_target_mean':means,'Within_target_SD':within,'Summary':pd.DataFrame(summary)}

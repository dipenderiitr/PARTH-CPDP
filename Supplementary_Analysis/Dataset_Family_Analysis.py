from ._core import METRICS, paired_target_table


def dataset_family_analysis(target_rows):
    df=paired_target_table(target_rows)
    summary=df.groupby(['family','method'],sort=False,as_index=False).agg(n_targets=('target','size'),**{m:(m,'mean') for m in METRICS})
    if 'numerical_mode' in df:
        summary['numerical_mode']=df.numerical_mode.iloc[0]
    return summary

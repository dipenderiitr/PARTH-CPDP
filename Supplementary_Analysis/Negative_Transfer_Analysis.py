import pandas as pd
from ._core import METRICS, score_table


def negative_transfer_analysis(target_rows, displayed_precision=None):
    df=pd.DataFrame(target_rows)
    variants=('PARTH','K=1','K=2','K=3','K=4')
    df=score_table(df[df.variant.isin(variants)],('family','target','variant'))
    if not df.groupby(['family','target']).variant.nunique().eq(len(variants)).all():
        raise ValueError('Each target requires full PARTH and all four source budgets')
    rows=[]
    for (family,target),group in df.groupby(['family','target'],sort=False):
        scores=group.set_index('variant')
        for metric in METRICS:
            full=float(scores.loc['PARTH',metric])
            for name in variants[1:]:
                val=float(scores.loc[name,metric])
                a,b=(round(val,displayed_precision),round(full,displayed_precision)) if displayed_precision is not None else (val,full)
                rows.append({'family':family,'target':target,'metric':metric,'variant':name,'restricted_score':val,'full_score':full,'restricted_minus_full':val-full,'restricted_outperforms_full':a>b,'displayed_precision':displayed_precision})
    table=pd.DataFrame(rows)
    if 'numerical_mode' in df:
        table['numerical_mode']=df.numerical_mode.iloc[0]
    return {'All_comparisons':table,'Restricted_outperforms_full':table[table.restricted_outperforms_full].reset_index(drop=True)}

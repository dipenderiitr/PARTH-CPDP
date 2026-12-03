import pandas as pd
from ._core import METRICS, paired_target_table


def dataset_robustness(target_rows):
    df=paired_target_table(target_rows)
    keys=df[['family','target']].drop_duplicates()
    expected={'jira':9,'kamei':3,'aeeem':5,'promise':7}
    normalize=lambda s: str(s).strip().lower().replace('aeem','aeeem') if str(s).strip().lower()=='aeem' else str(s).strip().lower()
    families=keys.family.map(normalize)
    if families.value_counts().to_dict()!=expected:
        raise ValueError('Expected the 24 manuscript target projects in four families')
    fam=df.family.map(normalize)
    target=df.target.astype(str).str.strip().str.lower()
    high=(fam=='promise') & target.isin(['xalan-2.7','xerces-1.4'])
    scopes={'All 24 targets':df,'21 targets (exclude Kamei)':df[fam!='kamei'],'22 targets (exclude Xalan and Xerces)':df[~high]}
    all_rows=[]
    for (scope,sub),count in zip(scopes.items(),(24,21,22)):
        if sub[['family','target']].drop_duplicates().shape[0]!=count:
            raise ValueError(f'Unexpected target count for {scope}')
        means=sub.groupby('method',sort=False,as_index=False)[list(METRICS)].mean()
        means.insert(0,'scope',scope)
        means['n_targets']=count
        all_rows.append(means)
    summary=pd.concat(all_rows,ignore_index=True)
    comparisons=[]
    for scope,sub in summary.groupby('scope',sort=False):
        p=sub[sub.method=='PARTH'].iloc[0]
        baselines=sub[sub.method!='PARTH']
        for metric in METRICS:
            best=baselines[metric].max()
            comparisons.append({'scope':scope,'metric':metric,'PARTH':p[metric],'best_baseline':best,'best_methods':tuple(baselines.loc[baselines[metric]==best,'method']),'n_targets':int(p.n_targets)})
    comparison=pd.DataFrame(comparisons)
    if 'numerical_mode' in df:
        for table in (summary,comparison):
            table['numerical_mode']=df.numerical_mode.iloc[0]
    return {'Method_summary':summary,'Best_baseline_comparison':comparison}

import numpy as np
import pandas as pd

METRICS = ('AUC', 'MCC', 'G-Mean')
METHODS = ('PARTH', 'CFPS', '3SW-MSTL', 'Burak-MHD', 'SSE', 'MASTER', 'FEDL', 'MCOT-KB', 'MJWDEL', 'ManualDown')


def seed_list(seeds):
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(not isinstance(s, (int, np.integer)) or not 0 <= s < 2**32 for s in seeds):
        raise ValueError('Supply distinct nonnegative integer seeds')
    return seeds


def fold_list(prepared_folds):
    folds = [(f, t, list(s), x, y) for f, t, s, x, y in prepared_folds]
    keys = [(f, t) for f, t, *_ in folds]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError('Supply distinct nonempty target folds')
    return folds


def score_table(rows, keys, metrics=METRICS):
    df = pd.DataFrame(rows).copy()
    if df.empty or not set(keys).union(metrics).issubset(df.columns):
        raise ValueError('Required identifiers or metric columns are missing')
    if df[list(keys)].isna().any().any() or df.duplicated(list(keys)).any():
        raise ValueError('Missing or duplicate record identifiers')
    if 'numerical_mode' in df and (df.numerical_mode.isna().any() or df.numerical_mode.nunique() != 1):
        raise ValueError('Analyze numerical modes separately')
    if 'complete' in df and not df.complete.eq(True).all():
        raise ValueError('Incomplete target results cannot be aggregated')
    for m in metrics:
        df[m] = pd.to_numeric(df[m], errors='raise')
        low = -1 if m == 'MCC' else 0
        if not np.isfinite(df[m]).all() or not df[m].between(low, 1).all():
            raise ValueError(f'Invalid {m} values')
    return df


def paired_target_table(rows):
    df = score_table(rows, ('family', 'target', 'method'))
    methods = set(df.method)
    if methods != set(METHODS):
        raise ValueError('Expected PARTH and all nine baselines')
    if not df.groupby(['family', 'target']).method.nunique().eq(len(METHODS)).all():
        raise ValueError('Every target must have all ten methods')
    return df


def complete_aggregate(rows, expected_targets, seeds, group_keys, metrics=METRICS, expected_groups=None):
    df = score_table(rows, ('family', 'target', 'seed', *group_keys), metrics)
    seeds = set(seed_list(seeds))
    expected_targets = set(expected_targets)
    groups = list(dict.fromkeys(tuple(r) for r in df[list(group_keys)].itertuples(index=False, name=None))) if group_keys else [()]
    if expected_groups is not None and set(groups) != set(expected_groups):
        raise ValueError('Missing or unexpected experimental configurations')
    for group in groups:
        subset = df
        for key, val in zip(group_keys, group):
            subset = subset[subset[key] == val]
        actual = set(subset[['family', 'target', 'seed']].itertuples(index=False, name=None))
        if actual != {(f, t, s) for f, t in expected_targets for s in seeds}:
            raise ValueError(f'Incomplete or unexpected target/seed records: {group}')
    target = df.groupby(['family', 'target', *group_keys], sort=False, as_index=False)[list(metrics)].mean()
    overall = target.groupby(list(group_keys), sort=False, as_index=False)[list(metrics)].mean() if group_keys else pd.DataFrame([target[list(metrics)].mean().to_dict()])
    if 'numerical_mode' in df:
        for table in (target, overall):
            table['numerical_mode'] = df.numerical_mode.iloc[0]
    return target, overall

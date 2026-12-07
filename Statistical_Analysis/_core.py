import numpy as np
import pandas as pd

METRICS = ('AUC', 'MCC', 'G-Mean')
METHODS = ('PARTH', 'CFPS', '3SW-MSTL', 'Burak-MHD', 'SSE', 'MASTER', 'FEDL', 'MCOT-KB', 'MJWDEL', 'ManualDown')
BASELINES = METHODS[1:]
KEYS = ('family', 'target')


def validate_scores(rows, run_level=False):
    df = pd.DataFrame(rows).copy()
    keys = [*KEYS, 'method'] + (['seed'] if run_level else [])
    if df.empty or not set(keys + list(METRICS)).issubset(df.columns):
        raise ValueError('Required identifiers or metric columns are missing')
    if df[keys].isna().any().any() or df.duplicated(keys).any():
        raise ValueError('Missing or duplicate experimental identifiers')
    if set(df.method) != set(METHODS):
        raise ValueError('Expected PARTH and all nine baselines')
    if 'complete' in df and not df.complete.eq(True).all():
        raise ValueError('Incomplete results cannot be analyzed')
    if 'success' in df and not df.success.eq(True).all():
        raise ValueError('Failed runs cannot be analyzed')
    if 'numerical_mode' in df and (df.numerical_mode.isna().any() or df.numerical_mode.nunique() != 1):
        raise ValueError('Analyze numerical modes separately')
    for metric in METRICS:
        df[metric] = pd.to_numeric(df[metric], errors='raise')
        lower = -1 if metric == 'MCC' else 0
        if not np.isfinite(df[metric]).all() or not df[metric].between(lower, 1).all():
            raise ValueError(f'Invalid {metric} scores')
    return df


def target_scores(rows, expected_targets=None, score_decimals=2):
    df = validate_scores(rows)
    if not df.groupby(list(KEYS)).method.nunique().eq(len(METHODS)).all():
        raise ValueError('Each target must have all ten methods')
    targets = set(df[list(KEYS)].itertuples(index=False, name=None))
    if expected_targets is not None and targets != set(expected_targets):
        raise ValueError('Unexpected or missing targets')
    if len(targets) < 2:
        raise ValueError('At least two paired targets are required')
    if score_decimals is not None:
        if not isinstance(score_decimals, int) or score_decimals < 0:
            raise ValueError('score_decimals must be a nonnegative integer or None')
        df[list(METRICS)] = df[list(METRICS)].round(score_decimals)
    return df


def aggregate_runs(rows, expected_targets, seeds=range(30)):
    df = validate_scores(rows, run_level=True)
    targets = tuple(expected_targets)
    seeds = tuple(seeds)
    if not targets or len(set(targets)) != len(targets) or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Provide distinct expected targets and seeds')
    expected = {(f, t, m, s) for f, t in targets for m in METHODS for s in seeds}
    actual = set(df[[*KEYS, 'method', 'seed']].itertuples(index=False, name=None))
    if actual != expected:
        raise ValueError(f'Run coverage mismatch: {len(expected-actual)} missing, {len(actual-expected)} unexpected')
    result = df.groupby([*KEYS, 'method'], sort=False, as_index=False)[list(METRICS)].mean()
    if 'numerical_mode' in df:
        result['numerical_mode'] = df.numerical_mode.iloc[0]
    return result


def wide_scores(df, metric):
    if metric not in METRICS:
        raise ValueError('Unknown metric')
    return df.pivot(index=list(KEYS), columns='method', values=metric).reindex(columns=METHODS)


def paired_arrays(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or b.shape != a.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Expected equal-length finite paired vectors')
    return a, b


def validate_alpha(alpha):
    if not 0 < alpha < 1:
        raise ValueError('alpha must lie in (0, 1)')

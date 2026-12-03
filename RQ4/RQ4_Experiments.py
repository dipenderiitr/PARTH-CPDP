import numpy as np
from sklearn.metrics import roc_auc_score, matthews_corrcoef, confusion_matrix
from PARTH import PARTH
from ._core import source_names_for, settings
from .Source_Budget_Analysis import rank_sources, nested_budgets
from .PGB import pgb
from .PBGB import pbgb

CONFIGURATIONS = ('PARTH', 'K=1', 'K=2', 'K=3', 'K=4', 'PGB', 'PBGB')
METRICS = ('AUC', 'MCC', 'G-Mean')


def configurations():
    return CONFIGURATIONS


def _selected(names):
    names = CONFIGURATIONS if names is None else tuple(names)
    if not names or len(set(names)) != len(names) or any(name not in CONFIGURATIONS for name in names):
        raise ValueError('Select distinct known RQ4 configurations')
    return names


def _plan(sources, target_features, source_names, config, numerics):
    names = source_names_for(len(sources), source_names)
    ranking, rows = rank_sources([x for x, _ in sources], target_features, names, config, numerics)
    full = tuple(range(len(sources)))
    membership = {**{'PARTH': full}, **{f'K={k}': v for k, v in nested_budgets(ranking).items()}, 'PGB': full, 'PBGB': full}
    return names, rows, membership


def _predict(sources, target_features, seed, config, numerics, names, ids, membership, prepare_subset):
    full = tuple(range(len(sources)))
    cache, prepared, results, failures = {}, {}, {}, {}
    for name in names:
        indices = membership[name]
        method = name if name in ('PGB', 'PBGB') else 'PARTH'
        key = method, indices
        try:
            if key not in cache:
                if indices not in prepared:
                    if prepare_subset is not None and indices != full:
                        selected, Xt = prepare_subset(indices)
                        selected = list(selected)
                        if len(selected) != len(indices) or len(Xt) != len(target_features) or any(len(x) != len(sources[i][0]) for (x, _), i in zip(selected, indices)):
                            raise ValueError('Subset preprocessing must preserve source and target instance counts')
                    else:
                        selected, Xt = [sources[i] for i in indices], target_features
                    prepared[indices] = selected, Xt
                selected, Xt = prepared[indices]
                if method == 'PARTH':
                    model = PARTH(config=config, seed=seed, numerics=numerics)
                    p = model.fit_predict(selected, Xt)
                    diag = {**model.transport_diagnostics_, 'n_train': sum(len(y) for _, y in selected), 'n_source_contexts': len(model.source_contexts_), 'n_target_contexts': len(model.target_contexts_), 'n_relations': len(model.retained_relations_)}
                else:
                    p, diag = (pgb if method == 'PGB' else pbgb)(selected, Xt, seed, config, numerics)
                cache[key] = p, diag
            p, diag = cache[key]
            results[name] = p.copy(), {**diag, 'numerical_mode': numerics, 'n_sources': len(indices), 'requested_budget': int(name[2:]) if name.startswith('K=') else len(sources), 'selected_sources': tuple(ids[i] for i in indices), 'selected_indices': indices}
        except Exception as exc:
            failures[name] = f'{type(exc).__name__}: {exc}'
    return results, failures


def run_rq4(source_projects, target_features, seed=0, config=None, numerics='equation', names=None, source_names=None, prepare_subset=None):
    sources = list(source_projects)
    config = settings(config, numerics)
    ids, _, membership = _plan(sources, target_features, source_names, config, numerics)
    results, failures = _predict(sources, target_features, seed, config, numerics, _selected(names), ids, membership, prepare_subset)
    if failures:
        raise RuntimeError(f'RQ4 configuration failures: {failures}')
    return results


def evaluate_predictions(target_labels, probabilities):
    y = np.asarray(target_labels)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
        raise ValueError('Evaluation requires matching binary labels with both classes')
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid prediction probabilities')
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'AUC': float(roc_auc_score(y, p)), 'MCC': float(matthews_corrcoef(y, pred)), 'G-Mean': float(np.sqrt(tp / (tp + fn) * tn / (tn + fp)))}


def repeat_rq4(source_projects, target_features, target_labels, seeds=range(30), config=None, numerics='equation', names=None, source_names=None, prepare_subset=None):
    sources = list(source_projects)
    config = settings(config, numerics)
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(not isinstance(s, (int, np.integer)) or s < 0 for s in seeds):
        raise ValueError('Supply distinct nonnegative integer repetition seeds')
    names = _selected(names)
    ids, ranking, membership = _plan(sources, target_features, source_names, config, numerics)
    rows, failures = [], []
    for seed in seeds:
        results, errors = _predict(sources, target_features, seed, config, numerics, names, ids, membership, prepare_subset)
        failures.extend({'seed': seed, 'variant': name, 'numerical_mode': numerics, 'error': error} for name, error in errors.items())
        for name, (p, diag) in results.items():
            try:
                rows.append({'seed': seed, 'variant': name, **evaluate_predictions(target_labels, p), **diag})
            except Exception as exc:
                failures.append({'seed': seed, 'variant': name, 'numerical_mode': numerics, 'error': f'{type(exc).__name__}: {exc}'})
    means = []
    for name in names:
        group = [r for r in rows if r['variant'] == name]
        complete = len(group) == len(seeds)
        means.append({'variant': name, 'numerical_mode': numerics, 'completed_runs': len(group), 'planned_runs': len(seeds), 'complete': complete, **{m: float(np.mean([r[m] for r in group])) if complete else np.nan for m in METRICS}})
    members = [{'variant': name, 'requested_budget': int(name[2:]) if name.startswith('K=') else len(sources), 'n_sources': len(membership[name]), 'selected_sources': tuple(ids[i] for i in membership[name]), 'selected_indices': membership[name], 'numerical_mode': numerics} for name in names]
    return {'Run_results': rows, 'By_target': means, 'Source_rankings': ranking, 'Budget_membership': members, 'Failures': failures}


def benchmark_rq4(prepared_folds, seeds=range(30), config=None, numerics='equation', names=None):
    seeds, names = list(seeds), _selected(names)
    tables = {k: [] for k in ('Run_results', 'By_target', 'Source_rankings', 'Budget_membership', 'Failures')}
    seen = []
    for fold in prepared_folds:
        family, target, sources, X, y, *optional = fold
        if len(optional) > 2:
            raise ValueError('Optional fold arguments are source identifiers and subset-preparation callable')
        key = family, target
        if key in seen:
            raise ValueError(f'Duplicate target fold: {key}')
        seen.append(key)
        ids = optional[0] if optional else None
        prepare_subset = optional[1] if len(optional) == 2 else None
        result = repeat_rq4(sources, X, y, seeds, config, numerics, names, ids, prepare_subset)
        for table, rows in result.items():
            tables[table].extend({'family': family, 'target': target, **row} for row in rows)
    if not seen:
        raise ValueError('At least one prepared target fold is required')
    overall, family_rows, wide, negative, changes = [], [], [], [], []
    lookup = {(r['family'], r['target'], r['variant']): r for r in tables['By_target']}
    families = list(dict.fromkeys(f for f, _ in seen))
    for name in names:
        group = [r for r in tables['By_target'] if r['variant'] == name and r['complete']]
        overall.append({'variant': name, 'numerical_mode': numerics, 'complete_targets': len(group), 'planned_targets': len(seen), **{m: float(np.mean([r[m] for r in group])) if len(group) == len(seen) else np.nan for m in METRICS}})
        for family in families:
            subset = [r for r in group if r['family'] == family]
            count = sum(f == family for f, _ in seen)
            family_rows.append({'family': family, 'variant': name, 'numerical_mode': numerics, 'complete_targets': len(subset), 'planned_targets': count, **{m: float(np.mean([r[m] for r in subset])) if len(subset) == count else np.nan for m in METRICS}})
    for family, target in seen:
        wide.append({'family': family, 'target': target, **{name: lookup[family, target, name]['MCC'] for name in names}})
        for metric in METRICS:
            full = lookup.get((family, target, 'PARTH'), {}).get(metric, np.nan)
            previous = np.nan
            for k in range(1, 5):
                name = f'K={k}'
                if name not in names:
                    previous = np.nan
                    continue
                value = lookup[family, target, name][metric]
                row = {'family': family, 'target': target, 'metric': metric, 'variant': name, 'score': value, 'full_score': full, 'full_minus_restricted': full - value, 'increment_from_previous_budget': value - previous}
                changes.append(row)
                if np.isfinite(full) and np.isfinite(value) and value > full:
                    negative.append(row.copy())
                previous = value
    wide.append({'family': 'All', 'target': 'Average', **{r['variant']: r['MCC'] for r in overall}})
    tables.update(Overall=overall, By_family=family_rows, Table_VI_MCC=wide, Budget_changes=changes, Restricted_outperforms_full=negative)
    return tables

import numpy as np
from threadpoolctl import threadpool_limits
from PARTH import PARTHConfig, fit_project_balanced_standardization, apply_standardization, make_gradient_boosting


def settings(config, numerics):
    cfg = PARTHConfig() if config is None else config
    cfg.validate()
    if numerics not in ('equation', 'original'):
        raise ValueError('Unknown numerical mode')
    return cfg


def feature_blocks(source_features, target_features):
    Xs = [np.asarray(x, dtype=float) for x in source_features]
    Xt = np.asarray(target_features, dtype=float)
    if not Xs or Xt.ndim != 2 or min(Xt.shape) < 1 or not np.isfinite(Xt).all():
        raise ValueError('Supply nonempty finite source and target feature matrices')
    for X in Xs:
        if X.ndim != 2 or len(X) < 1 or X.shape[1] != Xt.shape[1] or not np.isfinite(X).all():
            raise ValueError('Source and target matrices must share a finite ordered metric space')
    return Xs, Xt


def source_names_for(n, source_names=None):
    names = [str(i) for i in range(n)] if source_names is None else list(map(str, source_names))
    if len(names) != n or len(set(names)) != n or any(not s for s in names):
        raise ValueError('Supply a distinct identifier for every source project')
    return names


def standardize(source_features, target_features, config=None, numerics='equation'):
    cfg = settings(config, numerics)
    Xs, Xt = feature_blocks(source_features, target_features)
    mean, sigma, safe_sigma = fit_project_balanced_standardization(Xs, cfg.delta)
    if numerics == 'equation':
        safe_sigma = sigma + cfg.delta
    return [apply_standardization(X, mean, safe_sigma) for X in Xs], apply_standardization(Xt, mean, safe_sigma)


def pooled_prediction(source_projects, target_features, balanced, seed=0, config=None, numerics='equation'):
    cfg = settings(config, numerics)
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError('Invalid random seed')
    sources = list(source_projects)
    Xs, Xt = standardize([x for x, _ in sources], target_features, cfg, numerics)
    labels = []
    for X, (_, y) in zip(Xs, sources):
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X) or not np.isin(y, [0, 1]).all():
            raise ValueError('Supply matching binary source labels')
        labels.append(y.astype(int))
    y = np.concatenate(labels)
    if np.unique(y).size != 2:
        raise ValueError('Pooled source labels must contain both classes')
    ns = len(y)
    weights = np.ones(ns, dtype=float)
    if balanced:
        offset = 0
        for yp in labels:
            classes = np.unique(yp)
            for c in classes:
                ix = offset + np.flatnonzero(yp == c)
                weights[ix] = (ns / len(labels)) / len(classes) * np.ones(len(ix)) / len(ix)
            offset += len(yp)
    weights = weights * ns / weights.sum()
    if numerics == 'original':
        weights = np.maximum(weights, cfg.delta)
        weights = ns * weights / (weights.sum() + cfg.delta)
    else:
        weights = weights * ns / weights.sum()
    with threadpool_limits(limits=1):
        model = make_gradient_boosting(int(seed))
        model.fit(np.vstack(Xs), y, sample_weight=weights)
        probabilities = model.predict_proba(Xt)[:, list(model.classes_).index(1)]
    if not np.isfinite(probabilities).all():
        raise FloatingPointError('Invalid prediction probabilities')
    starts = np.cumsum([0] + [len(yp) for yp in labels])
    diagnostics = {'numerical_mode': numerics, 'n_train': ns, 'n_features_representation': Xt.shape[1], 'source_weight_sum': float(weights.sum()), 'project_weight_totals': tuple(float(weights[a:b].sum()) for a, b in zip(starts[:-1], starts[1:]))}
    return probabilities, diagnostics

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from ._core import standardize, source_names_for

BUDGETS = (1, 2, 3, 4)
MMD_SAMPLE_CAP = 512
MMD_SEED = 8421


def rank_sources(source_features, target_features, source_names=None, config=None, numerics='equation'):
    Xs, Xt = standardize(source_features, target_features, config, numerics)
    names = source_names_for(len(Xs), source_names)
    rng = np.random.default_rng(MMD_SEED)

    def pick(X):
        return X[np.sort(rng.choice(len(X), min(len(X), MMD_SAMPLE_CAP), replace=False))]

    samples = [pick(X) for X in Xs]
    T = pick(Xt)
    pilot = pick(np.vstack([*samples, T]))
    with threadpool_limits(limits=1):
        distances = cdist(pilot, pilot, 'sqeuclidean')
        positive = distances[distances > 0]
        bandwidth = float(np.median(positive)) if positive.size else 1.0
        ktt = float(np.exp(-cdist(T, T, 'sqeuclidean') / bandwidth).mean())
        scores = [max(0.0, float(np.exp(-cdist(X, X, 'sqeuclidean') / bandwidth).mean() + ktt - 2 * np.exp(-cdist(X, T, 'sqeuclidean') / bandwidth).mean())) for X in samples]
    if not np.isfinite(scores).all():
        raise FloatingPointError('Invalid MMD scores')
    ranked = tuple(sorted(range(len(Xs)), key=lambda i: (scores[i], names[i])))
    rows = [{'source': names[i], 'source_index': i, 'rank': r + 1, 'mmd_squared': scores[i], 'rbf_distance_scale': bandwidth, 'sample_size_source': len(samples[i]), 'sample_size_target': len(T), 'mmd_seed': MMD_SEED, 'mmd_sample_cap': MMD_SAMPLE_CAP, 'numerical_mode': numerics} for r, i in enumerate(ranked)]
    return ranked, rows


def nested_budgets(ranking):
    ranking = tuple(ranking)
    if not ranking or set(ranking) != set(range(len(ranking))):
        raise ValueError('Ranking must be a permutation of all source indices')
    return {k: tuple(sorted(ranking[:min(k, len(ranking))])) for k in BUDGETS}

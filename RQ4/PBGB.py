from ._core import pooled_prediction


def pbgb(source_projects, target_features, seed=0, config=None, numerics='equation'):
    return pooled_prediction(source_projects, target_features, True, seed, config, numerics)

import numpy as np

RANKINGS = ("confidence", "distance", "random", "raw_mass", "normalized_mass", "one_sided", "arithmetic")


def ranking_scores(ranking, plan, a, b, cost, pairs, confidence, seed, delta):
    if ranking == "confidence":
        return np.asarray(confidence, dtype=float).copy()
    if ranking == "low_confidence":
        return -np.asarray(confidence, dtype=float)
    if ranking == "distance":
        return -cost.min(axis=1)
    if ranking == "random":
        return np.random.default_rng(seed + 71013).random(len(a))
    if ranking == "raw_mass":
        return plan.sum(axis=1)
    if ranking == "normalized_mass":
        return plan.sum(axis=1) / (a + delta)
    u = plan / (a[:, None] + delta)
    if ranking == "one_sided":
        return u.max(axis=1)
    if ranking == "arithmetic":
        s = (u + plan / (b[None, :] + delta)) / 2.0
        result = np.zeros(len(a), dtype=float)
        for i, j in pairs:
            result[i] += plan[i, j] * s[i, j] / (a[i] + delta)
        return result
    raise ValueError(f"Unknown ranking: {ranking}")

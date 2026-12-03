import numpy as np
from PARTH import reciprocal_relations

MATCHING_VARIANTS = {
    "One-sided matching": "one_sided",
    "Mutual distance matching": "mutual_distance",
    "Arithmetic support matching": "arithmetic",
}


def mutual_pairs(score, top_l, rho, one_sided=False):
    row = [set(np.argsort(-r)[:top_l]) for r in score]
    col = [set(np.argsort(-r)[:top_l]) for r in score.T]
    return [(i, int(j)) for i, rr in enumerate(row) for j in rr if (one_sided or i in col[j]) and score[i, j] >= rho]


def matching_scores(plan, a, b, cost, config, matching="reciprocal"):
    if matching == "reciprocal":
        return reciprocal_relations(plan, a, b, config.reciprocal_top_l, config.rho, config.delta)
    u = plan / (a[:, None] + config.delta)
    w = plan / (b[None, :] + config.delta)
    if matching == "one_sided":
        R = u
        pairs = mutual_pairs(R, config.reciprocal_top_l, config.rho, True)
    elif matching == "arithmetic":
        R = (u + w) / 2.0
        pairs = mutual_pairs(R, config.reciprocal_top_l, config.rho)
    elif matching == "mutual_distance":
        R = np.sqrt(u * w)
        pairs = mutual_pairs(-cost, config.reciprocal_top_l, -np.inf)
        pairs = [(i, j) for i, j in pairs if R[i, j] >= config.rho]
    else:
        raise ValueError(f"Unknown matching: {matching}")
    R = np.clip(R, 0.0, 1.0)
    return R, plan * R, pairs

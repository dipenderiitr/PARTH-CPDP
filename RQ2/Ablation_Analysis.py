import numpy as np
from PARTH import project_aware_context_masses, reciprocal_relations

ABLATION_VARIANTS = {
    "PARTH": {},
    "w/o Context": {"single_context": True},
    "w/o Project Mass": {"balanced_mass": False},
    "Balanced OT": {"transported_mass": 1.0},
    "w/o Reciprocal": {"matching": "one_sided"},
    "w/o Alignment": {"alignment_alpha": 0.0},
    "w/o Hypergraph": {"representation": "none"},
    "w/o Weighting": {"project_weight": False, "class_weight": False, "confidence_weight": False},
}


def context_masses(source_contexts, target_contexts, config, balanced_mass=True):
    a, b = project_aware_context_masses(source_contexts, target_contexts, config.gamma)
    if not balanced_mass:
        a = np.asarray([c.size ** config.gamma for c in source_contexts], dtype=float)
        a /= a.sum()
    return a, b


def select_relations(plan, a, b, config, matching="reciprocal"):
    if matching == "reciprocal":
        return reciprocal_relations(plan, a, b, config.reciprocal_top_l, config.rho, config.delta)
    if matching != "one_sided":
        raise ValueError(matching)
    support = plan / (a[:, None] + config.delta)
    pairs = [(i, int(j)) for i, row in enumerate(support)
             for j in set(np.argsort(-row)[:config.reciprocal_top_l])
             if row[j] >= config.rho]
    support = np.clip(support, 0.0, 1.0)
    return support, plan * support, pairs

from itertools import combinations
import numpy as np
from PARTH import source_training_weights, equation_training_weights

FACTORIAL_VARIANTS = {
    "PARTH": (True, True, True),
    "w/o Weighting": (False, False, False),
    "Project Weight Only": (True, False, False),
    "Class Weight Only": (False, True, False),
    "Confidence Weight Only": (False, False, True),
    "Project + Class Weight": (True, True, False),
    "Project + Confidence Weight": (True, False, True),
    "Class + Confidence Weight": (False, True, True),
}


def factorial_weights(ys, contexts, confidence, blocks, config, flags, numerics="equation"):
    project, cls, conf = flags
    ns = len(ys)
    if project and cls and conf:
        if numerics == "original":
            return source_training_weights(ys, contexts, confidence, blocks, config)
        return equation_training_weights(ys, contexts, confidence, blocks, config)
    g = np.ones(ns, dtype=float)
    if conf:
        for context, score in zip(contexts, confidence):
            g[context.members] = config.eta_min + (1.0 - config.eta_min) * score
    if not project and not cls:
        return ns * g / g.sum()
    w = np.zeros(ns, dtype=float)
    for block in blocks:
        ix = np.arange(block["start"], block["end"])
        total = ns / len(blocks) if project else len(ix)
        if cls:
            classes = np.unique(ys[ix])
            for label in classes:
                group = ix[ys[ix] == label]
                w[group] = total / len(classes) * g[group] / g[group].sum()
        else:
            w[ix] = total * g[ix] / g[ix].sum()
    return w * ns / w.sum()


def factorial_effects(scores):
    if set(scores) != set(FACTORIAL_VARIANTS):
        raise ValueError("All eight factorial configurations are required")
    values = np.asarray([scores[name] for name in FACTORIAL_VARIANTS], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Factorial scores must be finite")
    flags = np.asarray(list(FACTORIAL_VARIANTS.values()), dtype=int)
    effects = {}
    for order in (1, 2, 3):
        for indices in combinations(range(3), order):
            signs = np.prod(2 * flags[:, indices] - 1, axis=1)
            label = "".join("PCQ"[i] for i in indices)
            effects[label] = np.mean(values[signs == 1], axis=0) - np.mean(values[signs == -1], axis=0)
    return effects

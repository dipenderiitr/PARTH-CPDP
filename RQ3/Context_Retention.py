import math
from dataclasses import replace
import numpy as np

RETENTION_BUDGETS = (0.25, 0.50, 0.75, 1.0)


def select_contexts(scores, retention):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Supply one finite score per source context")
    if not 0 < retention <= 1:
        raise ValueError("Retention must lie in (0, 1]")
    k = max(1, math.ceil(retention * len(scores)))
    return np.sort(np.argsort(-scores, kind="stable")[:k])


def restrict_contexts(X, ys, sc, tc, confidence, pairs, R, selected, blocks):
    selected = np.asarray(selected, dtype=int)
    if selected.ndim != 1 or not len(selected) or np.any(selected < 0) or np.any(selected >= len(sc)) or len(np.unique(selected)) != len(selected):
        raise ValueError("Supply distinct valid source-context indices")
    ordered = sorted(selected.tolist())
    ns = len(ys)
    keep = np.zeros(ns, dtype=bool)
    for i in ordered:
        keep[sc[i].members] = True
    source_indices = np.flatnonzero(keep)
    node_indices = np.r_[source_indices, np.arange(ns, len(X))]
    remap = np.full(len(X), -1, dtype=int)
    remap[node_indices] = np.arange(len(node_indices))
    new_sc = [replace(sc[i], members=remap[sc[i].members]) for i in ordered]
    new_tc = [replace(c, members=remap[c.members]) for c in tc]
    index_map = {i: j for j, i in enumerate(ordered)}
    new_pairs = [(index_map[i], j) for i, j in pairs if i in index_map]
    new_blocks = []
    cursor = 0
    for block in blocks:
        n = int(keep[block["start"]:block["end"]].sum())
        if n:
            new_blocks.append({**block, "start": cursor, "end": cursor + n})
            cursor += n
    labels = ys[source_indices]
    if np.unique(labels).size != 2:
        raise ValueError("Retained source contexts have only one class; no replacement is made")
    return X[node_indices], labels, new_sc, new_tc, confidence[ordered], new_pairs, R[ordered, :], new_blocks

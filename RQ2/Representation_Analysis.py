import numpy as np
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from PARTH import make_incidence, hypergraph_propagate_features

REPRESENTATION_VARIANTS = {
    "Local-only Hypergraph": {"representation": "local_only"},
    "Cross-domain-only Hypergraph": {"representation": "cross_only"},
    "k-NN Graph": {"representation": "knn"},
    "Centroid Augmentation": {"representation": "centroid"},
    "First-order Propagation": {"hops": 1},
}


def centroid_augmentation(X, sc, tc, pairs, R):
    local = np.zeros_like(X)
    cross = np.zeros_like(X)
    for c in sc + tc:
        local[c.members] = X[c.members].mean(axis=0)
        cross[c.members] = local[c.members]
    for i, c in enumerate(sc):
        js = [j for ii, j in pairs if ii == i]
        if js and R[i, js].sum() > 0:
            cross[c.members] = np.average(np.vstack([X[tc[j].members].mean(axis=0) for j in js]), axis=0, weights=R[i, js])
    for j, c in enumerate(tc):
        ii = [i for i, jj in pairs if jj == j]
        if ii and R[ii, j].sum() > 0:
            cross[c.members] = np.average(np.vstack([X[sc[i].members].mean(axis=0) for i in ii]), axis=0, weights=R[ii, j])
    return np.hstack([X, local, cross])


def knn_representation(X, hops=2, graph_k=10):
    n = len(X)
    k = min(graph_k, n - 1)
    if k == 0:
        A = sparse.eye(n, format="csr")
    else:
        model = NearestNeighbors(n_neighbors=k + 1, n_jobs=1).fit(X)
        dist, ix = model.kneighbors(X)
        rows = np.repeat(np.arange(n), k + 1)
        vals = dist.ravel()
        positive = vals[vals > 0]
        sigma = np.median(positive) if len(positive) else 1.0
        A = sparse.csr_matrix((np.exp(-vals ** 2 / (2 * sigma ** 2)), (rows, ix.ravel())), shape=(n, n))
        A = A.maximum(A.T)
        A.setdiag(1.0)
    degree = np.asarray(A.sum(axis=1)).ravel()
    inv = sparse.diags(1.0 / np.sqrt(degree))
    S = inv @ A @ inv
    features = [X]
    for _ in range(hops):
        features.append(S @ features[-1])
    return np.hstack(features)


def representation_features(X, sc, tc, pairs, R, config, mode="hypergraph", graph_k=10):
    if mode in {"none", "pooled"}:
        return X
    if mode == "centroid":
        return centroid_augmentation(X, sc, tc, pairs, R)
    if mode == "knn":
        return knn_representation(X, config.hops, graph_k)
    if mode not in {"hypergraph", "local_only", "cross_only"}:
        raise ValueError(mode)
    edges, weights = [], []
    if mode != "cross_only":
        edges.extend(c.members for c in sc + tc)
        weights.extend([1.0] * len(edges))
    if mode != "local_only":
        for i, j in pairs:
            if R[i, j] > 0:
                edges.append(np.concatenate([sc[i].members, tc[j].members]))
                weights.append(float(R[i, j]))
    if edges:
        H, w, _ = make_incidence(len(X), edges, weights)
    else:
        H, w = sparse.csr_matrix((len(X), 0)), np.empty(0)
    return hypergraph_propagate_features(X, H, w, config.hops)

from dataclasses import dataclass
import warnings
import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from PARTH import (PARTHConfig, fit_project_balanced_standardization, apply_standardization,
                   discover_project_contexts, project_aware_context_masses, context_cost_matrix,
                   effective_ot_regularization, exact_transport, entropic_partial_transport,
                   compute_context_alignment, make_incidence, hypergraph_propagate_features,
                   equation_training_weights, source_training_weights, make_gradient_boosting)
from .Reciprocal_Matching import matching_scores
from .Context_Retention import restrict_contexts


@dataclass(frozen=True)
class Geometry:
    X: np.ndarray
    ys: np.ndarray
    blocks: list
    sc: list
    tc: list
    a: np.ndarray
    b: np.ndarray
    cost: np.ndarray
    plan: np.ndarray
    config: PARTHConfig
    seed: int
    numerics: str
    diagnostics: dict


@dataclass(frozen=True)
class Relations:
    R: np.ndarray
    Q: np.ndarray
    pairs: list
    aligned: np.ndarray
    confidence: np.ndarray


def prepare_geometry(source_projects, target_features, seed=0, config=None, numerics="equation"):
    cfg = config or PARTHConfig()
    cfg.validate()
    if numerics not in {"equation", "original"}:
        raise ValueError("Unknown numerical mode")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    seed = int(seed)
    Xt = np.asarray(target_features, dtype=float)
    if Xt.ndim != 2 or min(Xt.shape) < 1 or not np.isfinite(Xt).all():
        raise ValueError("Supply a nonempty finite target feature matrix")
    X_blocks, y_blocks, blocks = [], [], []
    cursor = 0
    for i, (Xp, yp) in enumerate(source_projects):
        Xp, yp = np.asarray(Xp, dtype=float), np.asarray(yp)
        if Xp.ndim != 2 or not len(Xp) or Xp.shape[1] != Xt.shape[1] or not np.isfinite(Xp).all():
            raise ValueError("Source features must share the target metric space and be finite")
        if yp.ndim != 1 or len(yp) != len(Xp) or not np.isin(yp, [0, 1]).all():
            raise ValueError("Supply matching binary source labels")
        X_blocks.append(Xp)
        y_blocks.append(yp.astype(int))
        blocks.append({"project": str(i), "start": cursor, "end": cursor + len(Xp)})
        cursor += len(Xp)
    if not blocks:
        raise ValueError("At least one source project is required")
    ys = np.concatenate(y_blocks)
    if np.unique(ys).size != 2:
        raise ValueError("Pooled source labels must contain both classes")
    if seed * 1009 + max(104729, (len(blocks) - 1) * 7919 + 23) >= 2 ** 32:
        raise ValueError("Derived K-means seed exceeds the supported range")
    with threadpool_limits(limits=1):
        mean, sigma, safe_sigma = fit_project_balanced_standardization(X_blocks, cfg.delta)
        if numerics == "equation":
            safe_sigma = sigma + cfg.delta
        X = np.vstack([apply_standardization(Xp, mean, safe_sigma) for Xp in X_blocks + [Xt]])
        sc = []
        for bi, block in enumerate(blocks):
            sc.extend(discover_project_contexts(X, np.arange(block["start"], block["end"]), "source", block["project"], seed * 1009 + bi * 7919 + 23, cfg.kmeans_n_init, len(sc)))
        tc = discover_project_contexts(X, np.arange(len(ys), len(X)), "target", "target", seed * 1009 + 104729, cfg.kmeans_n_init, len(sc))
        a, b = project_aware_context_masses(sc, tc, cfg.gamma)
        D = cdist(np.vstack([c.centroid for c in sc]), np.vstack([c.centroid for c in tc]), "sqeuclidean") if numerics == "equation" else context_cost_matrix(sc, tc)
        eps = effective_ot_regularization(D, cfg)
        if numerics == "equation":
            plan, ot = exact_transport(a, b, D, cfg.transported_mass, eps, cfg)
        else:
            plan, ot = entropic_partial_transport(a, b, D, cfg.transported_mass, eps, cfg.ot_max_iter, cfg.ot_tolerance, cfg.delta)
    if not np.isfinite(plan).all() or np.any(plan < 0):
        raise FloatingPointError("Invalid transport plan")
    residual = max(0.0, float(np.max(plan.sum(axis=1) - a)), float(np.max(plan.sum(axis=0) - b)), abs(float(plan.sum()) - cfg.transported_mass))
    if residual > 1e-8:
        if numerics == "equation":
            raise FloatingPointError(f"Infeasible transport plan: {residual:.3g}")
        warnings.warn(f"Original numerical mode: transport constraints violated (residual={residual:.3g})", RuntimeWarning)
    diagnostics = {**ot, "numerical_mode": numerics, "ot_epsilon_effective": eps, "ot_residual": residual, "ot_feasible_1e_8": residual <= 1e-8, "n_source_contexts": len(sc), "n_target_contexts": len(tc)}
    return Geometry(X, ys, blocks, sc, tc, a, b, D, plan, cfg, seed, numerics, diagnostics)


def build_relations(geometry, matching="reciprocal"):
    g = geometry
    R, Q, pairs = matching_scores(g.plan, g.a, g.b, g.cost, g.config, matching)
    X, confidence, _ = compute_context_alignment(g.X, g.sc, g.tc, g.a, Q, pairs, g.config.alignment_alpha, g.config.delta)
    return Relations(R, Q, pairs, X, confidence)


def predict_retained(geometry, relations, selected=None):
    g, r = geometry, relations
    selected = np.arange(len(g.sc)) if selected is None else np.asarray(selected, dtype=int)
    X, ys, sc, tc, confidence, pairs, R, blocks = restrict_contexts(r.aligned, g.ys, g.sc, g.tc, r.confidence, r.pairs, r.R, selected, g.blocks)
    ns = len(ys)
    with threadpool_limits(limits=1):
        edges = [c.members for c in sc + tc]
        edge_weights = [1.0] * len(edges)
        for i, j in pairs:
            if R[i, j] > 0:
                edges.append(np.concatenate([sc[i].members, tc[j].members]))
                edge_weights.append(float(R[i, j]))
        H, w, incidence = make_incidence(len(X), edges, edge_weights)
        Z = hypergraph_propagate_features(X, H, w, g.config.hops)
        if g.numerics == "equation":
            weights = equation_training_weights(ys, sc, confidence, blocks, g.config)
            weights = weights * ns / weights.sum()
        else:
            weights = source_training_weights(ys, sc, confidence, blocks, g.config)
            weights = np.maximum(weights, g.config.delta)
            weights = ns * weights / (weights.sum() + g.config.delta)
        if not np.isfinite(Z).all() or not np.isfinite(weights).all() or np.any(weights <= 0):
            raise FloatingPointError("Invalid classifier inputs")
        model = make_gradient_boosting(g.seed)
        model.fit(Z[:ns], ys, sample_weight=weights)
        p = model.predict_proba(Z[ns:])[:, list(model.classes_).index(1)]
    if not np.isfinite(p).all():
        raise FloatingPointError("Invalid probabilities")
    diagnostics = {**g.diagnostics, **incidence, "retained_contexts": len(sc), "selected_context_ids": tuple(g.sc[i].context_id for i in sorted(selected)), "retained_instances": ns, "retained_projects": len(blocks), "retained_context_fraction": len(sc) / len(g.sc), "retained_instance_fraction": ns / len(g.ys), "n_relations": len(pairs), "mean_confidence": float(confidence.mean()), "n_features_representation": Z.shape[1], "source_weight_sum": float(weights.sum())}
    return p, diagnostics

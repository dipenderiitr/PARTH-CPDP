from dataclasses import dataclass, replace
import warnings
import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
from PARTH import (PARTHConfig, fit_project_balanced_standardization, apply_standardization,
                   discover_project_contexts, context_cost_matrix, effective_ot_regularization,
                   exact_transport, entropic_partial_transport, compute_context_alignment)
from .Ablation_Analysis import context_masses, select_relations
from .Factorial_Weighting import factorial_weights
from .Representation_Analysis import representation_features
from .Classifier_Analysis import classifier_for


@dataclass(frozen=True)
class Variant:
    single_context: bool = False
    balanced_mass: bool = True
    matching: str = "reciprocal"
    representation: str = "hypergraph"
    project_weight: bool = True
    class_weight: bool = True
    confidence_weight: bool = True
    classifier: str = "GB"
    transported_mass: float | None = None
    alignment_alpha: float | None = None
    hops: int | None = None
    graph_k: int = 10


def prepare_inputs(source_projects, target_features, config, numerics):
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
    mean, sigma, safe_sigma = fit_project_balanced_standardization(X_blocks, config.delta)
    if numerics == "equation":
        safe_sigma = sigma + config.delta
    X = np.vstack([apply_standardization(Xp, mean, safe_sigma) for Xp in X_blocks + [Xt]])
    return X, ys, blocks


def fit_variant(source_projects, target_features, variant, seed=0, config=None, numerics="equation"):
    if numerics not in {"equation", "original"}:
        raise ValueError("Unknown numerical mode")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    seed = int(seed)
    cfg = config or PARTHConfig()
    overrides = {k: getattr(variant, k) for k in ("transported_mass", "alignment_alpha", "hops") if getattr(variant, k) is not None}
    cfg = replace(cfg, **overrides)
    cfg.validate()
    with threadpool_limits(limits=1):
        X, ys, blocks = prepare_inputs(source_projects, target_features, cfg, numerics)
        ns = len(ys)
        if seed * 1009 + max(104729, (len(blocks) - 1) * 7919 + 23) >= 2 ** 32:
            raise ValueError("Derived K-means seed exceeds supported range")
        sc, tc, pairs = [], [], []
        confidence = np.empty(0)
        diagnostics = {"numerical_mode": numerics, "classifier": variant.classifier, "representation": variant.representation}
        flags = (variant.project_weight, variant.class_weight, variant.confidence_weight)
        if variant.representation == "pooled":
            Z = X
            flags = (flags[0], flags[1], False)
        else:
            mult = 0.0 if variant.single_context else 1.0
            for bi, block in enumerate(blocks):
                sc.extend(discover_project_contexts(X, np.arange(block["start"], block["end"]), "source", block["project"], seed * 1009 + bi * 7919 + 23, cfg.kmeans_n_init, len(sc), mult))
            tc = discover_project_contexts(X, np.arange(ns, len(X)), "target", "target", seed * 1009 + 104729, cfg.kmeans_n_init, len(sc), mult)
            a, b = context_masses(sc, tc, cfg, variant.balanced_mass)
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
            R, Q, pairs = select_relations(plan, a, b, cfg, variant.matching)
            Xa, confidence, _ = compute_context_alignment(X, sc, tc, a, Q, pairs, cfg.alignment_alpha, cfg.delta)
            Z = representation_features(Xa, sc, tc, pairs, R, cfg, variant.representation, variant.graph_k)
            diagnostics.update(ot, ot_residual=residual, ot_feasible_1e_8=residual <= 1e-8, ot_epsilon_effective=eps, n_source_contexts=len(sc), n_target_contexts=len(tc), n_relations=len(pairs))
        weights = factorial_weights(ys, sc, confidence, blocks, cfg, flags, numerics)
        if numerics == "original":
            weights = np.maximum(weights, cfg.delta)
            weights = ns * weights / (weights.sum() + cfg.delta)
        else:
            weights = weights * ns / weights.sum()
        if not np.isfinite(Z).all() or not np.isfinite(weights).all() or np.any(weights <= 0):
            raise FloatingPointError("Invalid classifier inputs")
        model = classifier_for(variant.classifier, seed)
        model.fit(Z[:ns], ys, sample_weight=weights)
        p = model.predict_proba(Z[ns:])[:, list(model.classes_).index(1)]
        if not np.isfinite(p).all():
            raise FloatingPointError("Invalid probabilities")
        diagnostics.update(n_features_representation=Z.shape[1], n_train=ns, source_weight_sum=float(weights.sum()))
        return p, diagnostics

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.special import logsumexp
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier
from threadpoolctl import threadpool_limits

_HAS_SCIPY = True


@dataclass(frozen=True)
class PARTHConfig:
    gamma: float = 0.5
    transported_mass: float = 0.8
    reciprocal_top_l: int = 2
    rho: float = 0.1
    hops: int = 2
    ot_epsilon: float = 0.05
    ot_epsilon_mode: str = 'relative_median'
    alignment_alpha: float = 1.0
    delta: float = 1e-12
    eta_min: float = 0.1
    ot_max_iter: int = 1000
    ot_tolerance: float = 1e-10
    kmeans_n_init: int = 10

    def validate(self) -> None:
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError('gamma must lie in [0, 1]')
        if not 0.0 < self.transported_mass <= 1.0:
            raise ValueError('transported_mass must lie in (0, 1]')
        if self.reciprocal_top_l < 1:
            raise ValueError('reciprocal_top_l must be at least 1')
        if not 0.0 <= self.rho <= 1.0:
            raise ValueError('rho must lie in [0, 1]')
        if self.hops < 0:
            raise ValueError('hops must be non-negative')
        if self.ot_epsilon <= 0:
            raise ValueError('ot_epsilon must be positive')
        if self.ot_epsilon_mode not in {'absolute', 'relative_median'}:
            raise ValueError('ot_epsilon_mode must be absolute or relative_median')
        if not 0 <= self.alignment_alpha <= 1:
            raise ValueError('alignment_alpha must lie in [0, 1]')
        if self.delta <= 0:
            raise ValueError('delta must be positive')
        if not 0.0 < self.eta_min <= 1.0:
            raise ValueError('eta_min must lie in (0, 1]')
        if self.ot_max_iter < 1:
            raise ValueError('ot_max_iter must be at least 1')
        if self.ot_tolerance <= 0:
            raise ValueError('ot_tolerance must be positive')
        if self.kmeans_n_init < 1:
            raise ValueError('kmeans_n_init must be at least 1')


@dataclass
class Context:
    context_id: int
    domain: str
    project: str
    members: np.ndarray
    centroid: np.ndarray

    @property
    def size(self) -> int:
        return int(len(self.members))


def fit_project_balanced_standardization(source_projects: List[np.ndarray], delta: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not source_projects:
        raise ValueError('At least one source project is required')
    project_means = np.vstack([np.mean(Xp, axis=0) for Xp in source_projects])
    mean = np.mean(project_means, axis=0)
    project_variances_about_mean = np.vstack([np.mean((Xp - mean[None, :]) ** 2, axis=0) for Xp in source_projects])
    variance = np.mean(project_variances_about_mean, axis=0)
    variance = np.maximum(variance, 0.0)
    sigma = np.sqrt(variance)
    safe_sigma = np.where(np.isfinite(sigma) & (sigma > delta), sigma, 1.0)
    return (mean, sigma, safe_sigma)


def apply_standardization(X: np.ndarray, mean: np.ndarray, safe_sigma: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    return (X - mean[None, :]) / safe_sigma[None, :]


def logarithmic_context_count(n: int) -> int:
    if n <= 0:
        return 0
    return int(min(n, max(2, math.ceil(math.log2(n)))))


def discover_project_contexts(X_all: np.ndarray, member_indices: np.ndarray, domain: str, project: str, seed: int, n_init: int, context_id_start: int, multiplier: float=1.0) -> List[Context]:
    member_indices = np.asarray(member_indices, dtype=int)
    n = int(len(member_indices))
    if n == 0:
        return []
    k = min(n, max(1, int(round(logarithmic_context_count(n) * multiplier))))
    X_project = X_all[member_indices]
    if k >= n:
        labels = np.arange(n, dtype=int)
    elif k <= 1:
        labels = np.zeros(n, dtype=int)
    else:
        labels = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(X_project)
    contexts: List[Context] = []
    next_id = context_id_start
    for label in sorted(np.unique(labels).tolist()):
        local_positions = np.flatnonzero(labels == label)
        members = member_indices[local_positions]
        centroid = np.mean(X_all[members], axis=0)
        contexts.append(Context(context_id=next_id, domain=domain, project=project, members=members, centroid=np.asarray(centroid, dtype=float)))
        next_id += 1
    return contexts


def context_cost_matrix(source_contexts: List[Context], target_contexts: List[Context]) -> np.ndarray:
    source_centroids = np.vstack([c.centroid for c in source_contexts])
    target_centroids = np.vstack([c.centroid for c in target_contexts])
    return np.sum((source_centroids[:, None, :] - target_centroids[None, :, :]) ** 2, axis=2)


def project_aware_context_masses(source_contexts: List[Context], target_contexts: List[Context], gamma: float) -> Tuple[np.ndarray, np.ndarray]:
    projects = sorted(set((context.project for context in source_contexts)))
    if not projects:
        raise ValueError('No source projects available for context mass allocation')
    source_mass = np.zeros(len(source_contexts), dtype=float)
    for project in projects:
        indices = [i for i, context in enumerate(source_contexts) if context.project == project]
        sizes_gamma = np.asarray([source_contexts[i].size ** gamma for i in indices], dtype=float)
        denominator = float(np.sum(sizes_gamma))
        if denominator <= 0:
            sizes_gamma = np.ones(len(indices), dtype=float)
            denominator = float(len(indices))
        for local_position, context_index in enumerate(indices):
            source_mass[context_index] = 1.0 / len(projects) * sizes_gamma[local_position] / denominator
    target_sizes = np.asarray([context.size for context in target_contexts], dtype=float)
    target_mass = target_sizes / float(np.sum(target_sizes))
    source_mass /= float(np.sum(source_mass))
    target_mass /= float(np.sum(target_mass))
    return (source_mass, target_mass)


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray, delta: float) -> np.ndarray:
    out = np.ones_like(numerator, dtype=float)
    np.divide(numerator, denominator, out=out, where=np.abs(denominator) > delta)
    out = np.where(np.isfinite(out), out, 1.0)
    return out


def effective_ot_regularization(cost: np.ndarray, config: PARTHConfig) -> float:
    if config.ot_epsilon_mode == 'absolute':
        return max(float(config.ot_epsilon), config.delta)
    positive = cost[np.isfinite(cost) & (cost > config.delta)]
    scale = float(np.median(positive)) if positive.size else 1.0
    return max(float(config.ot_epsilon) * scale, config.delta)


def entropic_partial_transport(a: np.ndarray, b: np.ndarray, cost: np.ndarray, transported_mass: float, regularization: float, max_iter: int, tolerance: float, delta: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    cost = np.asarray(cost, dtype=float)
    max_mass = min(float(np.sum(a)), float(np.sum(b)))
    m = float(transported_mass)
    if not 0 < m <= max_mass + 1e-12:
        raise ValueError(f'Infeasible transported mass {m}; maximum is {max_mass}')
    if regularization <= 0:
        raise ValueError('OT regularization must be positive')
    exponent = np.clip(-cost / regularization, -700.0, 50.0)
    plan = np.exp(exponent)
    plan_sum = float(np.sum(plan))
    if not np.isfinite(plan_sum) or plan_sum <= 0:
        plan = np.ones_like(cost, dtype=float)
        plan_sum = float(np.sum(plan))
    plan *= m / plan_sum
    q1 = np.ones_like(plan)
    q2 = np.ones_like(plan)
    q3 = np.ones_like(plan)
    error = float('inf')
    iterations = 0
    for iteration in range(max_iter):
        previous = plan.copy()
        projected_input = plan * q1
        row_sums = np.sum(projected_input, axis=1)
        row_scales = np.minimum(a / np.maximum(row_sums, delta), 1.0)
        row_projected = row_scales[:, None] * projected_input
        q1 *= _safe_ratio(previous, row_projected, delta)
        previous_row = row_projected.copy()
        projected_input = row_projected * q2
        col_sums = np.sum(projected_input, axis=0)
        col_scales = np.minimum(b / np.maximum(col_sums, delta), 1.0)
        col_projected = projected_input * col_scales[None, :]
        q2 *= _safe_ratio(previous_row, col_projected, delta)
        previous_col = col_projected.copy()
        projected_input = col_projected * q3
        total = float(np.sum(projected_input))
        if not np.isfinite(total) or total <= 0:
            raise FloatingPointError('Partial OT projection collapsed to zero mass')
        plan = projected_input * (m / total)
        q3 *= _safe_ratio(previous_col, plan, delta)
        if not np.all(np.isfinite(plan)):
            raise FloatingPointError('Non-finite values in partial OT plan')
        if iteration % 10 == 0 or iteration == max_iter - 1:
            error = float(np.linalg.norm(previous - plan))
            if error <= tolerance:
                iterations = iteration + 1
                break
        iterations = iteration + 1
    plan = np.maximum(plan, 0.0)
    for _ in range(5):
        row_sums = np.sum(plan, axis=1)
        plan *= np.minimum(a / np.maximum(row_sums, delta), 1.0)[:, None]
        col_sums = np.sum(plan, axis=0)
        plan *= np.minimum(b / np.maximum(col_sums, delta), 1.0)[None, :]
        total = float(np.sum(plan))
        if total > 0:
            plan *= m / total
    meta = {'ot_iterations': int(iterations), 'ot_final_error': float(error), 'ot_plan_mass': float(np.sum(plan)), 'ot_max_row_excess': float(np.max(np.sum(plan, axis=1) - a)), 'ot_max_col_excess': float(np.max(np.sum(plan, axis=0) - b))}
    return (plan, meta)


def _balanced_entropy_transport(a, b, cost, transported_mass, eps, cfg):
    from scipy.optimize import minimize
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    cost = np.asarray(cost, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or cost.shape != (len(a), len(b)):
        raise ValueError('Balanced OT: inconsistent marginal or cost shapes')
    if not np.all(np.isfinite(cost)) or not np.isfinite(eps) or eps <= 0:
        raise ValueError('Balanced OT: invalid context costs or regularization')
    if (a <= 0).any() or (b <= 0).any():
        raise ValueError('Balanced OT: masses must be strictly positive')
    mass = float(transported_mass)
    if not np.isclose(a.sum(), mass, atol=1e-11, rtol=0) or not np.isclose(b.sum(), mass, atol=1e-11, rtol=0):
        raise ValueError('Balanced OT: total mass must equal both marginal sums')
    log_kernel = -cost / eps
    log_kernel -= float(np.max(log_kernel))
    log_a = np.log(a)
    log_b = np.log(b)
    u = np.zeros(len(a), dtype=float)
    v = np.zeros(len(b), dtype=float)
    tol = max(float(cfg.ot_tolerance), 1e-10)
    max_iter = max(int(cfg.ot_max_iter), 20000)
    plan = None
    residual = float('inf')
    delta_change = float('inf')
    last_plan = None
    optimizer = 'log_sinkhorn_balanced'
    for iteration in range(1, max_iter + 1):
        u = log_a - logsumexp(log_kernel + v[None, :], axis=1)
        v = log_b - logsumexp(log_kernel + u[:, None], axis=0)
        if iteration == 1 or iteration % 10 == 0 or iteration == max_iter:
            plan = np.exp(log_kernel + u[:, None] + v[None, :])
            residual = max(float(np.max(np.abs(plan.sum(axis=1) - a))), float(np.max(np.abs(plan.sum(axis=0) - b))), abs(float(plan.sum()) - mass))
            delta_change = float(np.max(np.abs(plan - last_plan))) if last_plan is not None else float('inf')
            if residual <= tol:
                break
            last_plan = plan
    if residual > tol:
        optimizer = 'log_sinkhorn_plus_dual_lbfgs'

        def dual_obj(q):
            z = log_kernel + q[None, :]
            log_z = logsumexp(z, axis=1)
            log_P = log_a[:, None] + z - log_z[:, None]
            P = np.exp(log_P)
            objective = float(np.dot(a, log_z) - np.dot(b, q))
            gradient = P.sum(axis=0) - b
            return (objective, gradient)
        fit = minimize(dual_obj, v, jac=True, method='L-BFGS-B', options={'maxiter': 10000, 'gtol': max(tol / 10.0, 1e-12), 'ftol': 1e-15, 'maxls': 50})
        q = np.asarray(fit.x)
        z = log_kernel + q[None, :]
        plan = np.exp(log_a[:, None] + z - logsumexp(z, axis=1)[:, None])
        residual = max(float(np.max(np.abs(plan.sum(axis=1) - a))), float(np.max(np.abs(plan.sum(axis=0) - b))), abs(float(plan.sum()) - mass))
        iteration += int(fit.nit)
        delta_change = float(np.max(np.abs(dual_obj(q)[1])))
    if not np.all(np.isfinite(plan)) or residual > max(tol, 1e-10):
        raise FloatingPointError(f'Balanced OT numerical failure: optimizer={optimizer}, iterations={iteration}, marginal_residual={residual:.3g}; the plan was rejected rather than used for prediction')
    return (plan, {'ot_solver_backend': optimizer, 'ot_iterations': int(iteration), 'ot_final_error': float(residual), 'ot_plan_mass': float(plan.sum()), 'ot_max_row_excess': float(np.max(plan.sum(axis=1) - a)), 'ot_max_col_excess': float(np.max(plan.sum(axis=0) - b)), 'ot_complementarity': 0.0})


def exact_transport(a, b, cost, m, eps, cfg):
    a, b = (np.asarray(a), np.asarray(b))
    if abs(float(m) - float(a.sum())) <= 1e-11 and abs(float(m) - float(b.sum())) <= 1e-11:
        return _balanced_entropy_transport(a, b, cost, m, eps, cfg)
    loga, logb = (np.log(a), np.log(b))
    logp = -cost / eps
    logp += np.log(m) - logsumexp(logp)
    qr = np.zeros(len(a))
    qc = np.zeros(len(b))
    qm = 0.0
    tol = cfg.ot_tolerance
    cap = max(cfg.ot_max_iter, 20000)
    err = res = float('inf')
    for it in range(1, cap + 1):
        prev = logp.copy()
        z = logp + qr[:, None]
        shift = np.minimum(loga - logsumexp(z, axis=1), 0)
        logp = z + shift[:, None]
        qr = -shift
        z = logp + qc[None, :]
        shift = np.minimum(logb - logsumexp(z, axis=0), 0)
        logp = z + shift[None, :]
        qc = -shift
        z = logp + qm
        shift = np.log(m) - logsumexp(z)
        logp = z + shift
        qm = -shift
        if it % 10 == 0 or it == 1 or it == cap:
            p = np.exp(logp)
            err = float(np.max(np.abs(p - np.exp(prev))))
            res = max(float(np.max(p.sum(1) - a)), float(np.max(p.sum(0) - b)), abs(float(p.sum()) - m))
            comp = max(float(np.max(np.abs(qr * (a - p.sum(1))))), float(np.max(np.abs(qc * (b - p.sum(0))))))
            if res <= max(tol, 1e-10) and err <= tol and (comp <= 1e-08):
                break
    p = np.exp(logp)
    if res > max(tol, 1e-10) or err > tol or comp > 1e-08:
        raise FloatingPointError(f'Equation-mode OT failed convergence: iter={it}, residual={res:.3g}, change={err:.3g}, complementarity={comp:.3g}')
    return (p, dict(ot_solver_backend='log_dykstra_partial', ot_iterations=it, ot_final_error=err, ot_plan_mass=float(p.sum()), ot_max_row_excess=float(np.max(p.sum(1) - a)), ot_max_col_excess=float(np.max(p.sum(0) - b)), ot_complementarity=comp))


def reciprocal_relations(plan: np.ndarray, source_mass: np.ndarray, target_mass: np.ndarray, top_l: int, rho: float, delta: float) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    support_target_given_source = plan / (source_mass[:, None] + delta)
    support_source_given_target = plan / (target_mass[None, :] + delta)
    R = np.sqrt(np.maximum(support_target_given_source, 0.0) * np.maximum(support_source_given_target, 0.0))
    R = np.clip(R, 0.0, 1.0)
    Q = plan * R
    row_top: List[set] = []
    for i in range(R.shape[0]):
        row_top.append(set(np.argsort(-R[i])[:min(top_l, R.shape[1])].tolist()))
    col_top: List[set] = []
    for j in range(R.shape[1]):
        col_top.append(set(np.argsort(-R[:, j])[:min(top_l, R.shape[0])].tolist()))
    retained: List[Tuple[int, int]] = []
    for i in range(R.shape[0]):
        for j in row_top[i]:
            if i in col_top[j] and float(R[i, j]) >= rho:
                retained.append((i, j))
    return (R, Q, retained)


def compute_context_alignment(X_all: np.ndarray, source_contexts: List[Context], target_contexts: List[Context], source_mass: np.ndarray, Q: np.ndarray, retained: List[Tuple[int, int]], alpha: float, delta: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    aligned = X_all.copy()
    confidences = np.zeros(len(source_contexts), dtype=float)
    barycenters = np.vstack([context.centroid for context in source_contexts]).copy()
    retained_by_source: Dict[int, List[int]] = {}
    for source_index, target_index in retained:
        retained_by_source.setdefault(source_index, []).append(target_index)
    for source_index, source_context in enumerate(source_contexts):
        target_indices = retained_by_source.get(source_index, [])
        if not target_indices:
            continue
        weights = Q[source_index, target_indices]
        weight_sum = float(np.sum(weights))
        if weight_sum <= delta:
            continue
        target_centroids = np.vstack([target_contexts[j].centroid for j in target_indices])
        beta = np.sum(weights[:, None] * target_centroids, axis=0) / (weight_sum + delta)
        confidence = weight_sum / (source_mass[source_index] + delta)
        confidence = float(np.clip(confidence, 0.0, 1.0))
        shift = alpha * confidence * (beta - source_context.centroid)
        aligned[source_context.members] = X_all[source_context.members] + shift
        confidences[source_index] = confidence
        barycenters[source_index] = beta
    return (aligned, confidences, barycenters)


def source_training_weights(ys: np.ndarray, source_contexts: List[Context], context_confidences: np.ndarray, source_blocks: List[Dict[str, Any]], config: PARTHConfig) -> np.ndarray:
    ys = np.asarray(ys, dtype=int)
    ns = int(len(ys))
    n_projects = int(len(source_blocks))
    if ns < 1 or n_projects < 1:
        raise ValueError('Source labels and source projects must be non-empty')
    g = np.full(ns, config.eta_min, dtype=float)
    for context_index, context in enumerate(source_contexts):
        confidence = float(np.clip(context_confidences[context_index], 0.0, 1.0))
        context_g = config.eta_min + (1.0 - config.eta_min) * confidence
        g[context.members] = context_g
    weights = np.zeros(ns, dtype=float)
    project_weight_totals: Dict[str, float] = {}
    project_class_weight_totals: Dict[str, Dict[str, float]] = {}
    for block in source_blocks:
        start = int(block['start'])
        end = int(block['end'])
        project = str(block['project'])
        indices = np.arange(start, end, dtype=int)
        observed_classes = np.unique(ys[indices])
        if len(observed_classes) == 0:
            raise ValueError(f'Source project {project} has no observed class')
        project_class_weight_totals[project] = {}
        class_total = ns / (n_projects * len(observed_classes))
        for label in observed_classes:
            group = indices[ys[indices] == label]
            denominator = float(np.sum(g[group]))
            if denominator <= config.delta:
                raise FloatingPointError(f'Non-positive confidence denominator for project={project}, class={label}')
            weights[group] = class_total * g[group] / denominator
            project_class_weight_totals[project][str(int(label))] = float(np.sum(weights[group]))
        project_weight_totals[project] = float(np.sum(weights[indices]))
    weights = np.maximum(weights, config.delta)
    weights *= ns / (float(np.sum(weights)) + config.delta)
    expected_project_total = ns / n_projects
    for block in source_blocks:
        start = int(block['start'])
        end = int(block['end'])
        actual = float(np.sum(weights[start:end]))
        if not np.isclose(actual, expected_project_total, rtol=1e-07, atol=1e-08):
            raise FloatingPointError(f"Project weight normalization failed for {block['project']}: expected {expected_project_total}, obtained {actual}")
    if not np.isclose(float(np.sum(weights)), float(ns), rtol=1e-07, atol=1e-08):
        raise FloatingPointError('Global source-weight normalization failed')
    return weights


def make_incidence(n_nodes: int, edges: List[Sequence[int]], weights: Optional[Sequence[float]]=None) -> Tuple[Any, np.ndarray, Dict[str, Any]]:
    clean_edges: List[List[int]] = []
    clean_weights: List[float] = []
    if weights is None:
        weights = [1.0] * len(edges)
    for edge, weight in zip(edges, weights):
        members = sorted(set((int(i) for i in edge if 0 <= int(i) < n_nodes)))
        if not members:
            continue
        clean_edges.append(members)
        clean_weights.append(float(weight) if np.isfinite(weight) and weight > 0 else 1.0)
    if not clean_edges:
        raise ValueError('PARTH produced no hyperedges')
    rows: List[int] = []
    cols: List[int] = []
    for edge_index, members in enumerate(clean_edges):
        rows.extend(members)
        cols.extend([edge_index] * len(members))
    data = np.ones(len(rows), dtype=float)
    if _HAS_SCIPY:
        H = sparse.csr_matrix((data, (rows, cols)), shape=(n_nodes, len(clean_edges)))
    else:
        H = np.zeros((n_nodes, len(clean_edges)), dtype=float)
        H[rows, cols] = 1.0
    weight_array = np.asarray(clean_weights, dtype=float)
    sizes = np.asarray([len(edge) for edge in clean_edges], dtype=float)
    meta = {'n_hyperedges': int(len(clean_edges)), 'avg_hyperedge_size': float(np.mean(sizes)), 'min_hyperedge_size': float(np.min(sizes)), 'max_hyperedge_size': float(np.max(sizes)), 'avg_hyperedge_weight': float(np.mean(weight_array)), 'min_hyperedge_weight': float(np.min(weight_array)), 'max_hyperedge_weight': float(np.max(weight_array))}
    return (H, weight_array, meta)


def hypergraph_propagate_features(X: np.ndarray, H: Any, weights: np.ndarray, hops: int=2) -> np.ndarray:
    if H is None:
        return X
    weights = np.asarray(weights, dtype=float)
    weights = np.where(np.isfinite(weights), weights, 1.0)
    weights = np.maximum(weights, 1e-12)

    def propagate_once(Z: np.ndarray) -> np.ndarray:
        if _HAS_SCIPY and sparse.issparse(H):
            edge_degree = np.asarray(H.sum(axis=0)).ravel()
            node_degree = np.asarray(H.dot(weights)).ravel()
            edge_degree = np.maximum(edge_degree, 1e-12)
            node_degree = np.maximum(node_degree, 1e-12)
            normalized_nodes = Z * (1.0 / np.sqrt(node_degree))[:, None]
            edge_features = H.T.dot(normalized_nodes)
            edge_features *= (weights / edge_degree)[:, None]
            propagated = H.dot(edge_features)
            return propagated * (1.0 / np.sqrt(node_degree))[:, None]
        dense_H = np.asarray(H, dtype=float)
        edge_degree = np.maximum(np.sum(dense_H, axis=0), 1e-12)
        node_degree = np.maximum(dense_H.dot(weights), 1e-12)
        normalized_nodes = Z * (1.0 / np.sqrt(node_degree))[:, None]
        edge_features = dense_H.T.dot(normalized_nodes)
        edge_features *= (weights / edge_degree)[:, None]
        propagated = dense_H.dot(edge_features)
        return propagated * (1.0 / np.sqrt(node_degree))[:, None]
    features = [np.asarray(X, dtype=float)]
    current = features[0]
    for _ in range(max(0, int(hops))):
        current = propagate_once(current)
        features.append(current)
    return np.hstack(features)


def make_gradient_boosting(seed: int) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(loss='log_loss', learning_rate=0.1, n_estimators=100, subsample=1.0, criterion='friedman_mse', min_samples_split=2, min_samples_leaf=1, min_weight_fraction_leaf=0.0, max_depth=3, min_impurity_decrease=0.0, init=None, random_state=seed, max_features=None, verbose=0, max_leaf_nodes=None, warm_start=False, validation_fraction=0.1, n_iter_no_change=None, tol=0.0001, ccp_alpha=0.0)


def equation_training_weights(ys, source_contexts, confidences, source_blocks, config):
    ns = len(ys)
    g = np.full(ns, config.eta_min, dtype=float)
    for context, confidence in zip(source_contexts, confidences):
        g[context.members] = config.eta_min + (1.0 - config.eta_min) * confidence
    weights = np.zeros(ns, dtype=float)
    for block in source_blocks:
        indices = np.arange(block["start"], block["end"])
        classes = np.unique(ys[indices])
        total = ns / (len(source_blocks) * len(classes))
        for label in classes:
            group = indices[ys[indices] == label]
            weights[group] = total * g[group] / g[group].sum()
    weights *= ns / weights.sum()
    return weights


class PARTH:
    def __init__(self, config=None, seed=0, numerics="equation"):
        self.config = PARTHConfig() if config is None else config
        self.config.validate()
        if numerics not in {"equation", "original"}:
            raise ValueError("numerics must be 'equation' or 'original'")
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.seed = int(seed)
        self.numerics = numerics

    def fit_predict(self, source_projects, target_features):
        with threadpool_limits(limits=1):
            return self._fit_predict(source_projects, target_features)

    def _fit_predict(self, source_projects, target_features):
        cfg = self.config
        cfg.validate()
        sources = list(source_projects)
        if not sources:
            raise ValueError("At least one labeled source project is required")
        Xt = np.asarray(target_features, dtype=float)
        if Xt.ndim != 2 or min(Xt.shape) < 1 or not np.all(np.isfinite(Xt)):
            raise ValueError("Target features must be a nonempty finite 2-D matrix")
        X_blocks, y_blocks, blocks = [], [], []
        cursor = 0
        for p, (Xp, yp) in enumerate(sources):
            Xp = np.asarray(Xp, dtype=float)
            yp = np.asarray(yp)
            if Xp.ndim != 2 or len(Xp) == 0 or Xp.shape[1] != Xt.shape[1]:
                raise ValueError("Source and target projects must share the same ordered metric space")
            if not np.all(np.isfinite(Xp)):
                raise ValueError("Supply finite, imputed source features")
            if yp.ndim != 1 or len(yp) != len(Xp) or not np.all(np.isin(yp, [0, 1])):
                raise ValueError("Source labels must be one-dimensional binary arrays matching source rows")
            X_blocks.append(Xp)
            y_blocks.append(yp.astype(int))
            blocks.append({"project": str(p), "start": cursor, "end": cursor + len(Xp)})
            cursor += len(Xp)
        ys = np.concatenate(y_blocks)
        if np.unique(ys).size != 2:
            raise ValueError("Pooled source labels must contain both classes")
        seed = self.seed
        if seed * 1009 + max(104729, (len(blocks) - 1) * 7919 + 23) >= 2**32:
            raise ValueError("Derived K-means seed exceeds the supported range")
        mean, sigma, safe_sigma = fit_project_balanced_standardization(X_blocks, cfg.delta)
        if self.numerics == "equation":
            safe_sigma = sigma + cfg.delta
        Xs = np.vstack([apply_standardization(Xp, mean, safe_sigma) for Xp in X_blocks])
        Xt = apply_standardization(Xt, mean, safe_sigma)
        ns = len(ys)
        X = np.vstack([Xs, Xt])
        sc = []
        for bi, block in enumerate(blocks):
            members = np.arange(block["start"], block["end"])
            sc.extend(discover_project_contexts(X, members, "source", block["project"],
                       seed * 1009 + bi * 7919 + 23, cfg.kmeans_n_init, len(sc)))
        tc = discover_project_contexts(X, np.arange(ns, len(X)), "target", "target",
                                      seed * 1009 + 104729, cfg.kmeans_n_init, len(sc))
        a, b = project_aware_context_masses(sc, tc, cfg.gamma)
        if self.numerics == "equation":
            D = cdist(np.vstack([c.centroid for c in sc]), np.vstack([c.centroid for c in tc]), "sqeuclidean")
        else:
            D = context_cost_matrix(sc, tc)
        eps = effective_ot_regularization(D, cfg)
        if self.numerics == "equation":
            plan, ot = exact_transport(a, b, D, cfg.transported_mass, eps, cfg)
        else:
            plan, ot = entropic_partial_transport(a, b, D, cfg.transported_mass, eps,
                         cfg.ot_max_iter, cfg.ot_tolerance, cfg.delta)
        residual = max(0.0, float(np.max(plan.sum(axis=1) - a)),
                       float(np.max(plan.sum(axis=0) - b)),
                       abs(float(plan.sum()) - cfg.transported_mass))
        if not np.all(np.isfinite(plan)) or np.any(plan < 0):
            raise FloatingPointError("Invalid transport plan")
        if residual > 1e-8:
            if self.numerics == "equation":
                raise FloatingPointError(f"Infeasible transport plan: residual={residual:.3g}")
            warnings.warn(f"Original numerical mode: transport constraints violated (residual={residual:.3g})", RuntimeWarning)
        R, Q, pairs = reciprocal_relations(plan, a, b, cfg.reciprocal_top_l, cfg.rho, cfg.delta)
        Xa, confidence, barycenters = compute_context_alignment(X, sc, tc, a, Q, pairs, cfg.alignment_alpha, cfg.delta)
        edges = [c.members for c in sc + tc]
        edge_weights = [1.0] * len(edges)
        for i, j in pairs:
            if R[i, j] > 0:
                edges.append(np.concatenate([sc[i].members, tc[j].members]))
                edge_weights.append(float(R[i, j]))
        H, w, incidence = make_incidence(len(Xa), edges, edge_weights)
        Z = hypergraph_propagate_features(Xa, H, w, cfg.hops)
        if self.numerics == "equation":
            weights = equation_training_weights(ys, sc, confidence, blocks, cfg)
            weights = weights * ns / weights.sum()
        else:
            weights = source_training_weights(ys, sc, confidence, blocks, cfg)
            weights = np.maximum(weights, cfg.delta)
            weights = ns * weights / (weights.sum() + cfg.delta)
        if not np.all(np.isfinite(Z)) or not np.all(np.isfinite(weights)) or np.any(weights <= 0):
            raise FloatingPointError("Invalid classifier inputs")
        model = make_gradient_boosting(seed)
        model.fit(Z[:ns], ys, sample_weight=weights)
        probabilities = model.predict_proba(Z[ns:])[:, list(model.classes_).index(1)]
        if not np.all(np.isfinite(probabilities)):
            raise FloatingPointError("Invalid target probabilities")
        self.model_ = model
        self.source_contexts_ = sc
        self.target_contexts_ = tc
        self.source_mass_ = a
        self.target_mass_ = b
        self.cost_matrix_ = D
        self.transport_plan_ = plan
        self.reciprocal_support_ = R
        self.mass_weighted_support_ = Q
        self.retained_relations_ = pairs
        self.context_confidence_ = confidence
        self.target_barycenters_ = barycenters
        self.incidence_matrix_ = H
        self.hyperedge_weights_ = w
        self.source_weights_ = weights
        self.source_blocks_ = blocks
        self.target_probabilities_ = probabilities
        self.transport_diagnostics_ = {**ot, "numerical_mode": self.numerics,
                                       "ot_epsilon_effective": eps, "ot_residual": residual,
                                       "ot_feasible_1e_8": residual <= 1e-8}
        self.incidence_diagnostics_ = incidence
        return probabilities.copy()

    def predict_labels(self):
        if not hasattr(self, "target_probabilities_"):
            raise RuntimeError("Call fit_predict for the target batch first")
        return (self.target_probabilities_ >= 0.5).astype(int)


def parth(source_projects, target_features, seed=0, config=None, numerics="equation"):
    return PARTH(config=config, seed=seed, numerics=numerics).fit_predict(source_projects, target_features)


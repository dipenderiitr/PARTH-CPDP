from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, StandardScaler
try:
    from cvxopt import matrix as cvx_matrix
    from cvxopt import solvers as cvx_solvers
    cvx_solvers.options['show_progress'] = False
    HAS_CVXOPT = True
except Exception:
    cvx_matrix = None
    cvx_solvers = None
    HAS_CVXOPT = False
SELECTED_SOURCE_K = 5
UTILIZATION_SCHEME = 'wVote'
GRAPH_SIGMA = 0.1
LR_MAX_ITER = 1000
KMM_B = 1000.0
KMM_GAMMA: Optional[float] = None
KMM_PG_MAX_ITER = 1000
KMM_PG_TOL = 1e-06
KMM_MAX_QP_INSTANCES = 2000
KMM_MAX_TARGET_INSTANCES = 3000
BETA_MAX_TARGET_INSTANCES = 2000

def deterministic_indices(n: int, max_n: int, seed: int) -> np.ndarray:
    if n <= max_n:
        return np.arange(n, dtype=int)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=max_n, replace=False).astype(int))

def safe_project_auc(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    try:
        value = float(roc_auc_score(y_true, probabilities))
        return value if np.isfinite(value) else 0.5
    except Exception:
        return 0.5

def zscore_project(X: np.ndarray) -> np.ndarray:
    return StandardScaler().fit_transform(X)

def bellwether_selection(source_data: Dict[str, Tuple[np.ndarray, np.ndarray]], k: int, seed: int) -> Tuple[List[str], Dict[str, float]]:
    source_names = list(source_data.keys())
    if len(source_names) <= k:
        return (source_names, {name: 0.0 for name in source_names})
    standardized = {name: (zscore_project(X), y) for name, (X, y) in source_data.items()}
    pairwise_auc: Dict[Tuple[str, str], float] = {}
    for train_index, train_name in enumerate(source_names):
        X_train, y_train = standardized[train_name]
        classifier = LogisticRegression(class_weight='balanced', max_iter=LR_MAX_ITER, random_state=seed + train_index)
        try:
            classifier.fit(X_train, y_train)
        except Exception:
            continue
        for test_name in source_names:
            if test_name == train_name:
                continue
            X_test, y_test = standardized[test_name]
            try:
                probabilities = classifier.predict_proba(X_test)[:, 1]
                auc = safe_project_auc(y_test, probabilities)
            except Exception:
                auc = 0.5
            pairwise_auc[train_name, test_name] = auc
    scores = {name: 0.0 for name in source_names}
    for test_name in source_names:
        performances = [(train_name, pairwise_auc.get((train_name, test_name), 0.5)) for train_name in source_names if train_name != test_name]
        performances.sort(key=lambda item: (item[1], item[0]))
        for rank, (train_name, _auc) in enumerate(performances, start=1):
            scores[train_name] += float(rank)
    ranked = sorted(source_names, key=lambda name: (-scores[name], name))
    return (ranked[:min(k, len(ranked))], scores)

def project_capped_simplex(values: np.ndarray, target_sum: float, upper_bound: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0:
        return values
    target_sum = float(target_sum)
    upper_bound = float(upper_bound)
    if target_sum <= 0:
        return np.zeros_like(values)
    if target_sum >= n * upper_bound:
        return np.full_like(values, upper_bound)
    low = float(np.min(values) - upper_bound)
    high = float(np.max(values))
    for _ in range(100):
        midpoint = (low + high) / 2.0
        projected = np.clip(values - midpoint, 0.0, upper_bound)
        if float(np.sum(projected)) > target_sum:
            low = midpoint
        else:
            high = midpoint
    projected = np.clip(values - (low + high) / 2.0, 0.0, upper_bound)
    residual = target_sum - float(np.sum(projected))
    for _ in range(10):
        if abs(residual) <= 1e-10:
            break
        free = np.flatnonzero((projected > 1e-12) & (projected < upper_bound - 1e-12))
        if len(free) == 0:
            free = np.flatnonzero(projected < upper_bound - 1e-12)
        if len(free) == 0:
            break
        projected[free] = np.clip(projected[free] + residual / len(free), 0.0, upper_bound)
        residual = target_sum - float(np.sum(projected))
    return projected

def largest_eigenvalue_power(matrix: np.ndarray, iterations: int=30) -> float:
    n = matrix.shape[0]
    if n == 0:
        return 1.0
    vector = np.ones(n, dtype=float)
    vector /= max(np.linalg.norm(vector), 1e-12)
    eigenvalue = 1.0
    for _ in range(iterations):
        next_vector = matrix @ vector
        norm = np.linalg.norm(next_vector)
        if not np.isfinite(norm) or norm <= 1e-12:
            return 1.0
        vector = next_vector / norm
        eigenvalue = float(vector @ (matrix @ vector))
    return max(eigenvalue, 1e-08)

def solve_kmm_qp_fallback(K: np.ndarray, kappa: np.ndarray, B: float) -> np.ndarray:
    n = K.shape[0]
    weights = np.ones(n, dtype=float)
    step = 1.0 / largest_eigenvalue_power(K)
    for _ in range(KMM_PG_MAX_ITER):
        gradient = K @ weights - kappa
        proposed = weights - step * gradient
        new_weights = project_capped_simplex(proposed, target_sum=float(n), upper_bound=B)
        difference = np.linalg.norm(new_weights - weights)
        denominator = max(np.linalg.norm(weights), 1.0)
        weights = new_weights
        if difference / denominator < KMM_PG_TOL:
            break
    return weights

def solve_kmm_qp(K: np.ndarray, kappa: np.ndarray, B: float) -> np.ndarray:
    n = K.shape[0]
    K = (K + K.T) / 2.0 + np.eye(n) * 1e-08
    if HAS_CVXOPT:
        try:
            P = cvx_matrix(K)
            q = cvx_matrix(-kappa)
            G = cvx_matrix(np.vstack([np.eye(n), -np.eye(n)]))
            h = cvx_matrix(np.hstack([np.full(n, B), np.zeros(n)]))
            A = cvx_matrix(np.ones((1, n)))
            b = cvx_matrix([float(n)])
            solution = cvx_solvers.qp(P, q, G, h, A, b)
            if solution.get('status', '') in {'optimal', 'optimal_inaccurate'}:
                weights = np.array(solution['x']).ravel()
                if np.all(np.isfinite(weights)):
                    return weights
        except Exception as error:
            logging.warning('CVXOPT KMM QP failed; using projected-gradient fallback: %s', error)
    return solve_kmm_qp_fallback(K, kappa, B)

def solve_simplex_qp(Q: np.ndarray) -> np.ndarray:
    Q = np.asarray(Q, dtype=float)
    k = Q.shape[0]
    if k == 1:
        return np.array([1.0], dtype=float)
    Q = (Q + Q.T) / 2.0 + np.eye(k) * 1e-10
    if HAS_CVXOPT:
        try:
            P = cvx_matrix(2.0 * Q)
            q = cvx_matrix(np.zeros(k))
            G = cvx_matrix(-np.eye(k))
            h = cvx_matrix(np.zeros(k))
            A = cvx_matrix(np.ones((1, k)))
            b = cvx_matrix([1.0])
            solution = cvx_solvers.qp(P, q, G, h, A, b)
            if solution.get('status', '') in {'optimal', 'optimal_inaccurate'}:
                beta = np.array(solution['x']).ravel()
                if np.all(np.isfinite(beta)):
                    beta = np.clip(beta, 0.0, None)
                    total = float(np.sum(beta))
                    if total > 0:
                        return beta / total
        except Exception:
            pass
    beta = np.full(k, 1.0 / k, dtype=float)
    lipschitz = max(2.0 * largest_eigenvalue_power(Q, iterations=50), 1e-08)
    step = 1.0 / lipschitz
    for _ in range(5000):
        proposed = beta - step * (2.0 * Q @ beta)
        new_beta = project_capped_simplex(proposed, target_sum=1.0, upper_bound=1.0)
        if np.linalg.norm(new_beta - beta) < 1e-10:
            beta = new_beta
            break
        beta = new_beta
    beta = np.clip(beta, 0.0, None)
    total = float(np.sum(beta))
    if total <= 0:
        return np.full(k, 1.0 / k, dtype=float)
    return beta / total

def rbf_kernel_matrix(X: np.ndarray, Y: np.ndarray, gamma: float) -> np.ndarray:
    squared_distances = cdist(X, Y, metric='sqeuclidean')
    return np.exp(-gamma * squared_distances)

def compute_kmm_weights_exact(X_source: np.ndarray, X_target: np.ndarray, B: float, gamma: Optional[float]) -> np.ndarray:
    n_source = X_source.shape[0]
    n_target = X_target.shape[0]
    effective_gamma = float(gamma) if gamma is not None else 1.0 / max(X_source.shape[1], 1)
    K = rbf_kernel_matrix(X_source, X_source, effective_gamma)
    K = (K + K.T) / 2.0
    K_source_target = rbf_kernel_matrix(X_source, X_target, effective_gamma)
    kappa = float(n_source) / max(n_target, 1) * np.sum(K_source_target, axis=1)
    weights = solve_kmm_qp(K, kappa, B)
    weights = np.asarray(weights, dtype=float)
    weights = np.where(np.isfinite(weights), weights, 1.0)
    weights = np.clip(weights, 0.0, B)
    mean_weight = float(np.mean(weights))
    if mean_weight > 1e-12:
        weights = weights / mean_weight
    return weights

def compute_kmm_weights(X_source: np.ndarray, X_target: np.ndarray, B: float=1000.0, gamma: Optional[float]=None, seed: int=42) -> np.ndarray:
    X_source = np.asarray(X_source, dtype=float)
    X_target = np.asarray(X_target, dtype=float)
    if X_source.shape[0] == 0:
        return np.array([], dtype=float)
    target_indices = deterministic_indices(X_target.shape[0], KMM_MAX_TARGET_INSTANCES, seed + 100)
    X_target_for_kmm = X_target[target_indices]
    if X_source.shape[0] <= KMM_MAX_QP_INSTANCES:
        return compute_kmm_weights_exact(X_source, X_target_for_kmm, B, gamma)
    logging.info('[KMM] source n=%d; estimating on deterministic subset n=%d', X_source.shape[0], KMM_MAX_QP_INSTANCES)
    source_indices = deterministic_indices(X_source.shape[0], KMM_MAX_QP_INSTANCES, seed)
    X_source_sample = X_source[source_indices]
    sampled_weights = compute_kmm_weights_exact(X_source_sample, X_target_for_kmm, B, gamma)
    nearest = NearestNeighbors(n_neighbors=1, algorithm='auto')
    nearest.fit(X_source_sample)
    nearest_indices = nearest.kneighbors(X_source, return_distance=False).ravel()
    full_weights = sampled_weights[nearest_indices]
    full_weights = np.where(np.isfinite(full_weights), full_weights, 1.0)
    full_weights = np.clip(full_weights, 0.0, B)
    mean_weight = float(np.mean(full_weights))
    if mean_weight > 1e-12:
        full_weights = full_weights / mean_weight
    return full_weights

@dataclass
class TransferredSource:
    name: str
    X: np.ndarray
    y: np.ndarray
    kmm_weights: np.ndarray
    classifier: LogisticRegression

@dataclass
class ThreeStageResult:
    transferred_sources: List[TransferredSource]
    beta: np.ndarray
    vote_weights: np.ndarray
    selected_names: List[str]
    bellwether_scores: Dict[str, float]

def fit_weighted_source_classifier(X: np.ndarray, y: np.ndarray, sample_weights: np.ndarray, seed: int) -> LogisticRegression:
    classifier = LogisticRegression(class_weight='balanced', max_iter=LR_MAX_ITER, random_state=seed)
    classifier.fit(X, y, sample_weight=sample_weights)
    return classifier

def compute_beta(transferred_sources: List[TransferredSource], X_target: np.ndarray, sigma: float=0.1, seed: int=42) -> np.ndarray:
    n_sources = len(transferred_sources)
    if n_sources == 1:
        return np.array([1.0], dtype=float)
    if sigma <= 0:
        raise ValueError('GRAPH_SIGMA must be positive')
    target_indices = deterministic_indices(X_target.shape[0], BETA_MAX_TARGET_INSTANCES, seed)
    X_target_beta = X_target[target_indices]
    X_target_normalized = MinMaxScaler().fit_transform(X_target_beta)
    H = np.column_stack([transferred.classifier.predict_proba(X_target_beta)[:, 1] for transferred in transferred_sources])
    squared_distances = cdist(X_target_normalized, X_target_normalized, metric='sqeuclidean')
    W = np.exp(-squared_distances / (2.0 * sigma * sigma))
    degree = np.sum(W, axis=1)
    Q = H.T @ (degree[:, None] * H) - H.T @ W @ H
    Q = (Q + Q.T) / 2.0
    return solve_simplex_qp(Q)

def beta_to_vote_weights(beta: np.ndarray) -> np.ndarray:
    beta = np.asarray(beta, dtype=float)
    if len(beta) == 1:
        return np.array([1.0], dtype=float)
    beta_safe = np.clip(beta, 1e-12, 1.0 - 1e-12)
    vote_weights = np.log(1.0 / beta_safe)
    vote_weights = np.where(np.isfinite(vote_weights), vote_weights, 0.0)
    total = float(np.sum(vote_weights))
    if total <= 1e-12:
        return np.full(len(beta), 1.0 / len(beta), dtype=float)
    return vote_weights / total

def weighted_vote_probabilities(transferred_sources: List[TransferredSource], X: np.ndarray, normalized_vote_weights: np.ndarray) -> np.ndarray:
    source_probabilities = np.vstack([transferred.classifier.predict_proba(X)[:, 1] for transferred in transferred_sources])
    probabilities = normalized_vote_weights @ source_probabilities
    return np.asarray(probabilities, dtype=float).ravel()

def train_three_stage_mstl(source_data: Dict[str, Tuple[np.ndarray, np.ndarray]], X_target: np.ndarray, seed: int) -> ThreeStageResult:
    source_names = list(source_data.keys())
    if not source_names:
        raise ValueError('No eligible source projects are available')
    selected_names, bellwether_scores = bellwether_selection(source_data, k=SELECTED_SOURCE_K, seed=seed)
    logging.info('[Stage 1] Selected sources: %s', selected_names)
    transferred_sources: List[TransferredSource] = []
    for source_index, source_name in enumerate(selected_names):
        X_source, y_source = source_data[source_name]
        kmm_weights = compute_kmm_weights(X_source, X_target, B=KMM_B, gamma=KMM_GAMMA, seed=seed + source_index * 1000)
        classifier = fit_weighted_source_classifier(X_source, y_source, kmm_weights, seed=seed + source_index)
        transferred_sources.append(TransferredSource(name=source_name, X=X_source, y=y_source, kmm_weights=kmm_weights, classifier=classifier))
    beta = compute_beta(transferred_sources, X_target, sigma=GRAPH_SIGMA, seed=seed + 90000)
    vote_weights = beta_to_vote_weights(beta)
    logging.info('[Stage 3] beta=%s', np.array2string(beta, precision=6))
    logging.info('[Stage 3] vote weights=%s', np.array2string(vote_weights, precision=6))
    return ThreeStageResult(transferred_sources=transferred_sources, beta=beta, vote_weights=vote_weights, selected_names=selected_names, bellwether_scores=bellwether_scores)

def predict(source_data, X_target, seed=0):
    result = train_three_stage_mstl(source_data, X_target, seed)
    probabilities = weighted_vote_probabilities(result.transferred_sources, X_target, result.vote_weights)
    return (probabilities, result)

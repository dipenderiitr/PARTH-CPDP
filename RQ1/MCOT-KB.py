from __future__ import annotations
import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.spatial.distance import cdist, pdist
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import NearestNeighbors
try:
    import ot
    HAS_POT = True
except Exception:
    ot = None
    HAS_POT = False
try:
    from cvxopt import matrix as cvx_matrix
    from cvxopt import solvers as cvx_solvers
    cvx_solvers.options['show_progress'] = False
    HAS_CVXOPT = True
except Exception:
    cvx_matrix = None
    cvx_solvers = None
    HAS_CVXOPT = False
BASE_SEED = 0
PERROT_SEEN_FRACTION = 0.6
PERROT_KERNEL = 'linear'
PERROT_MU = 1.0
PERROT_ETA = 1e-08
PERROT_BIAS = True
PERROT_MAX_ITER = 20
PERROT_TOL = 1e-05
PERROT_MAX_SEEN_INSTANCES: Optional[int] = None
PERROT_MAX_TARGET_INSTANCES: Optional[int] = None
NCL_NEIGHBORS = 3
SPY_NEIGHBORS = 5
SPY_BOUNDARY_THRESHOLD = 0.5
N_BOOTSTRAPS = 20
N_SELECTED_BOOTSTRAPS = 10
BOOTSTRAP_SIZE_FACTOR = 1.0
KMM_B = 1000.0
KMM_GAMMA: Optional[float] = None
KMM_PG_MAX_ITER = 1000
KMM_PG_TOL = 1e-06
KMM_MAX_QP_INSTANCES: Optional[int] = 2000
KMM_MAX_TARGET_INSTANCES: Optional[int] = 3000
KMM_GAMMA_SAMPLE_SIZE = 1500
NUMERICAL_DELTA = 1e-12

def deterministic_indices(n: int, max_n: Optional[int], seed: int) -> np.ndarray:
    if max_n is None or n <= max_n:
        return np.arange(n, dtype=int)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=max_n, replace=False).astype(int))

def ensure_2d_finite(X: np.ndarray, name: str) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f'{name} must be a two-dimensional matrix.')
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f'{name} is empty.')
    if not np.all(np.isfinite(X)):
        raise ValueError(f'{name} contains non-finite values after preprocessing.')
    return X

def project_balanced_standardize(source_matrices: Dict[str, np.ndarray], target_matrix: np.ndarray) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    project_means = np.vstack([np.mean(matrix, axis=0) for matrix in source_matrices.values()])
    global_mean = np.mean(project_means, axis=0)
    project_variances = np.vstack([np.mean((matrix - global_mean) ** 2, axis=0) for matrix in source_matrices.values()])
    global_variance = np.mean(project_variances, axis=0)
    global_scale = np.sqrt(np.maximum(global_variance, 0.0))
    global_scale = np.where(global_scale <= NUMERICAL_DELTA, 1.0, global_scale)
    transformed_sources = {name: (matrix - global_mean) / global_scale for name, matrix in source_matrices.items()}
    transformed_target = (target_matrix - global_mean) / global_scale
    return (transformed_sources, transformed_target, global_mean, global_scale)

@dataclass
class PerrotAdaptationInfo:
    source_name: str
    n_total: int
    n_seen: int
    n_unseen: int
    n_seen_fit: int
    n_target_fit: int

def split_seen_unseen_indices(n_samples: int, seen_fraction: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if n_samples < 1:
        raise ValueError('Cannot split an empty source project.')
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n_samples)
    n_seen = int(round(seen_fraction * n_samples))
    if n_samples >= 3:
        n_seen = min(max(n_seen, 2), n_samples - 1)
    else:
        n_seen = n_samples
    return (np.sort(permutation[:n_seen]), np.sort(permutation[n_seen:]))

def make_perrot_mapper() -> Any:
    if not HAS_POT:
        raise ImportError('MCOT-KB requires the POT package for PerrotOTDA. Install it with: pip install POT')
    return ot.da.MappingTransport(kernel=PERROT_KERNEL, mu=PERROT_MU, eta=PERROT_ETA, bias=PERROT_BIAS, max_iter=PERROT_MAX_ITER, tol=PERROT_TOL, verbose=False)

def adapt_one_source_perrot(source_name: str, X_source: np.ndarray, X_target: np.ndarray, seed: int) -> Tuple[np.ndarray, PerrotAdaptationInfo]:
    X_source = ensure_2d_finite(X_source, f'source {source_name}')
    X_target = ensure_2d_finite(X_target, 'target')
    seen_indices, unseen_indices = split_seen_unseen_indices(len(X_source), PERROT_SEEN_FRACTION, seed)
    X_seen = X_source[seen_indices]
    X_unseen = X_source[unseen_indices]
    seen_fit_indices = deterministic_indices(len(X_seen), PERROT_MAX_SEEN_INSTANCES, seed + 101)
    target_fit_indices = deterministic_indices(len(X_target), PERROT_MAX_TARGET_INSTANCES, seed + 211)
    mapper = make_perrot_mapper()
    mapper.fit(Xs=X_seen[seen_fit_indices], Xt=X_target[target_fit_indices])
    X_seen_adapted = np.asarray(mapper.transform(Xs=X_seen), dtype=float)
    if len(X_unseen) > 0:
        X_unseen_adapted = np.asarray(mapper.transform(Xs=X_unseen), dtype=float)
    else:
        X_unseen_adapted = np.empty((0, X_source.shape[1]), dtype=float)
    adapted = np.empty_like(X_source, dtype=float)
    adapted[seen_indices] = X_seen_adapted
    if len(unseen_indices) > 0:
        adapted[unseen_indices] = X_unseen_adapted
    if not np.all(np.isfinite(adapted)):
        raise ValueError(f'PerrotOTDA generated non-finite values for {source_name}.')
    info = PerrotAdaptationInfo(source_name=source_name, n_total=len(X_source), n_seen=len(seen_indices), n_unseen=len(unseen_indices), n_seen_fit=len(seen_fit_indices), n_target_fit=len(target_fit_indices))
    return (adapted, info)

@dataclass
class PreparedFold:
    source_names: List[str]
    source_X: Dict[str, np.ndarray]
    source_y: Dict[str, np.ndarray]
    target_X: np.ndarray

def adapt_all_sources_perrot(fold: PreparedFold, seed: int) -> Tuple[np.ndarray, np.ndarray, List[PerrotAdaptationInfo]]:
    adapted_matrices: List[np.ndarray] = []
    adapted_labels: List[np.ndarray] = []
    infos: List[PerrotAdaptationInfo] = []
    for source_index, source_name in enumerate(fold.source_names):
        source_seed = seed + source_index * 100003
        adapted, info = adapt_one_source_perrot(source_name, fold.source_X[source_name], fold.target_X, source_seed)
        adapted_matrices.append(adapted)
        adapted_labels.append(fold.source_y[source_name])
        infos.append(info)
    return (np.vstack(adapted_matrices), np.concatenate(adapted_labels), infos)

def nearest_indices_excluding_self(X: np.ndarray, n_neighbors: int) -> List[np.ndarray]:
    n_samples = len(X)
    if n_samples <= 1:
        return [np.array([], dtype=int) for _ in range(n_samples)]
    query_k = min(n_samples, n_neighbors + 1)
    model = NearestNeighbors(n_neighbors=query_k, algorithm='auto', metric='euclidean', n_jobs=-1)
    model.fit(X)
    raw_neighbors = model.kneighbors(X, return_distance=False)
    output: List[np.ndarray] = []
    for index, neighbors in enumerate(raw_neighbors):
        filtered = [int(value) for value in neighbors if int(value) != index]
        output.append(np.asarray(filtered[:n_neighbors], dtype=int))
    return output

def neighborhood_cleaning_rule(X: np.ndarray, y: np.ndarray, n_neighbors: int=3) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    X = ensure_2d_finite(X, 'NCL input')
    y = np.asarray(y, dtype=int)
    if len(X) != len(y):
        raise ValueError('NCL feature and label lengths differ.')
    if len(np.unique(y)) < 2 or len(y) <= n_neighbors:
        return (X.copy(), y.copy(), {'removed_a1': 0, 'removed_a2': 0})
    majority_label = 0
    minority_label = 1
    majority_indices = np.where(y == majority_label)[0]
    minority_indices = np.where(y == minority_label)[0]
    if len(majority_indices) == 0 or len(minority_indices) == 0:
        return (X.copy(), y.copy(), {'removed_a1': 0, 'removed_a2': 0})
    neighbors = nearest_indices_excluding_self(X, n_neighbors)
    A1: set[int] = set()
    A2: set[int] = set()
    for index in majority_indices:
        local = neighbors[index]
        if len(local) == 0:
            continue
        predicted = int(np.mean(y[local]) >= 0.5)
        if predicted != majority_label:
            A1.add(int(index))
    if len(majority_indices) >= len(minority_indices) / 2.0:
        for index in minority_indices:
            local = neighbors[index]
            if len(local) == 0:
                continue
            predicted = int(np.mean(y[local]) >= 0.5)
            if predicted != minority_label:
                for neighbor in local:
                    if y[neighbor] == majority_label:
                        A2.add(int(neighbor))
    remove = A1.union(A2)
    keep_mask = np.ones(len(y), dtype=bool)
    if remove:
        keep_mask[np.asarray(sorted(remove), dtype=int)] = False
    X_clean = X[keep_mask]
    y_clean = y[keep_mask]
    if len(np.unique(y_clean)) < 2:
        return (X.copy(), y.copy(), {'removed_a1': 0, 'removed_a2': 0})
    return (X_clean, y_clean, {'removed_a1': len(A1), 'removed_a2': len(A2.difference(A1))})

def spy_resampling(X: np.ndarray, y: np.ndarray, n_neighbors: int=5, boundary_threshold: float=0.5) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    X = ensure_2d_finite(X, 'SPY input')
    y = np.asarray(y, dtype=int).copy()
    if len(X) != len(y):
        raise ValueError('SPY feature and label lengths differ.')
    if len(np.unique(y)) < 2 or len(y) <= 1:
        return (X.copy(), y.copy(), {'relabelled': 0})
    minority_indices = np.where(y == 1)[0]
    majority_indices = np.where(y == 0)[0]
    if len(minority_indices) == 0 or len(majority_indices) == 0:
        return (X.copy(), y.copy(), {'relabelled': 0})
    neighbors = nearest_indices_excluding_self(X, n_neighbors)
    relabel_candidates: set[int] = set()
    for index in minority_indices:
        local = neighbors[index]
        if len(local) == 0:
            continue
        local_majority = local[y[local] == 0]
        majority_ratio = len(local_majority) / float(len(local))
        if majority_ratio <= boundary_threshold:
            relabel_candidates.update((int(value) for value in local_majority))
    max_relabels = max(0, len(majority_indices) - 1)
    selected = np.asarray(sorted(relabel_candidates)[:max_relabels], dtype=int)
    if len(selected) > 0:
        y[selected] = 1
    if len(np.unique(y)) < 2:
        return (X.copy(), np.asarray(y, dtype=int), {'relabelled': 0})
    return (X.copy(), y, {'relabelled': int(len(selected))})

def ncl_spy_resample(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    X_ncl, y_ncl, ncl_info = neighborhood_cleaning_rule(X, y, n_neighbors=NCL_NEIGHBORS)
    X_spy, y_spy, spy_info = spy_resampling(X_ncl, y_ncl, n_neighbors=SPY_NEIGHBORS, boundary_threshold=SPY_BOUNDARY_THRESHOLD)
    if len(np.unique(y_spy)) < 2:
        raise ValueError('NCL-SPY produced a single-class training set.')
    return (X_spy, y_spy, {'n_before': len(y), 'n_after_ncl': len(y_ncl), 'n_after_spy': len(y_spy), 'ncl_removed_a1': ncl_info['removed_a1'], 'ncl_removed_a2': ncl_info['removed_a2'], 'spy_relabelled': spy_info['relabelled'], 'defective_before': int(np.sum(y == 1)), 'defective_after': int(np.sum(y_spy == 1))})

def median_rbf_gamma(X_source: np.ndarray, X_target: np.ndarray, seed: int) -> float:
    combined = np.vstack([X_source, X_target])
    indices = deterministic_indices(len(combined), KMM_GAMMA_SAMPLE_SIZE, seed)
    sample = combined[indices]
    if len(sample) < 2:
        return 1.0 / max(X_source.shape[1], 1)
    squared_distances = pdist(sample, metric='sqeuclidean')
    positive = squared_distances[np.isfinite(squared_distances) & (squared_distances > 0)]
    if len(positive) == 0:
        return 1.0 / max(X_source.shape[1], 1)
    median_squared_distance = float(np.median(positive))
    return 1.0 / max(2.0 * median_squared_distance, 1e-12)

def rbf_kernel_matrix(X: np.ndarray, Y: np.ndarray, gamma: float) -> np.ndarray:
    return np.exp(-gamma * cdist(X, Y, metric='sqeuclidean'))

def project_capped_simplex(values: np.ndarray, target_sum: float, upper_bound: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0:
        return values
    target_sum = float(np.clip(target_sum, 0.0, n * upper_bound))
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
    return np.clip(values - (low + high) / 2.0, 0.0, upper_bound)

def project_kmm_constraints(values: np.ndarray, lower_sum: float, upper_sum: float, B: float) -> np.ndarray:
    projected = np.clip(np.asarray(values, dtype=float), 0.0, B)
    current_sum = float(np.sum(projected))
    if current_sum < lower_sum:
        return project_capped_simplex(projected, lower_sum, B)
    if current_sum > upper_sum:
        return project_capped_simplex(projected, upper_sum, B)
    return projected

def largest_eigenvalue_power(matrix: np.ndarray, iterations: int=40) -> float:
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

def solve_kmm_projected_gradient(K: np.ndarray, kappa: np.ndarray, B: float, epsilon: float) -> np.ndarray:
    n = K.shape[0]
    lower_sum = max(0.0, n * (1.0 - epsilon))
    upper_sum = min(n * B, n * (1.0 + epsilon))
    beta = project_kmm_constraints(np.ones(n, dtype=float), lower_sum, upper_sum, B)
    step = 1.0 / largest_eigenvalue_power(K)
    for _ in range(KMM_PG_MAX_ITER):
        gradient = K @ beta - kappa
        candidate = project_kmm_constraints(beta - step * gradient, lower_sum, upper_sum, B)
        difference = np.linalg.norm(candidate - beta)
        denominator = max(np.linalg.norm(beta), 1.0)
        beta = candidate
        if difference / denominator < KMM_PG_TOL:
            break
    return beta

def solve_kmm_qp(K: np.ndarray, kappa: np.ndarray, B: float, epsilon: float) -> np.ndarray:
    K = np.asarray(K, dtype=float)
    kappa = np.asarray(kappa, dtype=float)
    n = K.shape[0]
    K = (K + K.T) / 2.0 + np.eye(n) * 1e-08
    lower_sum = max(0.0, n * (1.0 - epsilon))
    upper_sum = min(n * B, n * (1.0 + epsilon))
    if HAS_CVXOPT:
        try:
            P = cvx_matrix(K)
            q = cvx_matrix(-kappa)
            G = cvx_matrix(np.vstack([np.eye(n), -np.eye(n), np.ones((1, n)), -np.ones((1, n))]))
            h = cvx_matrix(np.hstack([np.full(n, B), np.zeros(n), np.array([upper_sum]), np.array([-lower_sum])]))
            solution = cvx_solvers.qp(P, q, G, h)
            if solution.get('status', '') in {'optimal', 'optimal_inaccurate'}:
                beta = np.asarray(solution['x'], dtype=float).ravel()
                if np.all(np.isfinite(beta)):
                    return np.clip(beta, 0.0, B)
        except Exception as error:
            logging.warning('CVXOPT KMM failed; using projected gradient: %s', error)
    return solve_kmm_projected_gradient(K, kappa, B, epsilon)

def compute_kmm_weights_exact(X_source: np.ndarray, X_target: np.ndarray, B: float, gamma: Optional[float], seed: int) -> Tuple[np.ndarray, float]:
    n_source = len(X_source)
    n_target = len(X_target)
    if n_source == 0 or n_target == 0:
        raise ValueError('KMM requires non-empty source and target matrices.')
    gamma_value = float(gamma) if gamma is not None else median_rbf_gamma(X_source, X_target, seed)
    K = rbf_kernel_matrix(X_source, X_source, gamma_value)
    source_target_kernel = rbf_kernel_matrix(X_source, X_target, gamma_value)
    kappa = float(n_source) / float(n_target) * np.sum(source_target_kernel, axis=1)
    epsilon = (math.sqrt(n_source) - 1.0) / max(math.sqrt(n_source), 1.0)
    beta = solve_kmm_qp(K, kappa, B, epsilon)
    beta = np.where(np.isfinite(beta), beta, 0.0)
    beta = np.clip(beta, 0.0, B)
    return (beta, gamma_value)

def compute_kmm_weights(X_source: np.ndarray, X_target: np.ndarray, B: float, gamma: Optional[float], seed: int) -> Tuple[np.ndarray, float]:
    X_source = ensure_2d_finite(X_source, 'KMM source')
    X_target = ensure_2d_finite(X_target, 'KMM target')
    target_indices = deterministic_indices(len(X_target), KMM_MAX_TARGET_INSTANCES, seed + 31)
    target_for_kmm = X_target[target_indices]
    if KMM_MAX_QP_INSTANCES is None or len(X_source) <= KMM_MAX_QP_INSTANCES:
        return compute_kmm_weights_exact(X_source, target_for_kmm, B, gamma, seed)
    source_indices = deterministic_indices(len(X_source), KMM_MAX_QP_INSTANCES, seed + 17)
    source_sample = X_source[source_indices]
    sampled_weights, gamma_value = compute_kmm_weights_exact(source_sample, target_for_kmm, B, gamma, seed)
    nearest = NearestNeighbors(n_neighbors=1, algorithm='auto')
    nearest.fit(source_sample)
    local_indices = nearest.kneighbors(X_source, return_distance=False).ravel()
    full_weights = sampled_weights[local_indices]
    return (np.clip(full_weights, 0.0, B), gamma_value)

@dataclass
class BootstrapCandidate:
    bootstrap_id: int
    indices: np.ndarray
    weights: np.ndarray
    mean_weight: float
    gamma: float

def draw_bootstrap_indices(y: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    for _ in range(50):
        indices = rng.choice(len(y), size=size, replace=True).astype(int)
        if len(np.unique(y[indices])) >= 2:
            return indices
    raise ValueError('Unable to generate a two-class bootstrap sample.')

def kmm_bagging_predict(X_source: np.ndarray, y_source: np.ndarray, X_target: np.ndarray, seed: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    X_source = ensure_2d_finite(X_source, 'KMMBagging source')
    X_target = ensure_2d_finite(X_target, 'KMMBagging target')
    y_source = np.asarray(y_source, dtype=int)
    if len(X_source) != len(y_source):
        raise ValueError('KMMBagging source feature and label lengths differ.')
    if len(np.unique(y_source)) < 2:
        raise ValueError('KMMBagging requires both source classes.')
    rng = np.random.default_rng(seed)
    bootstrap_size = max(2, int(round(BOOTSTRAP_SIZE_FACTOR * len(y_source))))
    candidates: List[BootstrapCandidate] = []
    for bootstrap_id in range(N_BOOTSTRAPS):
        indices = draw_bootstrap_indices(y_source, bootstrap_size, rng)
        X_bootstrap = X_source[indices]
        weights, gamma_value = compute_kmm_weights(X_bootstrap, X_target, B=KMM_B, gamma=KMM_GAMMA, seed=seed + bootstrap_id * 1009)
        candidates.append(BootstrapCandidate(bootstrap_id=bootstrap_id, indices=indices, weights=weights, mean_weight=float(np.mean(weights)), gamma=float(gamma_value)))
    candidates.sort(key=lambda candidate: (-candidate.mean_weight, candidate.bootstrap_id))
    selected = candidates[:min(N_SELECTED_BOOTSTRAPS, len(candidates))]
    if not selected:
        raise ValueError('No KMM bootstraps were selected.')
    hard_votes: List[np.ndarray] = []
    fitted_ids: List[int] = []
    selected_means: List[float] = []
    selected_gammas: List[float] = []
    for candidate in selected:
        X_bootstrap = X_source[candidate.indices]
        y_bootstrap = y_source[candidate.indices]
        if len(np.unique(y_bootstrap)) < 2:
            continue
        classifier = GaussianNB()
        classifier.fit(X_bootstrap, y_bootstrap, sample_weight=candidate.weights)
        hard_votes.append(classifier.predict(X_target).astype(int))
        fitted_ids.append(candidate.bootstrap_id)
        selected_means.append(candidate.mean_weight)
        selected_gammas.append(candidate.gamma)
    if not hard_votes:
        raise ValueError('No selected KMM bootstrap produced a valid Naive Bayes model.')
    vote_matrix = np.vstack(hard_votes)
    probabilities = np.mean(vote_matrix, axis=0).astype(float)
    info = {'n_bootstraps_generated': len(candidates), 'n_bootstraps_selected': len(selected), 'n_models_fitted': len(hard_votes), 'selected_bootstrap_ids': '|'.join(map(str, fitted_ids)), 'selected_mean_weights': '|'.join((f'{value:.12g}' for value in selected_means)), 'selected_gammas': '|'.join((f'{value:.12g}' for value in selected_gammas)), 'mean_selected_bootstrap_weight': float(np.mean(selected_means)), 'bootstrap_size': bootstrap_size}
    return (probabilities, info)

def predict(source_data, X_target, seed=BASE_SEED):
    source_X = {name: np.asarray(X, dtype=float) for name, (X, y) in source_data.items()}
    source_y = {name: np.asarray(y, dtype=int) for name, (X, y) in source_data.items()}
    source_X, X_target, _, _ = project_balanced_standardize(source_X, np.asarray(X_target, dtype=float))
    fold = PreparedFold(list(source_X), source_X, source_y, X_target)
    X_adapted, y_adapted, perrot_infos = adapt_all_sources_perrot(fold, seed)
    X_resampled, y_resampled, resampling_info = ncl_spy_resample(X_adapted, y_adapted)
    probabilities, bagging_info = kmm_bagging_predict(X_resampled, y_resampled, X_target, seed + 700001)
    return (probabilities, perrot_infos, resampling_info, bagging_info)

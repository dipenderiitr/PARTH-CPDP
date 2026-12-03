from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import NearestNeighbors
N_CATEGORIES = 20
K_NEIGHBORS_PER_CLASS = 10
TARGET_TEST_FRACTION = 0.2
N_REPEATS = 10
BASE_SEED = 42

@dataclass
class PreparedProject:
    name: str
    X: np.ndarray
    y: np.ndarray
    effort: Optional[np.ndarray]

def log_filter(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    X = np.where(np.isfinite(X), X, 0.0)
    X = np.clip(X, a_min=0.0, a_max=None)
    transformed = np.log1p(X)
    return np.where(np.isfinite(transformed), transformed, 0.0)

def _split_group_by_median(values: np.ndarray, indices: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if len(indices) < 2:
        return None
    group_values = values[indices]
    unique_values = np.unique(group_values)
    if len(unique_values) < 2:
        return None
    median_value = float(np.median(group_values))
    lower_mask = group_values <= median_value
    upper_mask = group_values > median_value
    if not np.any(lower_mask) or not np.any(upper_mask):
        middle = len(unique_values) // 2
        left_value = unique_values[max(middle - 1, 0)]
        right_value = unique_values[min(middle, len(unique_values) - 1)]
        if left_value == right_value:
            return None
        threshold = (float(left_value) + float(right_value)) / 2.0
        lower_mask = group_values <= threshold
        upper_mask = group_values > threshold
    lower_indices = indices[lower_mask]
    upper_indices = indices[upper_mask]
    if len(lower_indices) == 0 or len(upper_indices) == 0:
        return None
    return (lower_indices, upper_indices)

def recursive_median_categories_1d(values: np.ndarray, n_categories: int=20) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0:
        return np.array([], dtype=np.int16)
    groups: List[np.ndarray] = [np.arange(n, dtype=int)]
    while len(groups) < n_categories:
        best_group_position = None
        best_group_size = -1
        best_split = None
        for group_position, indices in enumerate(groups):
            split = _split_group_by_median(values, indices)
            if split is None:
                continue
            if len(indices) > best_group_size:
                best_group_size = len(indices)
                best_group_position = group_position
                best_split = split
        if best_group_position is None or best_split is None:
            break
        lower_indices, upper_indices = best_split
        groups = groups[:best_group_position] + [lower_indices, upper_indices] + groups[best_group_position + 1:]
    groups = sorted(groups, key=lambda indices: (float(np.min(values[indices])), float(np.max(values[indices]))))
    labels = np.zeros(n, dtype=np.int16)
    for category, indices in enumerate(groups):
        labels[indices] = category
    return labels

def recursive_median_transform(X: np.ndarray, n_categories: int=20) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError('X must be a 2D matrix.')
    output = np.zeros(X.shape, dtype=np.int16)
    for feature_index in range(X.shape[1]):
        output[:, feature_index] = recursive_median_categories_1d(X[:, feature_index], n_categories=n_categories)
    return output

def sample_target_test_indices(y: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    y = np.asarray(y, dtype=int)
    rng = np.random.default_rng(seed)
    selected: List[int] = []
    for class_value in sorted(np.unique(y).tolist()):
        class_indices = np.where(y == class_value)[0]
        if len(class_indices) == 0:
            continue
        n_select = max(1, int(round(fraction * len(class_indices))))
        n_select = min(n_select, len(class_indices))
        chosen = rng.choice(class_indices, size=n_select, replace=False)
        selected.extend(chosen.tolist())
    if not selected:
        return np.array([], dtype=int)
    return np.asarray(sorted(selected), dtype=int)

def build_filtered_training_indices(X_target_categorical: np.ndarray, X_source_categorical: np.ndarray, y_source: np.ndarray, k: int=10) -> np.ndarray:
    X_target_categorical = np.asarray(X_target_categorical)
    X_source_categorical = np.asarray(X_source_categorical)
    y_source = np.asarray(y_source, dtype=int)
    selected_indices: List[np.ndarray] = []
    for class_value in [0, 1]:
        class_indices = np.where(y_source == class_value)[0]
        if len(class_indices) == 0:
            continue
        k_effective = min(k, len(class_indices))
        nearest_neighbors = NearestNeighbors(n_neighbors=k_effective, algorithm='brute', metric='hamming', n_jobs=-1)
        nearest_neighbors.fit(X_source_categorical[class_indices])
        local_neighbor_indices = nearest_neighbors.kneighbors(X_target_categorical, return_distance=False)
        global_neighbor_indices = class_indices[local_neighbor_indices.ravel()]
        selected_indices.append(global_neighbor_indices)
    if not selected_indices:
        return np.array([], dtype=int)
    return np.unique(np.concatenate(selected_indices)).astype(int)

def build_multi_source_tds(source_names: List[str], prepared_projects: Dict[str, PreparedProject]) -> Tuple[np.ndarray, np.ndarray]:
    X_source = np.vstack([prepared_projects[name].X for name in source_names])
    y_source = np.concatenate([prepared_projects[name].y for name in source_names])
    source_frame = pd.DataFrame(X_source)
    source_frame['__defect__'] = y_source
    source_frame = source_frame.drop_duplicates(keep='first').reset_index(drop=True)
    X_unique = source_frame.drop(columns=['__defect__']).to_numpy(dtype=float)
    y_unique = source_frame['__defect__'].to_numpy(dtype=int)
    return (X_unique, y_unique)

def predict(source_data, X_target, y_target=None, seed=BASE_SEED):
    prepared = {name: PreparedProject(name, np.asarray(X), np.asarray(y), None) for name, (X, y) in source_data.items()}
    X_source_raw, y_source = build_multi_source_tds(list(prepared), prepared)
    if len(np.unique(y_source)) < 2:
        raise ValueError('Multi-source TDS must contain both classes')
    X_target = np.asarray(X_target)
    indices = np.arange(len(X_target)) if y_target is None else sample_target_test_indices(np.asarray(y_target), fraction=TARGET_TEST_FRACTION, seed=seed)
    if len(indices) == 0:
        raise ValueError('Target test sampling returned no instances')
    if y_target is not None and len(np.unique(np.asarray(y_target)[indices])) < 2:
        raise ValueError('Target test sample does not contain both classes')
    X_source_log = log_filter(X_source_raw)
    X_target_log = log_filter(X_target[indices])
    X_source_categorical = recursive_median_transform(X_source_log, n_categories=N_CATEGORIES)
    X_target_categorical = recursive_median_transform(X_target_log, n_categories=N_CATEGORIES)
    selected = build_filtered_training_indices(X_target_categorical, X_source_categorical, y_source, k=K_NEIGHBORS_PER_CLASS)
    if len(selected) == 0 or len(np.unique(y_source[selected])) < 2:
        raise ValueError('Filtered TDS must contain both classes')
    classifier = GaussianNB().fit(X_source_log[selected], y_source[selected])
    return (classifier.predict_proba(X_target_log)[:, 1], indices)

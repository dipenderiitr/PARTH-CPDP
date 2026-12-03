from __future__ import annotations
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
N_SOURCES = 5
VERBOSE = False

def get_features(df: pd.DataFrame, global_numeric_features: List[str]) -> pd.DataFrame:
    return df.reindex(columns=global_numeric_features, fill_value=0.0).apply(pd.to_numeric, errors='coerce').fillna(0.0)

def get_meta_features(df: pd.DataFrame, global_numeric_features: List[str]) -> np.ndarray:
    numeric_df = get_features(df, global_numeric_features)
    means = numeric_df.mean().to_numpy(dtype=float)
    standard_deviations = numeric_df.std().fillna(0.0).to_numpy(dtype=float)
    return np.concatenate([means, standard_deviations])

def compute_similarity(meta_target: np.ndarray, meta_source: np.ndarray) -> float:
    distance = np.linalg.norm(meta_target - meta_source)
    return float(1.0 / (1.0 + distance))

def make_applicability_classifiers(seed: int) -> List[Any]:
    return [LogisticRegression(max_iter=1000, random_state=seed), RandomForestClassifier(random_state=seed), KNeighborsClassifier(), GaussianNB(), SVC(probability=True, random_state=seed), MLPClassifier(hidden_layer_sizes=(64,), max_iter=1000, random_state=seed)]

def make_final_classifiers(seed: int) -> Dict[str, Any]:
    return {'LR': LogisticRegression(max_iter=1000, random_state=seed), 'RF': RandomForestClassifier(random_state=seed), 'KNN': KNeighborsClassifier(), 'NB': GaussianNB(), 'SVM': SVC(probability=True, random_state=seed), 'DNN': MLPClassifier(max_iter=1000, random_state=seed)}

def compute_one_applicability(projects: Dict[str, pd.DataFrame], source: str, target: str, global_numeric_features: List[str], seed: int) -> float:
    source_df = projects[source]
    target_df = projects[target]
    X_source = get_features(source_df, global_numeric_features)
    y_source = source_df['bug'].astype(int).to_numpy()
    X_target = get_features(target_df, global_numeric_features)
    y_target = target_df['bug'].astype(int).to_numpy()
    try:
        scaler = StandardScaler()
        X_source_scaled = scaler.fit_transform(X_source)
        X_target_scaled = scaler.transform(X_target)
    except Exception as exc:
        if VERBOSE:
            print(f'[Applicability scaling error] {source} -> {target}: {exc}')
        return 0.0
    scores: List[float] = []
    for classifier in make_applicability_classifiers(seed):
        try:
            model = clone(classifier)
            model.fit(X_source_scaled, y_source)
            prediction = model.predict(X_target_scaled)
            score = f1_score(y_target, prediction, zero_division=0)
        except Exception as exc:
            if VERBOSE:
                print(f'[Applicability classifier error] {source} -> {target}, {classifier.__class__.__name__}: {exc}')
            score = 0.0
        scores.append(float(score))
    return float(np.mean(scores)) if scores else 0.0

class ApplicabilityCache:

    def __init__(self, projects: Dict[str, pd.DataFrame], global_numeric_features: List[str], seed: int) -> None:
        self.projects = projects
        self.global_numeric_features = global_numeric_features
        self.seed = seed
        self.values: Dict[Tuple[str, str], float] = {}

    def get(self, source: str, target: str) -> float:
        if source == target:
            return 0.0
        key = (source, target)
        if key not in self.values:
            value = compute_one_applicability(projects=self.projects, source=source, target=target, global_numeric_features=self.global_numeric_features, seed=self.seed)
            self.values[key] = value
            if VERBOSE:
                print(f'[Applicability seed={self.seed}] {source} -> {target} = {value:.4f}')
        return self.values[key]

def get_recommended_scores(similarity_scores: Dict[str, float], applicability_cache: ApplicabilityCache, historical_projects: List[str]) -> Dict[str, float]:
    recommendation_scores: Dict[str, float] = {}
    for candidate_source in historical_projects:
        score = 0.0
        for historical_target in historical_projects:
            if candidate_source == historical_target:
                continue
            score += similarity_scores.get(historical_target, 0.0) * applicability_cache.get(candidate_source, historical_target)
        recommendation_scores[candidate_source] = float(score)
    return recommendation_scores

def safe_predict_proba(model: Any, X: np.ndarray) -> np.ndarray:
    try:
        classes = list(model.classes_)
        probabilities = model.predict_proba(X)
        if 1 in classes:
            return probabilities[:, classes.index(1)]
        return np.full(X.shape[0], float(classes[0] == 1))
    except Exception:
        try:
            return model.predict(X).astype(float)
        except Exception:
            return np.full(X.shape[0], 0.5)

def predict(source_projects, target_features, n_sources=N_SOURCES, seed=0):
    if not source_projects:
        raise ValueError('At least one source project is required')
    features = sorted(set(target_features.columns).union(*(set(df.columns) - {'bug'} for df in source_projects.values())))
    features = [f for f in features if f != 'bug']
    names = list(source_projects)
    target_meta = get_meta_features(target_features, features)
    similarities = {name: compute_similarity(target_meta, get_meta_features(source_projects[name], features)) for name in names}
    cache = ApplicabilityCache(source_projects, features, seed)
    scores = get_recommended_scores(similarities, cache, names)
    selected = sorted(scores, key=lambda name: (-scores[name], name))[:min(max(1, int(n_sources)), len(names))]
    train = pd.concat([source_projects[name] for name in selected], ignore_index=True)
    X_train = get_features(train, features)
    y_train = train['bug'].astype(int).to_numpy()
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_target = scaler.transform(get_features(target_features, features))
    probabilities = {}
    for name, classifier in make_final_classifiers(seed).items():
        model = clone(classifier).fit(X_train, y_train)
        probabilities[name] = safe_predict_proba(model, X_target)
    return (probabilities, selected, scores)

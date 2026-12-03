from __future__ import annotations
import math
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.utils import resample
try:
    from imblearn.over_sampling import SMOTE
    _HAS_IMBLEARN = True
except Exception:
    SMOTE = None
    _HAS_IMBLEARN = False
SEED = 42
LAMBDA = 0.5
SMOTE_K = 5
N_BINS = 10
BINNING_STRATEGY = 'quantile'

def normalize_datasets(dfs: Dict[str, pd.DataFrame], features: List[str]) -> None:
    eps = 1e-10
    gmin = {f: min((df[f].min() for df in dfs.values())) for f in features}
    gmax = {f: max((df[f].max() for df in dfs.values())) for f in features}
    for df in dfs.values():
        for f in features:
            df[f] = (df[f] - gmin[f]) / (gmax[f] - gmin[f] + eps)

def discretize_datasets(dfs: Dict[str, pd.DataFrame], features: List[str], n_bins: int=10, strategy: str='quantile') -> KBinsDiscretizer:
    all_vals = np.vstack([df[features].values for df in dfs.values()])
    est = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy=strategy)
    est.fit(all_vals)
    for df in dfs.values():
        df[features] = est.transform(df[features]).astype(int)
    return est

def balance_fn(X: np.ndarray, y: np.ndarray, k: int=5, seed: int=42) -> Tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        return (X.copy(), y.copy())
    minority_count = int(np.min(counts))
    if _HAS_IMBLEARN and minority_count >= 2:
        k_eff = min(k, minority_count - 1)
        try:
            return SMOTE(k_neighbors=k_eff, random_state=seed).fit_resample(X, y)
        except Exception:
            pass
    dfb = pd.DataFrame(X.copy())
    dfb['__lbl__'] = y
    value_counts = dfb['__lbl__'].value_counts()
    majority_label = value_counts.idxmax()
    minority_label = value_counts.idxmin()
    majority = dfb[dfb['__lbl__'] == majority_label]
    minority = dfb[dfb['__lbl__'] == minority_label]
    if minority.empty:
        return (X.copy(), y.copy())
    minority_up = resample(minority, replace=True, n_samples=len(majority), random_state=seed)
    balanced = pd.concat([majority, minority_up], ignore_index=True)
    return (balanced.drop(columns='__lbl__').values, balanced['__lbl__'].values)

def compute_transfer_weight(src: pd.DataFrame, tgt_feats: pd.DataFrame, lam: float=0.5, n_bins: int=10) -> float:
    Xs = src.drop(columns='bugs').values
    ys = src['bugs'].values
    Xt = tgt_feats.values
    mi = mutual_info_classif(Xs, ys, discrete_features=True, random_state=SEED)
    norm_mi = mi / (mi.sum() + 1e-10)
    eps = 1e-10
    kl = []
    for j in range(Xs.shape[1]):
        P = np.array([np.mean(Xs[:, j] == value) for value in range(n_bins)]) + eps
        Q = np.array([np.mean(Xt[:, j] == value) for value in range(n_bins)]) + eps
        kl.append(np.sum(P * np.log(P / Q)))
    kl = np.asarray(kl, dtype=float)
    norm_kl = kl / (np.sum(kl) + 1e-10)
    D = lam * norm_mi - (1.0 - lam) * norm_kl
    return float(np.sum(1.0 / (1.0 + np.exp(-D))))

def feature_weighted_posterior(src: pd.DataFrame, tgt_feats: pd.DataFrame, lam: float=0.5, k: int=5, seed: int=42) -> np.ndarray:
    Xs = src.drop(columns='bugs').values
    ys = src['bugs'].values
    Xt = tgt_feats.values
    Xb, yb = balance_fn(Xs, ys, k=k, seed=seed)
    mi = mutual_info_classif(Xb, yb, discrete_features=True, random_state=seed)
    theta = mi / (mi.sum() + 1e-10)
    tmin = Xt.min(axis=0)
    tmax = Xt.max(axis=0)
    s_fw = np.array([np.sum(((tmin <= x) & (x <= tmax)).astype(float) * theta) for x in Xb])
    denom = (theta.sum() - s_fw + 1.0) ** 2
    w_fw = s_fw / (denom + 1e-10)
    wsum = w_fw.sum() + 1e-10
    P0 = (w_fw[yb == 0].sum() + 1.0) / (wsum + 2.0)
    P1 = (w_fw[yb == 1].sum() + 1.0) / (wsum + 2.0)
    d = Xb.shape[1]
    cond = []
    for m in range(d):
        vals = np.unique(Xb[:, m])
        mp = {}
        for c in (0, 1):
            mask = yb == c
            total = w_fw[mask].sum() + len(vals)
            mp[c] = {value: (w_fw[mask & (Xb[:, m] == value)].sum() + 1.0) / (total + 1e-10) for value in vals}
        cond.append(mp)
    post = []
    logP0 = math.log(P0 + 1e-10)
    logP1 = math.log(P1 + 1e-10)
    for x in Xt:
        lp0 = logP0 + sum((math.exp(theta[m]) * math.log(cond[m][0].get(x[m], 1e-10)) for m in range(d)))
        lp1 = logP1 + sum((math.exp(theta[m]) * math.log(cond[m][1].get(x[m], 1e-10)) for m in range(d)))
        M = max(lp0, lp1)
        p0u = math.exp(lp0 - M)
        p1u = math.exp(lp1 - M)
        post.append(p1u / (p0u + p1u + 1e-15))
    return np.asarray(post, dtype=float)

def master_predict(sources: List[pd.DataFrame], target_df: pd.DataFrame, lam: float=0.5, k: int=5, n_bins: int=10, seed: int=42) -> np.ndarray:
    if not sources:
        return np.full(len(target_df), 0.5, dtype=float)
    tgt_feats = target_df.drop(columns='bugs', errors='ignore')
    ws = np.array([compute_transfer_weight(source, tgt_feats, lam, n_bins) for source in sources], dtype=float)
    ps = np.vstack([feature_weighted_posterior(source, tgt_feats, lam, k, seed + i) for i, source in enumerate(sources)])
    wsum = float(np.sum(ws))
    if not np.isfinite(wsum) or wsum <= 1e-12:
        wn = np.full(len(sources), 1.0 / len(sources), dtype=float)
    else:
        wn = ws / wsum
    return np.asarray(wn.dot(ps), dtype=float)

def predict(sources, target_features, lam=LAMBDA, k=SMOTE_K, n_bins=N_BINS, seed=SEED):
    target = target_features.drop(columns='bugs', errors='ignore').copy()
    features = list(target.columns)
    projects = {i: frame[features + ['bugs']].copy() for i, frame in enumerate(sources)}
    projects[-1] = target
    normalize_datasets(projects, features)
    discretize_datasets(projects, features, n_bins=n_bins, strategy=BINNING_STRATEGY)
    return master_predict([projects[i] for i in range(len(sources))], projects[-1], lam=lam, k=k, n_bins=n_bins, seed=seed)

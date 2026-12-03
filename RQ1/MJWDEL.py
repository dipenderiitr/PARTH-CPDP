from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, kron, vstack
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.utils import resample
try:
    from imblearn.over_sampling import SMOTE
    _HAS_IMBLEARN = True
except Exception:
    SMOTE = None
    _HAS_IMBLEARN = False
try:
    import ot
    _HAS_POT = True
except ImportError:
    ot = None
    _HAS_POT = False
SEED = 42
LAMBDA = 0.5
SMOTE_K = 5
N_BINS = 10
BINNING_STRATEGY = 'quantile'
TCA_DIM = 30
TCA_REG = 1.0
LR_C = 1.0
LR_MAX_ITER = 1000
OT_MAX_ITER = 1000000
SCIPY_OT_MAX_VARIABLES = 250000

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

def _row_l2_normalize(X: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(norm > 0.0, norm, 1.0)

def tca_transform(Xs: np.ndarray, Xt: np.ndarray, dim: int=TCA_DIM, reg: float=TCA_REG) -> Tuple[np.ndarray, np.ndarray]:
    Xs = np.asarray(Xs, dtype=np.float64)
    Xt = np.asarray(Xt, dtype=np.float64)
    if Xs.ndim != 2 or Xt.ndim != 2 or Xs.shape[1] != Xt.shape[1]:
        raise ValueError('TCA requires matching two-dimensional feature spaces')
    ns, nt = (len(Xs), len(Xt))
    if ns == 0 or nt == 0 or dim < 1 or (reg <= 0):
        raise ValueError('TCA requires nonempty domains, positive dim and reg')
    X = _row_l2_normalize(np.vstack((Xs, Xt)))
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    tol = np.finfo(float).eps * max(X.shape) * (s[0] if len(s) else 0.0)
    keep = s > tol
    if not np.any(keep):
        Z = np.zeros((ns + nt, 1), dtype=float)
        return (Z[:ns], Z[ns:])
    F = U[:, keep] * s[keep] ** 2
    e = np.r_[np.full(ns, 1.0 / ns), np.full(nt, -1.0 / nt)]
    e /= np.linalg.norm(e)
    a = F.T @ e
    A = np.outer(a, a) + reg * np.eye(F.shape[1])
    Fc = F - F.mean(axis=0, keepdims=True)
    B = Fc.T @ Fc
    eigvals, eigvecs = eigh(B, A, check_finite=True)
    tol_eig = np.finfo(float).eps * max(B.shape) * max(0.0, float(eigvals[-1]))
    indices = np.flatnonzero(eigvals > tol_eig)[::-1][:dim]
    if len(indices) == 0:
        Z = np.zeros((ns + nt, 1), dtype=float)
    else:
        Z = _row_l2_normalize(F @ eigvecs[:, indices])
    return (Z[:ns], Z[ns:])

def _empirical_support(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    support, counts = np.unique(X, axis=0, return_counts=True)
    return (support, counts.astype(float) / len(X))

def wasserstein_cost(Xs: np.ndarray, Xt: np.ndarray) -> float:
    if len(Xs) == 0 or len(Xt) == 0:
        raise ValueError('Wasserstein distance requires nonempty domains')
    S, a = _empirical_support(np.asarray(Xs, dtype=float))
    T, b = _empirical_support(np.asarray(Xt, dtype=float))
    n, m = (len(S), len(T))
    if not _HAS_POT and n * m > SCIPY_OT_MAX_VARIABLES:
        raise RuntimeError('Exact OT problem too large for SciPy fallback; install POT (pip install POT)')
    C = cdist(S, T, metric='sqeuclidean')
    if n == 1:
        return float(C[0] @ b)
    if m == 1:
        return float(a @ C[:, 0])
    if _HAS_POT:
        value, info = ot.emd2(a, b, C, numItermax=OT_MAX_ITER, numThreads=1, log=True)
        if info.get('warning') is not None:
            raise RuntimeError(f"POT exact OT did not converge: {info['warning']}")
    else:
        ones_m = csr_matrix(np.ones((1, m)))
        ones_n = csr_matrix(np.ones((1, n)))
        R = kron(eye(n, format='csr'), ones_m, format='csr')
        Q = kron(ones_n, eye(m, format='csr'), format='csr')
        Aeq = vstack((R, Q[:-1]), format='csr')
        sol = linprog(C.ravel(), A_eq=Aeq, b_eq=np.r_[a, b[:-1]], bounds=(0.0, None), method='highs')
        if not sol.success:
            raise RuntimeError(f'Exact OT LP failed: {sol.message}')
        value = sol.fun
    if not np.isfinite(value) or value < -1e-08:
        raise RuntimeError(f'Invalid OT objective: {value}')
    return max(0.0, float(value))

def joint_wasserstein_distance(Zs: np.ndarray, ys: np.ndarray, Zt: np.ndarray, pseudo_y: np.ndarray, lam: float=LAMBDA) -> Tuple[float, float, float]:
    if not 0.0 <= lam <= 1.0:
        raise ValueError('lambda must lie in [0, 1]')
    rho = wasserstein_cost(Zs, Zt)
    conditional = []
    for c in (0, 1):
        S = Zs[ys == c]
        T = Zt[pseudo_y == c]
        if len(S) == 0 or len(T) == 0:
            print(f'    [OT] Class {c} absent; using marginal cost for that class')
            conditional.append(rho)
        else:
            conditional.append(wasserstein_cost(S, T))
    eta = float(np.mean(conditional))
    return (rho, eta, float(lam * rho + (1.0 - lam) * eta))

def mjwdel_predict(sources: List[pd.DataFrame], target_df: pd.DataFrame, lam: float=LAMBDA, k: int=SMOTE_K, seed: int=SEED) -> np.ndarray:
    if not sources:
        raise ValueError('MJWDEL requires at least one source project')
    features = [c for c in target_df.columns if c != 'bugs']
    Xt = target_df[features].to_numpy(dtype=float)
    probs, distances = ([], [])
    for i, source in enumerate(sources):
        Xs = source[features].to_numpy(dtype=float)
        ys = source['bugs'].to_numpy(dtype=int)
        classes, counts = np.unique(ys, return_counts=True)
        if not np.array_equal(classes, [0, 1]):
            raise ValueError('Source must contain both binary classes after shared preprocessing')
        Zs, Zt = tca_transform(Xs, Xt, dim=TCA_DIM, reg=TCA_REG)
        if counts[0] == counts[1]:
            Xb, yb = (Zs.copy(), ys.copy())
        else:
            Xb, yb = balance_fn(Zs, ys, k=k, seed=seed + i)
        clf = LogisticRegression(C=LR_C, solver='lbfgs', penalty='l2', max_iter=LR_MAX_ITER, random_state=seed + i)
        clf.fit(Xb, yb)
        if np.any(clf.n_iter_ >= LR_MAX_ITER):
            print(f'    [WARNING] LR reached maximum iterations for source {i + 1}')
        p = clf.predict_proba(Zt)[:, int(np.flatnonzero(clf.classes_ == 1)[0])]
        pseudo_y = (p >= 0.5).astype(int)
        rho, eta, jwd = joint_wasserstein_distance(Zs, ys, Zt, pseudo_y, lam)
        print(f'    [SOURCE {i + 1}/{len(sources)}] marginal={rho:.6f}, conditional={eta:.6f}, joint={jwd:.6f}')
        probs.append(p)
        distances.append(jwd)
    attention = -np.square(np.asarray(distances, dtype=float))
    weights = np.exp(attention - np.max(attention))
    weights /= weights.sum()
    print('    [ATTENTION WEIGHTS]', np.array2string(weights, precision=6))
    prediction = weights @ np.vstack(probs)
    if not np.all(np.isfinite(prediction)):
        raise RuntimeError('Nonfinite ensemble prediction')
    return np.clip(prediction, 0.0, 1.0)

def predict(sources, target_features, lam=LAMBDA, k=SMOTE_K, seed=SEED):
    target = target_features.drop(columns='bugs', errors='ignore').copy()
    features = list(target.columns)
    projects = {i: frame[features + ['bugs']].copy() for i, frame in enumerate(sources)}
    projects[-1] = target
    normalize_datasets(projects, features)
    discretize_datasets(projects, features, n_bins=N_BINS, strategy=BINNING_STRATEGY)
    return mjwdel_predict([projects[i] for i in range(len(sources))], projects[-1], lam=lam, k=k, seed=seed)

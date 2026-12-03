from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold

LABELS = {'aeem': 'bugs', 'github': 'contains_bug', 'githubpython': 'contains_bug', 'jira': 'RealBug', 'kamei': 'bug', 'promise': 'bug', 'relink': 'isDefective'}
EXTS = {'.csv', '.txt', '.data', '.dat', '.arff', '.xlsx', '.xls'}

def canonical_col(s: str) -> str:
    return re.sub('[^a-z0-9]+', '', str(s).strip().lower())

def candidate_labels_for_dataset(dataset: str) -> List[str]:
    preferred = LABELS.get(dataset, '')
    common = ['bug', 'bugs', 'bug_count', 'bugcount', 'defect', 'defects', 'defective', 'isDefective', 'is_defective', 'contains_bug', 'RealBug', 'fault', 'faults', 'faulty', 'class', 'label', 'target', 'y', 'buggy']
    out: List[str] = []
    if preferred:
        out.append(preferred)
    for c in common:
        if c not in out:
            out.append(c)
    return out

def read_arff_loose(path: Path) -> pd.DataFrame:
    attrs: List[str] = []
    rows: List[str] = []
    in_data = False
    try:
        for line in path.read_text(errors='ignore').splitlines():
            s = line.strip()
            if not s or s.startswith('%'):
                continue
            if s.lower().startswith('@attribute'):
                m = re.match('@attribute\\s+(?:\'([^\']+)\'|\\"([^\\"]+)\\"|([^\\s]+))', s, flags=re.I)
                if m:
                    attrs.append(next((g for g in m.groups() if g is not None)))
            elif s.lower().startswith('@data'):
                in_data = True
            elif in_data and (not s.startswith('%')):
                rows.append(s)
        if attrs and rows:
            from io import StringIO
            df = pd.read_csv(StringIO('\n'.join(rows)), header=None, na_values=['?', 'NA', 'NaN', 'nan', ''])
            if df.shape[1] == len(attrs):
                df.columns = attrs
            df.columns = [str(c).strip() for c in df.columns]
            return df
    except Exception:
        pass
    return pd.DataFrame()

def read_any_table_loose(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {'.xlsx', '.xls'}:
        try:
            df = pd.read_excel(path, na_values=['?', 'NA', 'NaN', 'nan', ''])
            df.columns = [str(c).strip() for c in df.columns]
            return df
        except Exception:
            return pd.DataFrame()
    if suffix == '.arff':
        return read_arff_loose(path)
    best_df = pd.DataFrame()
    for sep in [',', ';', '\t', '\\s+']:
        try:
            df = pd.read_csv(path, sep=sep, engine='python', na_values=['?', 'NA', 'NaN', 'nan', ''])
            df.columns = [str(c).strip() for c in df.columns]
            if best_df.empty or df.shape[1] > best_df.shape[1] or (df.shape[1] == best_df.shape[1] and df.shape[0] > best_df.shape[0]):
                best_df = df
        except Exception:
            pass
    return best_df

def resolve_label_column(df: pd.DataFrame, dataset: str) -> str:
    if df.empty:
        return ''
    cols = list(df.columns)
    exact = {str(c): c for c in cols}
    lower = {str(c).lower().strip(): c for c in cols}
    canon = {canonical_col(c): c for c in cols}
    for cand in candidate_labels_for_dataset(dataset):
        if cand in exact:
            return str(exact[cand])
        lc = cand.lower().strip()
        if lc in lower:
            return str(lower[lc])
        cc = canonical_col(cand)
        if cc in canon:
            return str(canon[cc])
    if dataset in {'unknown', 'promise', 'relink'} and len(cols) > 0:
        last = cols[-1]
        vals = df[last].dropna()
        if len(vals) > 0:
            svals = set(vals.astype(str).str.strip().str.lower().unique().tolist())
            binary_tokens = {'0', '1', '0.0', '1.0', 'true', 'false', 't', 'f', 'yes', 'no', 'y', 'n', 'buggy', 'clean', 'defective', 'nondefective'}
            numeric_vals = pd.to_numeric(vals, errors='coerce')
            numeric_unique = set(numeric_vals.dropna().astype(float).unique().tolist())
            is_binary_string = len(svals) <= 4 and svals.issubset(binary_tokens)
            is_binary_numeric = len(numeric_unique) <= 2 and numeric_unique.issubset({0.0, 1.0})
            if is_binary_string or is_binary_numeric:
                return str(last)
    return ''

def normalize_label(df: pd.DataFrame, label: str) -> Tuple[pd.DataFrame, str]:
    if label not in df.columns:
        lower = {str(c).lower().strip(): c for c in df.columns}
        if label.lower().strip() in lower:
            label = lower[label.lower().strip()]
        else:
            return (pd.DataFrame(), label)
    y = df[label].copy()
    if pd.api.types.is_bool_dtype(y):
        if y.isna().any():
            return (pd.DataFrame(), label)
        out = df.copy()
        out[label] = y.astype(int)
        return (out, label)
    ys = y.astype(str).str.strip().str.lower().str.replace('[\\{\\}\\[\\]\\(\\)\\"\']', '', regex=True).str.replace('\\s+', ' ', regex=True)
    mapping = {'1': 1, '1.0': 1, 'true': 1, 't': 1, 'yes': 1, 'y': 1, 'defective': 1, 'defect': 1, 'buggy': 1, 'bug': 1, 'bugs': 1, 'faulty': 1, 'fault': 1, 'positive': 1, 'pos': 1, 'bad': 1, '0': 0, '0.0': 0, 'false': 0, 'f': 0, 'no': 0, 'n': 0, 'clean': 0, 'nondefective': 0, 'non-defective': 0, 'non defective': 0, 'nonbuggy': 0, 'nonfaulty': 0, 'negative': 0, 'neg': 0, 'good': 0}
    yy = ys.map(mapping)
    missing = yy.isna()
    if missing.any():
        numeric = pd.to_numeric(ys[missing], errors='coerce')
        valid = numeric[numeric.notna()].index
        yy.loc[valid] = (numeric.loc[valid] > 0).astype(int)
    if yy.isna().any():
        return (pd.DataFrame(), label)
    out = df.copy()
    out[label] = yy.astype(int)
    return (out, label)

def is_leakage_or_identifier_column(col: str, label: str) -> bool:
    cc = canonical_col(col)
    lab = canonical_col(label)
    if cc == lab:
        return False
    exact_identifier = {'id', 'moduleid', 'fileid', 'classid', 'name', 'filename', 'filepath', 'path', 'classname', 'package', 'project', 'version', 'revision', 'release', 'file', 'module', 'entity', 'entityname'}
    if cc in exact_identifier:
        return True
    for p in ['bug', 'defect', 'fault', 'fix', 'issue', 'failure', 'failed', 'realbug', 'heubug']:
        if re.search(p, cc):
            return True
    return False

def drop_leakage_columns(df: pd.DataFrame, label: str) -> Tuple[pd.DataFrame, List[str]]:
    dropped: List[str] = []
    for c in list(df.columns):
        if c == label:
            continue
        if is_leakage_or_identifier_column(c, label):
            dropped.append(c)
    if dropped:
        df = df.drop(columns=dropped, errors='ignore')
    return (df, dropped)

def coerce_numeric_features(df: pd.DataFrame, label: str) -> Tuple[pd.DataFrame, List[str]]:
    dropped: List[str] = []
    out = pd.DataFrame(index=df.index)
    for c in df.columns:
        if c == label:
            continue
        s = pd.to_numeric(df[c], errors='coerce')
        non_na_ratio = float(s.notna().mean()) if len(s) else 0.0
        if non_na_ratio >= 0.5:
            out[c] = s
        else:
            dropped.append(c)
    out[label] = df[label].astype(int)
    return (out, dropped)

INVENTORY = {
    'JIRA': {'Activemq-5.0.0': (1884, 15.55), 'Camel-2.10.0': (7914, 2.91), 'Derby-10.2.1.6': (1963, 33.67), 'Groovy-1_5_7': (757, 3.43), 'Hbase-0.94.0': (1059, 20.59), 'Hive-0.10.0': (1560, 11.28), 'Jruby-1.1': (731, 11.90), 'Lucene-2.3.0': (805, 24.35), 'Wicket-1.3.0.a-1': (1672, 6.04)},
    'Kamei': {'Bugzilla': (4620, 36.71), 'Columba': (4455, 30.55), 'Postgres': (20431, 25.06)},
    'AEEEM': {'Equinox': (324, 39.81), 'Jdt': (997, 20.66), 'Lucene': (691, 9.26), 'Mylyn': (1862, 13.16), 'Pde': (1497, 13.96)},
    'PROMISE': {'Ant-1.7': (745, 22.28), 'Camel-1.6': (965, 19.48), 'Jedit-4.3': (492, 2.24), 'Prop-2': (23014, 10.56), 'Velocity-1.6': (229, 34.06), 'Xalan-2.7': (909, 98.80), 'Xerces-1.4': (588, 74.32)}
}
FAMILY_KEYS = {'JIRA': 'jira', 'Kamei': 'kamei', 'AEEEM': 'aeem', 'PROMISE': 'promise'}
EXPECTED_TARGETS = tuple((f, t) for f, projects in INVENTORY.items() for t in projects)


@dataclass
class Project:
    family: str
    name: str
    path: Path
    features: pd.DataFrame
    labels: np.ndarray
    audit: dict


def resolve_family(value):
    s = canonical_col(value)
    if s in ('aeeem', 'aeem'):
        return 'AEEEM'
    return next((f for f in INVENTORY if canonical_col(f) == s), None)


def resolve_project(family, value):
    s = canonical_col(value)
    aliases = {'AEEEM': {'eq': 'Equinox', 'lc': 'Lucene', 'ml': 'Mylyn'}, 'Kamei': {'postgresql': 'Postgres'}}
    return next((t for t in INVENTORY[family] if canonical_col(t) == s), aliases.get(family, {}).get(s))


def dataset_manifest(root, manifest=None):
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'Dataset directory not found: {root}')
    found = {}
    def add(f, t, p):
        key = f, t
        if key in found:
            raise ValueError(f'Ambiguous dataset files for {key}; supply an explicit manifest')
        if not p.is_file():
            raise FileNotFoundError(p)
        found[key] = p
    if manifest is not None:
        df = pd.read_csv(manifest, dtype=str, keep_default_na=False)
        if not {'family', 'project', 'path'}.issubset(df.columns):
            raise ValueError('Manifest must contain family,project,path')
        if 'scenario' in df:
            df = df[df.scenario.str.lower().isin(['', 'primary'])]
        for row in df.to_dict('records'):
            f = resolve_family(row['family'])
            t = resolve_project(f, row['project']) if f else None
            if not t:
                raise ValueError(f'Unexpected manifest project: {row}')
            path = (root / row['path']).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f'Manifest path outside dataset root: {path}')
            add(f, t, path)
    else:
        for path in sorted(root.rglob('*')):
            if not path.is_file() or path.suffix.lower() not in EXTS or path.name.startswith('~$'):
                continue
            candidates = []
            for part in reversed(path.relative_to(root).parts[:-1]):
                f = resolve_family(part)
                if f:
                    candidates = [f]
                    break
            if not candidates:
                candidates = list(INVENTORY)
            matches = [(f, resolve_project(f, path.stem)) for f in candidates]
            matches = [(f, t) for f, t in matches if t]
            if len(matches) == 1:
                add(*matches[0], path)
            elif len(matches) > 1:
                raise ValueError(f'Ambiguous project identity: {path}; supply a manifest')
    missing = set(EXPECTED_TARGETS) - set(found)
    if missing:
        raise ValueError(f'Missing manuscript projects: {sorted(missing)}. Supply a dataset manifest if names differ.')
    return [(f, t, found[f, t]) for f, t in EXPECTED_TARGETS]


def load_project(family, name, path, strict_metadata=True):
    df = read_any_table_loose(path)
    if df.empty or len(df) < 2 or df.columns.duplicated().any():
        raise ValueError(f'Invalid dataset table: {path}')
    label = resolve_label_column(df, FAMILY_KEYS[family])
    if not label:
        raise ValueError(f'Label column not identified: {path}')
    if family == 'JIRA':
        df = df.drop(columns=[c for c in ('HeuBug', 'HeuBugCount', 'RealBugCount') if c in df and c != label])
    df, label = normalize_label(df, label)
    if df.empty:
        raise ValueError(f'Invalid labels in {path}')
    df, leakage = drop_leakage_columns(df, label)
    df, nonnumeric = coerce_numeric_features(df, label)
    y = df.pop(label).to_numpy(dtype=int)
    X = df.replace([np.inf, -np.inf], np.nan)
    if X.shape[1] == 0 or np.unique(y).size != 2:
        raise ValueError(f'No usable features or single-class target: {path}')
    expected_n, expected_rate = INVENTORY[family][name]
    rate = float(100*y.mean())
    match = len(y) == expected_n and abs(rate - expected_rate) <= .015
    if strict_metadata and not match:
        raise ValueError(f'{family}/{name}: observed n={len(y)}, defective={rate:.4f}%; expected n={expected_n}, defective={expected_rate}%. Verify the dataset before running.')
    audit = dict(family=family, target=name, path=str(path), rows=len(y), expected_rows=expected_n, defect_percent=rate, expected_defect_percent=expected_rate, metadata_match=match, label_column=label, candidate_metrics=X.shape[1], removed_identifiers_or_label_related=leakage, removed_nonnumeric=nonnumeric)
    return Project(family, name, path, X, y, audit)


def load_projects(root, manifest=None, strict_metadata=True):
    return [load_project(f, t, p, strict_metadata) for f, t, p in dataset_manifest(root, manifest)]


def prepare_features(sources, target):
    sources = list(sources)
    if not sources or any(s.family != target.family or s.name == target.name for s in sources):
        raise ValueError('Use distinct within-family source projects, excluding the target')
    if len({s.name for s in sources}) != len(sources):
        raise ValueError('Duplicate source project')
    common = set.intersection(*(set(s.features.columns) for s in sources), set(target.features.columns))
    names = [c for c in target.features.columns if c in common]
    if not names:
        raise ValueError('No common metrics')
    arrays = [s.features[names].to_numpy(dtype=float) for s in sources]
    X = target.features[names].to_numpy(dtype=float)
    pooled = np.vstack(arrays)
    keep = ~np.isnan(pooled).all(axis=0)
    names = [c for c, k in zip(names, keep) if k]
    if not names:
        raise ValueError('All common metrics are missing in the sources')
    arrays = [a[:, keep] for a in arrays]
    X = X[:, keep]
    imputer = SimpleImputer(strategy='median').fit(np.vstack(arrays))
    arrays = [imputer.transform(a) for a in arrays]
    X = imputer.transform(X)
    selector = VarianceThreshold(threshold=0).fit(np.vstack(arrays))
    keep = selector.get_support()
    names = [c for c, k in zip(names, keep) if k]
    arrays = [selector.transform(a) for a in arrays]
    X = selector.transform(X)
    return [(a, s.labels.copy()) for a, s in zip(arrays, sources)], X, names


def make_folds(projects, targets=None):
    selected = set(EXPECTED_TARGETS if targets is None else targets)
    folds, rq4_folds, callbacks, audit = [], [], {}, []
    for t in projects:
        key = t.family, t.name
        if key not in selected:
            continue
        ss = sorted((s for s in projects if s.family == t.family and s.name != t.name), key=lambda s: str(s.path))
        arrays, X, names = prepare_features(ss, t)
        def subset(indices, ss=ss, t=t):
            a, x, _ = prepare_features([ss[i] for i in indices], t)
            return a, x
        def full(ss=ss, t=t):
            a, x, _ = prepare_features(ss, t)
            return a, x
        folds.append((*key, arrays, X, t.labels.copy()))
        rq4_folds.append((*folds[-1], [s.name for s in ss], subset))
        callbacks[key] = full
        audit.append(dict(family=t.family, target=t.name, sources=[s.name for s in ss], source_sizes=[len(s.labels) for s in ss], target_size=len(t.labels), final_metrics=names, n_metrics=len(names)))
    if {(f,t) for f,t,*_ in folds} != selected:
        raise ValueError('Missing requested target folds')
    return folds, rq4_folds, callbacks, audit

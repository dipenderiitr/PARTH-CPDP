from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
import pandas as pd
import numpy as np

@dataclass
class ProjectData:
    dataset: str
    df: pd.DataFrame
    feature_names: List[str]

SIZE_METRIC_OVERRIDES = {}

def canonical_col(s: str) -> str:
    return re.sub('[^a-z0-9]+', '', str(s).strip().lower())

LOC_ALIASES = ('loc', 'sloc', 'nloc', 'lines_of_code', 'number_of_lines_of_code', 'ck_oo_numberOfLinesOfCode', 'CountLineCode', 'loc_executable', 'executablelines', 'code_lines', 'total_lines_of_code', 'tloc', 'source_lines_of_code', 'count_line_code', 'number_of_lines', 'lines', 'CountLine', 'size')

ADDED_ALIASES = ('la', 'lines_added', 'added_lines', 'line_added', 'additions', 'added')

DELETED_ALIASES = ('ld', 'lines_deleted', 'deleted_lines', 'line_deleted', 'deletions', 'deleted')

CHANGE_ALIASES = ('churn', 'code_churn', 'changed_lines', 'lines_changed', 'la+ld')

def resolve_size_columns(project: ProjectData) -> Tuple[str, ...]:
    names = {canonical_col(c): c for c in project.feature_names}

    def first(aliases: Sequence[str]) -> Optional[str]:
        return next((names[canonical_col(a)] for a in aliases if canonical_col(a) in names), None)
    override = SIZE_METRIC_OVERRIDES.get(project.dataset)
    if override is not None:
        requested = (override,) if isinstance(override, str) else tuple(override)
        if not requested or any((canonical_col(c) not in names for c in requested)):
            raise ValueError(f'Invalid size metric override: {requested}')
        resolved = tuple((names[canonical_col(c)] for c in requested))
        if len(set(resolved)) != len(resolved):
            raise ValueError('Duplicate size metric override columns')
        return resolved
    preferred = {'aeeem': ('ck_oo_numberOfLinesOfCode',), 'promise': ('loc',), 'jira': ('CountLineCode',), 'relink': ('CountLineCode',)}
    if project.dataset in {'githubpython', 'kamei'}:
        added, deleted = (first(ADDED_ALIASES), first(DELETED_ALIASES))
        if added and deleted:
            return (added, deleted)
        churn = first(CHANGE_ALIASES)
        if churn:
            return (churn,)
    loc = first(preferred.get(project.dataset, ()) + LOC_ALIASES)
    if loc:
        return (loc,)
    if project.dataset == 'github':
        added, deleted = (first(ADDED_ALIASES), first(DELETED_ALIASES))
        if added and deleted:
            return (added, deleted)
        churn = first(CHANGE_ALIASES)
        if churn:
            return (churn,)
    raise ValueError('No supported module-size metric found; configure SIZE_METRIC_OVERRIDES')

def manualdown_raw_size(project: ProjectData, indices: np.ndarray) -> Tuple[np.ndarray, str]:
    columns = resolve_size_columns(project)
    parts = project.df.iloc[indices][list(columns)].to_numpy(dtype=float)
    if not np.all(np.isfinite(parts)) or np.any(parts < 0):
        raise ValueError(f"Invalid size values in {' + '.join(columns)}")
    size = parts.sum(axis=1)
    if not np.all(np.isfinite(size)):
        raise ValueError('Nonfinite total size')
    return (size, ' + '.join(columns))


def manualdown_predict(raw_size: np.ndarray) -> np.ndarray:
    size = np.asarray(raw_size, dtype=float)
    if size.ndim != 1 or size.size == 0:
        raise ValueError('Expected a nonempty one-dimensional size vector')
    if not np.all(np.isfinite(size)) or np.any(size < 0):
        raise ValueError('Size contains missing, nonfinite, or negative values')
    lo, hi = (float(size.min()), float(size.max()))
    if hi == lo:
        return np.full(size.shape, 0.5, dtype=float)
    return (size - lo) / (hi - lo)

def predict(raw_size):
    return manualdown_predict(raw_size)


def predict_from_metrics(target_features, dataset):
    project = ProjectData(dataset, target_features, list(target_features.columns))
    size, _ = manualdown_raw_size(project, np.arange(len(target_features)))
    return manualdown_predict(size)

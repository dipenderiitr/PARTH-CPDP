from dataclasses import dataclass
import numpy as np
from sklearn.metrics import roc_auc_score, matthews_corrcoef, confusion_matrix
from ._core import prepare_geometry, build_relations, predict_retained
from .Confidence_Ranking import RANKINGS, ranking_scores
from .Context_Retention import RETENTION_BUDGETS, select_contexts
from .Reciprocal_Matching import MATCHING_VARIANTS
from .Defect_Prevalence_Analysis import prevalence_diagnostics, summarize_compatibility

METRICS = ("AUC", "MCC", "G-Mean")


@dataclass(frozen=True)
class Variant:
    ranking: str = "confidence"
    retention: float = 1.0
    matching: str = "reciprocal"


def configurations():
    result = {"PARTH": Variant()}
    for ranking in RANKINGS:
        for retention in RETENTION_BUDGETS:
            result[f"{ranking}@{retention:.0%}"] = Variant(ranking, retention)
    result.update({name: Variant(matching=matching) for name, matching in MATCHING_VARIANTS.items()})
    result["low_confidence@50%"] = Variant("low_confidence", 0.5)
    if len(result) != 33:
        raise RuntimeError("Expected 33 named RQ3 configurations")
    return result


def selected_names(names):
    variants = configurations()
    names = list(variants) if names is None else list(names)
    if not names or len(set(names)) != len(names) or any(name not in variants for name in names):
        raise ValueError("Select distinct known RQ3 configurations")
    return names


def _run(source_projects, target_features, seed, config, numerics, names):
    variants = configurations()
    g = prepare_geometry(source_projects, target_features, seed, config, numerics)
    r = build_relations(g)
    relations = {"reciprocal": r}
    cache, results, failures = {}, {}, {}
    for name in names:
        v = variants[name]
        try:
            if v.matching not in relations:
                relations[v.matching] = build_relations(g, v.matching)
            rel = relations[v.matching]
            if v.retention == 1.0:
                selected = np.arange(len(g.sc))
            else:
                scores = ranking_scores(v.ranking, g.plan, g.a, g.b, g.cost, rel.pairs, rel.confidence, seed, g.config.delta)
                selected = select_contexts(scores, v.retention)
            key = (v.matching, tuple(selected))
            if key not in cache:
                cache[key] = predict_retained(g, rel, selected)
            p, diagnostics = cache[key]
            results[name] = (p.copy(), {**diagnostics, "ranking": v.ranking, "retention": v.retention, "matching": v.matching})
        except Exception as exc:
            failures[name] = f"{type(exc).__name__}: {exc}"
    return results, failures, g, r


def run_rq3(source_projects, target_features, seed=0, config=None, numerics="equation", names=None):
    results, failures, _, _ = _run(list(source_projects), target_features, seed, config, numerics, selected_names(names))
    if failures:
        raise RuntimeError(f"RQ3 configuration failures: {failures}")
    return results


def evaluate_predictions(target_labels, probabilities):
    y = np.asarray(target_labels)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
        raise ValueError("Evaluation requires matching binary labels with both classes")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid prediction probabilities")
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"AUC": float(roc_auc_score(y, p)), "MCC": float(matthews_corrcoef(y, pred)), "G-Mean": float(np.sqrt((tp / (tp + fn)) * (tn / (tn + fp))))}


def repeat_rq3(source_projects, target_features, target_labels, seeds=range(30), config=None, numerics="equation", names=None):
    sources = list(source_projects)
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply distinct repetition seeds")
    names = selected_names(names)
    rows, compatibility, pairs, projects, failures = [], [], [], [], []
    for seed in seeds:
        try:
            results, errors, g, r = _run(sources, target_features, seed, config, numerics, names)
        except Exception as exc:
            failures.extend({"seed": seed, "variant": name, "numerical_mode": numerics, "error": f"{type(exc).__name__}: {exc}"} for name in names)
            continue
        failures.extend({"seed": seed, "variant": name, "numerical_mode": numerics, "error": error} for name, error in errors.items())
        for name, (p, diagnostics) in results.items():
            try:
                rows.append({"seed": seed, "variant": name, **evaluate_predictions(target_labels, p), **diagnostics})
            except Exception as exc:
                failures.append({"seed": seed, "variant": name, "numerical_mode": numerics, "error": f"{type(exc).__name__}: {exc}"})
        if any(row["seed"] == seed and row["variant"] == "PARTH" for row in rows):
            try:
                c, q, d = prevalence_diagnostics(g, r, target_labels, seed == 0)
                compatibility.extend({"seed": seed, "numerical_mode": numerics, **row} for row in c)
                pairs.extend({"seed": seed, "numerical_mode": numerics, **row} for row in q)
                projects.extend({"seed": seed, "numerical_mode": numerics, **row} for row in d)
            except Exception as exc:
                failures.append({"seed": seed, "variant": "Post-hoc compatibility", "numerical_mode": numerics, "error": f"{type(exc).__name__}: {exc}"})
    means = []
    for name in names:
        group = [r for r in rows if r["variant"] == name]
        complete = len(group) == len(seeds)
        means.append({"variant": name, "numerical_mode": numerics, "completed_runs": len(group), "planned_runs": len(seeds), "complete": complete, **{m: float(np.mean([r[m] for r in group])) if complete else np.nan for m in METRICS}})
    return {"Run_results": rows, "By_target": means, "Failures": failures, "Label_compatibility": compatibility, "Context_pairs_seed0": pairs, "Project_diagnostics": projects}


def benchmark_rq3(prepared_folds, seeds=range(30), config=None, numerics="equation", names=None):
    seeds = list(seeds)
    names = selected_names(names)
    tables = {key: [] for key in ("Run_results", "By_target", "Failures", "Label_compatibility", "Context_pairs_seed0", "Project_diagnostics")}
    seen = set()
    for family, target, sources, features, labels in prepared_folds:
        key = (family, target)
        if key in seen:
            raise ValueError(f"Duplicate target fold: {key}")
        seen.add(key)
        result = repeat_rq3(sources, features, labels, seeds, config, numerics, names)
        for table, rows in result.items():
            tables[table].extend({"family": family, "target": target, **row} for row in rows)
    if not seen:
        raise ValueError("At least one prepared target fold is required")
    overall = []
    family_rows = []
    families = sorted({family for family, _ in seen})
    for name in names:
        group = [row for row in tables["By_target"] if row["variant"] == name and row["complete"]]
        for family in families:
            subset = [r for r in group if r["family"] == family]
            expected = sum(f == family for f, _ in seen)
            family_rows.append({"family": family, "variant": name, "numerical_mode": numerics, "complete_targets": len(subset), "planned_targets": expected, **{m: float(np.mean([r[m] for r in subset])) if len(subset) == expected else np.nan for m in METRICS}})
        overall.append({"variant": name, "numerical_mode": numerics, "complete_targets": len(group), "planned_targets": len(seen), **{m: float(np.mean([r[m] for r in group])) if len(group) == len(seen) else np.nan for m in METRICS}})
    tables.update(Overall=overall, By_family=family_rows)
    tables.update(summarize_compatibility(tables["Label_compatibility"], seeds))
    lookup = {r["variant"]: r for r in overall}
    if "PARTH" in lookup and "confidence@50%" in lookup:
        full, half = lookup["PARTH"], lookup["confidence@50%"]
        tables["Half_retention_ratios"] = [{"metric": m, "full": full[m], "half": half[m], "percent": 100 * half[m] / full[m] if np.isfinite(full[m]) and full[m] != 0 else np.nan} for m in METRICS]
    if "confidence@50%" in lookup and "low_confidence@50%" in lookup:
        high, low = lookup["confidence@50%"], lookup["low_confidence@50%"]
        tables["High_vs_low"] = [{"metric": m, "high": high[m], "low": low[m], "difference": high[m] - low[m]} for m in METRICS]
    return tables

import numpy as np
from sklearn.metrics import roc_auc_score, matthews_corrcoef, confusion_matrix
from ._core import Variant, fit_variant
from .Ablation_Analysis import ABLATION_VARIANTS
from .Factorial_Weighting import FACTORIAL_VARIANTS, factorial_effects
from .Representation_Analysis import REPRESENTATION_VARIANTS
from .Classifier_Analysis import CLASSIFIER_VARIANTS


def configurations():
    variants = {name: Variant(**settings) for name, settings in ABLATION_VARIANTS.items()}
    for name, flags in FACTORIAL_VARIANTS.items():
        if name not in variants:
            variants[name] = Variant(project_weight=flags[0], class_weight=flags[1], confidence_weight=flags[2])
    variants.update({name: Variant(**settings) for name, settings in REPRESENTATION_VARIANTS.items()})
    variants.update({name: Variant(**settings) for name, settings in CLASSIFIER_VARIANTS.items()})
    if len(variants) != 25 or len(set(variants.values())) != 25:
        raise RuntimeError("Expected exactly 25 unique RQ2 configurations")
    return variants


def run_rq2(source_projects, target_features, seed=0, config=None, numerics="equation", names=None):
    sources = list(source_projects)
    variants = configurations()
    selected = list(variants) if names is None else list(names)
    if len(selected) != len(set(selected)) or any(name not in variants for name in selected):
        raise ValueError("Select distinct known RQ2 configurations")
    return {name: fit_variant(sources, target_features, variants[name], seed, config, numerics) for name in selected}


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


def repeat_rq2(source_projects, target_features, target_labels, seeds=range(30), config=None, numerics="equation", names=None):
    sources = list(source_projects)
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply distinct repetition seeds")
    names = list(configurations()) if names is None else list(names)
    rows = []
    for seed in seeds:
        results = run_rq2(sources, target_features, seed, config, numerics, names)
        for name, (probabilities, diagnostics) in results.items():
            rows.append({"variant": name, "seed": seed, **evaluate_predictions(target_labels, probabilities), **diagnostics})
    means = {name: {metric: float(np.mean([r[metric] for r in rows if r["variant"] == name])) for metric in ("AUC", "MCC", "G-Mean")} for name in names}
    effects = []
    if set(FACTORIAL_VARIANTS).issubset(names):
        for seed in seeds:
            scores = {r["variant"]: [r[m] for m in ("AUC", "MCC", "G-Mean")] for r in rows if r["seed"] == seed and r["variant"] in FACTORIAL_VARIANTS}
            effects.extend({"seed": seed, "contrast": label, **dict(zip(("AUC", "MCC", "G-Mean"), map(float, value)))} for label, value in factorial_effects(scores).items())
    return rows, means, effects


def benchmark_rq2(prepared_folds, seeds=range(30), config=None, numerics="equation", names=None):
    seeds = list(seeds)
    names = list(configurations()) if names is None else list(names)
    run_rows, target_rows, effect_rows = [], [], []
    seen = set()
    for family, target, sources, features, labels in prepared_folds:
        key = (family, target)
        if key in seen:
            raise ValueError(f"Duplicate target fold: {key}")
        seen.add(key)
        rows, means, effects = repeat_rq2(sources, features, labels, seeds, config, numerics, names)
        run_rows.extend({"family": family, "target": target, **r} for r in rows)
        target_rows.extend({"family": family, "target": target, "variant": name, **values} for name, values in means.items())
        effect_rows.extend({"family": family, "target": target, **r} for r in effects)
    if not seen:
        raise ValueError("At least one prepared target fold is required")
    metrics = ("AUC", "MCC", "G-Mean")
    overall = {name: {m: float(np.mean([r[m] for r in target_rows if r["variant"] == name])) for m in metrics} for name in names}
    mean_effects = {}
    if effect_rows:
        for label in ("P", "C", "Q", "PC", "PQ", "CQ", "PCQ"):
            mean_effects[label] = {m: float(np.mean([np.mean([r[m] for r in effect_rows if (r["family"], r["target"]) == key and r["contrast"] == label]) for key in sorted(seen)])) for m in metrics}
    return {"run_results": run_rows, "target_results": target_rows, "overall_results": overall, "factorial_run_effects": effect_rows, "factorial_mean_effects": mean_effects}

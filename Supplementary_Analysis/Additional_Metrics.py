import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, matthews_corrcoef, confusion_matrix
from PARTH import PARTH
from ._core import METRICS, seed_list, fold_list, complete_aggregate

ALL_METRICS = (*METRICS, 'AP', 'Precision', 'Recall', 'FPR')


def evaluate_predictions(target_labels, probabilities):
    y = np.asarray(target_labels)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
        raise ValueError('Evaluation requires matching labels with both classes')
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid probabilities')
    yp = (p >= .5).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, yp, labels=[0, 1]).ravel())
    recall = tp / (tp + fn)
    fpr = fp / (fp + tn)
    return {'AUC': float(roc_auc_score(y, p)), 'MCC': float(matthews_corrcoef(y, yp)), 'G-Mean': float(np.sqrt(recall * (1-fpr))), 'AP': float(average_precision_score(y, p)), 'Precision': tp / (tp + fp) if tp + fp else 0., 'Recall': recall, 'FPR': fpr, 'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn, 'threshold': .5}


def analyze_predictions(prediction_runs, expected_targets, seeds=range(30)):
    rows = []
    for family, target, seed, mode, y, p in prediction_runs:
        rows.append({'family': family, 'target': target, 'seed': seed, 'numerical_mode': mode, **evaluate_predictions(y, p)})
    targets, overall = complete_aggregate(rows, expected_targets, seeds, (), ALL_METRICS)
    return {'Run_results': rows, 'By_target': targets, 'Overall': overall}


def benchmark_additional_metrics(prepared_folds, seeds=range(30), config=None, numerics='equation', prediction_sink=None):
    folds, seeds = fold_list(prepared_folds), seed_list(seeds)
    def records():
        for family, target, sources, X, y in folds:
            for seed in seeds:
                model = PARTH(config, seed, numerics)
                p = model.fit_predict(sources, X)
                if prediction_sink is not None:
                    prediction_sink(family, target, seed, numerics, np.asarray(y).copy(), p.copy(), dict(model.transport_diagnostics_))
                yield family, target, seed, numerics, y, p
    return analyze_predictions(records(), [(f,t) for f,t,*_ in folds], seeds)

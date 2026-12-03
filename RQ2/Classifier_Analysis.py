from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from PARTH import make_gradient_boosting

CLASSIFIER_VARIANTS = {
    "PARTH-LR": {"classifier": "LR"},
    "PARTH-RF": {"classifier": "RF"},
    "Pooled-LR": {"classifier": "LR", "representation": "pooled", "project_weight": False, "class_weight": False, "confidence_weight": False},
    "Pooled-RF": {"classifier": "RF", "representation": "pooled", "project_weight": False, "class_weight": False, "confidence_weight": False},
    "Project-Class-Balanced-LR": {"classifier": "LR", "representation": "pooled", "confidence_weight": False},
    "Project-Class-Balanced-RF": {"classifier": "RF", "representation": "pooled", "confidence_weight": False},
}


def classifier_for(name, seed):
    if name == "GB":
        return make_gradient_boosting(seed)
    if name == "RF":
        return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
    if name == "LR":
        return LogisticRegression(max_iter=2000, random_state=seed)
    raise ValueError(name)

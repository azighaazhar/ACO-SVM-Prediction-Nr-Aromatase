"""Optimasi hyperparameter SVM dengan Optuna (Tree-structured Parzen Estimator)."""
from __future__ import annotations

from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC

# Titik awal (warm-start) yang biasanya bagus -> hasil tuning tak pernah < default.
_WARM_START = [
    {"kernel": "rbf", "C": 1.0, "gamma": 0.001},
    {"kernel": "rbf", "C": 10.0, "gamma": 0.01},
    {"kernel": "linear", "C": 1.0},
]


def _suggest_params(trial):
    """Ruang pencarian: 4 kernel, C & gamma log-scale, degree untuk poly."""
    kernel = trial.suggest_categorical("kernel", ["linear", "poly", "rbf", "sigmoid"])
    params = {"kernel": kernel, "C": trial.suggest_float("C", 1e-2, 1e3, log=True)}
    if kernel != "linear":
        params["gamma"] = trial.suggest_float("gamma", 1e-4, 1e1, log=True)
    if kernel == "poly":
        params["degree"] = trial.suggest_int("degree", 2, 3)
    return params


def tune_svm(X, y, cv, scoring="roc_auc", n_trials=60, seed=42, n_jobs=-1):
    """Cari hyperparameter SVM terbaik lintas 4 kernel.

    Deterministik (sampler ber-seed). Returns (model_terlatih, skor_cv_terbaik, params).
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = dict(_suggest_params(trial), class_weight="balanced")
        return cross_val_score(SVC(**params), X, y, cv=cv, scoring=scoring, n_jobs=n_jobs).mean()

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    for point in _WARM_START:
        study.enqueue_trial(point)
    study.optimize(objective, n_trials=n_trials)

    params = dict(study.best_params, class_weight="balanced")
    model = SVC(**params).fit(X, y)
    return model, float(study.best_value), params

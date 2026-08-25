"""Tuning hyperparameter SVM via Optuna (metrik: PR-AUC / Average Precision,
cross_val_score + RepeatedStratifiedKFold)."""
from __future__ import annotations

from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.svm import SVC


def _search_space(trial, kernels):
    kernel = trial.suggest_categorical("kernel", list(kernels))
    params = {"kernel": kernel, "C": trial.suggest_float("C", 1e-2, 1e3, log=True)}
    if kernel != "linear":
        params["gamma"] = trial.suggest_float("gamma", 1e-4, 1e1, log=True)
    if kernel == "poly":
        params["degree"] = trial.suggest_int("degree", 2, 3)
    if kernel == "sigmoid":
        params["coef0"] = trial.suggest_float("coef0", -1.0, 1.0)
    return params


def tune_svm(X, y, cv, kernels=("linear", "poly", "rbf", "sigmoid"),
             n_trials=60, seed=42, n_jobs=-1):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # Repeated CV (5-fold x 3) untuk estimasi AP yang stabil; tetap via cross_val_score.
    rcv = RepeatedStratifiedKFold(n_splits=cv.get_n_splits(), n_repeats=3, random_state=seed)

    def objective(trial):
        est = SVC(**_search_space(trial, kernels), class_weight="balanced", max_iter=50000)
        # PR-AUC (Average Precision), konsisten dengan fitness ACO.
        return float(cross_val_score(est, X, y, cv=rcv, scoring="average_precision", n_jobs=n_jobs).mean())

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = dict(study.best_params, class_weight="balanced")
    return SVC(**best, max_iter=50000).fit(X, y), float(study.best_value), best

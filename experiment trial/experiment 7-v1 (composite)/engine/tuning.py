"""Tuning hyperparameter SVM via Optuna (metrik: composite 0.7*PR + 0.3*ROC,
cross_val_score + RepeatedStratifiedKFold)."""
from __future__ import annotations

from sklearn.svm import SVC

from .evaluation import composite_cv_score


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

    def objective(trial):
        est = SVC(**_search_space(trial, kernels), class_weight="balanced", max_iter=50000)
        # composite (0.7*PR + 0.3*ROC), konsisten dengan fitness ACO.
        return composite_cv_score(est, X, y, cv.get_n_splits(), seed, n_jobs=n_jobs)

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = dict(study.best_params, class_weight="balanced")
    return SVC(**best, max_iter=50000).fit(X, y), float(study.best_value), best

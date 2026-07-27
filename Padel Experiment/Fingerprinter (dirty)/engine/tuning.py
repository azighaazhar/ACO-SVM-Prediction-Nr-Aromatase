"""Tuning hyperparameter SVM dengan Bayesian optimization (Optuna / TPE)."""
from __future__ import annotations

from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC


def bayes_tune_svm(X, y, cv, scoring="roc_auc", n_trials=60, random_state=42, n_jobs=-1):
    """Cari hyperparameter SVM terbaik lintas 4 kernel via Optuna (TPE).

    Deterministik (sampler ber-seed) dan di-warm-start dengan beberapa titik default
    yang biasanya bagus, sehingga hasil tuning tak pernah lebih buruk dari default.

    Returns
    -------
    (estimator_terlatih, skor_cv_terbaik, params_terbaik)
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        kernel = trial.suggest_categorical("kernel", ["linear", "poly", "rbf", "sigmoid"])
        params = {
            "kernel": kernel,
            "C": trial.suggest_float("C", 1e-2, 1e3, log=True),
            "class_weight": "balanced",
        }
        if kernel != "linear":
            params["gamma"] = trial.suggest_float("gamma", 1e-4, 1e1, log=True)
        if kernel == "poly":
            params["degree"] = trial.suggest_int("degree", 2, 3)
        return cross_val_score(SVC(**params), X, y, cv=cv, scoring=scoring, n_jobs=n_jobs).mean()

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state)
    )
    for warm in [
        {"kernel": "rbf", "C": 1.0, "gamma": 0.001},
        {"kernel": "rbf", "C": 10.0, "gamma": 0.01},
        {"kernel": "linear", "C": 1.0},
    ]:
        study.enqueue_trial(warm)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    b = study.best_params
    best = {"kernel": b["kernel"], "C": b["C"], "class_weight": "balanced"}
    if b["kernel"] != "linear":
        best["gamma"] = b["gamma"]
    if b["kernel"] == "poly":
        best["degree"] = b["degree"]
    return SVC(**best).fit(X, y), float(study.best_value), best

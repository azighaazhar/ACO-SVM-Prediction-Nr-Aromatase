"""Tuning hyperparameter SVM via Optuna (TPE), bisa dibatasi ke kernel tertentu."""
from __future__ import annotations

from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC


def _search_space(trial, kernels):
    """Ruang pencarian; `kernels` = daftar kernel yang boleh dicoba."""
    kernel = trial.suggest_categorical("kernel", list(kernels))
    params = {"kernel": kernel, "C": trial.suggest_float("C", 1e-2, 1e3, log=True)}
    if kernel != "linear":
        params["gamma"] = trial.suggest_float("gamma", 1e-4, 1e1, log=True)
    if kernel == "poly":
        params["degree"] = trial.suggest_int("degree", 2, 3)
    if kernel == "sigmoid":
        params["coef0"] = trial.suggest_float("coef0", -1.0, 1.0)
    return params


def tune_svm(X, y, cv, kernels=("linear", "poly", "rbf", "sigmoid"), scoring="roc_auc",
             n_trials=60, seed=42, n_jobs=-1):
    """Cari hyperparameter SVM terbaik dalam kernel yang diizinkan (ber-seed).

    Per variasi kernel, `kernels` diisi satu kernel (mis. ("rbf",)) agar tuning tetap
    dalam keluarga kernel yang sama dengan evaluator ACO. Sigmoid disertakan sebagai
    pembanding; karena tidak PSD hasilnya bisa bervariasi antar-run (justru diamati
    lewat multi-seed).

    Returns (model_terlatih, skor_cv_terbaik, params).
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        est = SVC(**_search_space(trial, kernels), class_weight="balanced", max_iter=50000)
        return cross_val_score(est, X, y, cv=cv, scoring=scoring, n_jobs=n_jobs).mean()

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = dict(study.best_params, class_weight="balanced")
    return SVC(**best, max_iter=50000).fit(X, y), float(study.best_value), best

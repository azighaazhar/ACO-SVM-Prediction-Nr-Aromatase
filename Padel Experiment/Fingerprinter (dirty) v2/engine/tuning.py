"""Bayesian hyperparameter tuning SVM (Optuna/TPE), dievaluasi lewat GroupKFold."""
from __future__ import annotations

from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.svm import SVC

MAX_ITER = 10_000  # batas iterasi SVC -- cegah SVM nyangkut gak konvergen (default sklearn: -1 = tanpa batas)


def bayes_tune_svm(X, y, groups, n_splits=5, scoring="roc_auc", n_trials=60,
                    random_state=42, n_jobs=-1):
    """Cari hyperparameter SVM terbaik (4 kernel) via Optuna TPE, dinilai GroupKFold.

    Beda dari v1: CV internalnya GroupKFold (grup = SMILES), bukan StratifiedKFold —
    supaya skor yang dipakai TPE untuk memilih parameter tidak ke-inflate oleh
    duplikat struktur yang kebetulan tersebar di beberapa fold.

    Semua `SVC` di sini pakai `max_iter=MAX_ITER` (bukan default -1/tanpa batas) --
    ditemukan lewat kejadian nyata: satu kombinasi C/gamma bikin SVC nyangkut
    berjam-jam tanpa konvergen. Trial yang kena batas ini dianggap gagal
    konvergen dan dapat skor apa adanya (biasanya jelek, otomatis dihindari TPE).

    Returns
    -------
    (estimator_terlatih_di_seluruh_X, skor_cv_terbaik, dict_parameter_terbaik)
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cv = GroupKFold(n_splits=n_splits)

    def objective(trial):
        kernel = trial.suggest_categorical("kernel", ["linear", "poly", "rbf", "sigmoid"])
        params = {"kernel": kernel, "C": trial.suggest_float("C", 1e-2, 1e3, log=True),
                  "class_weight": "balanced", "max_iter": MAX_ITER}
        if kernel != "linear":
            params["gamma"] = trial.suggest_float("gamma", 1e-4, 1e1, log=True)
        if kernel == "poly":
            params["degree"] = trial.suggest_int("degree", 2, 3)
        scores = cross_val_score(SVC(**params), X, y, cv=cv, groups=groups,
                                  scoring=scoring, n_jobs=n_jobs)
        return scores.mean()

    study = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=random_state))
    for warm in [{"kernel": "rbf", "C": 1.0, "gamma": 0.001},
                 {"kernel": "rbf", "C": 10.0, "gamma": 0.01},
                 {"kernel": "linear", "C": 1.0}]:
        study.enqueue_trial(warm)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    final_params = {"kernel": best["kernel"], "C": best["C"], "class_weight": "balanced",
                     "max_iter": MAX_ITER}
    if best["kernel"] != "linear":
        final_params["gamma"] = best["gamma"]
    if best["kernel"] == "poly":
        final_params["degree"] = best["degree"]
    est = SVC(**final_params).fit(X, y)
    return est, float(study.best_value), final_params

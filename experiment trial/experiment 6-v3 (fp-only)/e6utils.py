"""Utilitas E6 — representasi hybrid + Bayesian tuning + threshold.

Dipakai bersama oleh notebook 02–05 supaya pembangunan fitur & tuning konsisten.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from sklearn.metrics import precision_recall_curve


def build_hybrid(X_train, X_test, n_fp, vt_threshold):
    """Bangun fitur hybrid: FP -> Variance Threshold; descriptor -> StandardScaler.

    Semua di-fit HANYA di data latih (tanpa bocor). Mengembalikan matriks hybrid
    latih & uji + jumlah kolom FP yang lolos VT.
    """
    Xtr_fp, Xte_fp = X_train[:, :n_fp], X_test[:, :n_fp]
    Xtr_de, Xte_de = X_train[:, n_fp:], X_test[:, n_fp:]

    vt = VarianceThreshold(vt_threshold).fit(Xtr_fp)
    tr_fp, te_fp = vt.transform(Xtr_fp), vt.transform(Xte_fp)

    sc = StandardScaler().fit(Xtr_de)
    tr_de, te_de = sc.transform(Xtr_de), sc.transform(Xte_de)

    Xtr = np.hstack([tr_fp, tr_de]).astype(np.float64)
    Xte = np.hstack([te_fp, te_de]).astype(np.float64)
    return Xtr, Xte, tr_fp.shape[1]


def build_fp_only(X_train, X_test, n_fp, vt_threshold):
    """Representasi FP-only: hanya Morgan FP (biner) + Variance Threshold (fit di latih)."""
    vt = VarianceThreshold(vt_threshold).fit(X_train[:, :n_fp])
    return (vt.transform(X_train[:, :n_fp]).astype(np.float64),
            vt.transform(X_test[:, :n_fp]).astype(np.float64))


def build_descriptor_only(X_train, X_test, n_fp):
    """Representasi descriptor-only: hanya descriptors (kontinu) + StandardScaler (fit di latih)."""
    sc = StandardScaler().fit(X_train[:, n_fp:])
    return (sc.transform(X_train[:, n_fp:]), sc.transform(X_test[:, n_fp:]))


def best_f1_threshold(scores, y_true):
    """Ambang yang memaksimalkan F1 (dipilih dari skor CV latih, anti bocor)."""
    prec, rec, thr = precision_recall_curve(y_true, scores)
    if len(thr) == 0:
        return 0.0
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    return float(thr[int(np.argmax(f1))])


def bayes_tune_svm(X, y, cv, scoring="roc_auc", n_trials=60, random_state=42, n_jobs=-1):
    """Bayesian optimization (Optuna/TPE) hyperparameter SVM lintas 4 kernel.

    Mengembalikan (estimator_terlatih, skor_cv_terbaik, params). Deterministik
    (sampler ber-seed). Beberapa titik default bagus di-enqueue di awal agar hasil
    tuning tidak pernah lebih buruk dari konfigurasi default.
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
    # warm start: titik-titik default yang biasanya bagus
    for t in [
        {"kernel": "rbf", "C": 1.0, "gamma": 0.001},
        {"kernel": "rbf", "C": 10.0, "gamma": 0.01},
        {"kernel": "rbf", "C": 1.0, "gamma": 0.0014},
        {"kernel": "poly", "C": 1.0, "gamma": 0.1, "degree": 3},
        {"kernel": "linear", "C": 1.0},
    ]:
        study.enqueue_trial(t)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    b = study.best_params
    sp = {"kernel": b["kernel"], "C": b["C"], "class_weight": "balanced"}
    if b["kernel"] != "linear":
        sp["gamma"] = b["gamma"]
    if b["kernel"] == "poly":
        sp["degree"] = b["degree"]
    est = SVC(**sp).fit(X, y)
    return est, float(study.best_value), sp

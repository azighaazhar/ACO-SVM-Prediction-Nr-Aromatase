"""Pipeline satu-seed: split 70/30 -> VT -> baseline (default & tuned) -> ACO -> tuning subset -> evaluasi.

Dipakai bersama oleh notebook single-seed (03-06) dan loop multi-seed (07) supaya logika
satu sumber (tidak ada duplikasi yang bisa menyimpang).
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import SVC

from .aco import AntColonyFeatureSelector
from .evaluation import score_model
from .features import variance_filter
from .tuning import tune_svm

KERNELS = ["rbf", "poly", "linear", "sigmoid"]


# Batas iterasi solver: cegah fit sigmoid (kernel non-PSD) berputar sangat lama pada
# kombinasi hyperparameter buruk. Kernel PSD (rbf/poly/linear) konvergen jauh sebelum batas ini.
MAX_ITER = 50000


def default_svc(kernel):
    """SVM parameter bawaan per kernel (class_weight balanced)."""
    if kernel == "linear":
        return SVC(kernel="linear", C=1.0, class_weight="balanced", max_iter=MAX_ITER)
    if kernel == "poly":
        return SVC(kernel="poly", C=1.0, gamma="scale", degree=3, class_weight="balanced", max_iter=MAX_ITER)
    if kernel == "sigmoid":
        return SVC(kernel="sigmoid", C=1.0, gamma="scale", coef0=0.0, class_weight="balanced", max_iter=MAX_ITER)
    return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", max_iter=MAX_ITER)


def _row(metode, kernel, n_fitur, d):
    return {"metode": metode, "kernel": kernel, "n_fitur": int(n_fitur),
            "auc_train": round(d["auc_train"], 4), "auc_test": round(d["auc_test"], 4),
            "gap": round(d["gap_train_test"], 4), "auc_pr": round(d["auc_pr"], 4),
            "f1": round(d["f1"], 4), "f1_tuned": round(d["f1_tuned"], 4)}


def split_70_30(X, y, seed):
    tr, te = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=seed)
    return tr, te


def baseline(Xtr, Xte, ytr, yte, cv, kernels, n_trials, seed):
    """Baseline default + tuned (seluruh fitur) per kernel. Return (rows, tuned_models)."""
    rows, models = [], {}
    for k in kernels:
        m = default_svc(k).fit(Xtr, ytr)
        rows.append(_row("baseline-default", k, Xtr.shape[1], score_model(m, Xte, yte, Xtr, ytr, cv)))
    for k in kernels:
        m, _, _ = tune_svm(Xtr, ytr, cv, kernels=(k,), n_trials=n_trials, seed=seed, n_jobs=-1)
        rows.append(_row("baseline-tuned", k, Xtr.shape[1], score_model(m, Xte, yte, Xtr, ytr, cv)))
        models[k] = m
    return rows, models


def aco_select(Xtr_vt, ytr, kernels, aco_cfg):
    """Seleksi fitur ACO per kernel. Return (subsets{kernel:idx}, histories{kernel:{auc,size}})."""
    subsets, hist = {}, {}
    for k in kernels:
        a = AntColonyFeatureSelector(evaluator_kernel=k, **aco_cfg).fit(Xtr_vt, ytr)
        subsets[k] = a.best_subset_
        hist[k] = {"auc": a.history_auc_, "size": a.history_size_}
    return subsets, hist


def aco_tune_eval(Xtr_vt, Xte_vt, ytr, yte, subsets, cv, kernels, n_trials, seed):
    """Tuning SVM di atas subset ACO + evaluasi uji. Return (rows, tuned_models)."""
    rows, models = [], {}
    for k in kernels:
        cols = np.asarray(subsets[k])
        m, _, _ = tune_svm(Xtr_vt[:, cols], ytr, cv, kernels=(k,), n_trials=n_trials, seed=seed, n_jobs=-1)
        rows.append(_row("ACO-tuned", k, cols.size, score_model(m, Xte_vt[:, cols], yte, Xtr_vt[:, cols], ytr, cv)))
        models[k] = m
    return rows, models


def run_seed(X, y, seed, vt_thresh, kernels, aco_cfg, n_trials=60):
    """Jalankan pipeline penuh untuk satu seed. Return (rows, subsets, histories).

    rows = daftar dict metrik utk baseline-default, baseline-tuned, ACO-tuned (tiap kernel),
    masing-masing sudah diberi kolom 'seed'.
    """
    tr, te = split_70_30(X, y, seed)
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    Xtr_vt, Xte_vt, _ = variance_filter(Xtr, Xte, vt_thresh)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)

    b_rows, _ = baseline(Xtr_vt, Xte_vt, ytr, yte, cv, kernels, n_trials, seed)
    subsets, hist = aco_select(Xtr_vt, ytr, kernels, dict(aco_cfg, seed=seed))
    a_rows, _ = aco_tune_eval(Xtr_vt, Xte_vt, ytr, yte, subsets, cv, kernels, n_trials, seed)

    rows = b_rows + a_rows
    for r in rows:
        r["seed"] = seed
    return rows, subsets, hist

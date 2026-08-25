"""Pipeline satu-seed: split -> VT -> baseline -> ACO -> tuning -> evaluasi."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import SVC

from .aco import AntColonyFeatureSelector
from .evaluation import score_model
from .features import variance_filter
from .tuning import tune_svm

KERNELS = ["rbf", "poly", "linear", "sigmoid"]


MAX_ITER = 50000


def default_svc(kernel):
    if kernel == "linear":
        return SVC(kernel="linear", C=1.0, class_weight="balanced", max_iter=MAX_ITER)
    if kernel == "poly":
        return SVC(kernel="poly", C=1.0, gamma="scale", degree=3, class_weight="balanced", max_iter=MAX_ITER)
    if kernel == "sigmoid":
        return SVC(kernel="sigmoid", C=1.0, gamma="scale", coef0=0.0, class_weight="balanced", max_iter=MAX_ITER)
    return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", max_iter=MAX_ITER)


def _row(metode, kernel, n_fitur, d):
    return {"metode": metode, "kernel": kernel, "n_fitur": int(n_fitur),
            "composite_cv": round(d["composite_cv"], 4),
            "composite_train": round(d["composite_train"], 4), "composite_test": round(d["composite_test"], 4),
            "gap_composite": round(d["gap_composite"], 4),
            "auc_pr_train": round(d["auc_pr_train"], 4), "auc_pr_test": round(d["auc_pr_test"], 4),
            "auc_roc_train": round(d["auc_roc_train"], 4), "auc_roc_test": round(d["auc_roc_test"], 4),
            "accuracy": round(d["accuracy"], 4), "precision": round(d["precision"], 4),
            "recall": round(d["recall"], 4),
            "f1": round(d["f1"], 4), "f1_tuned": round(d["f1_tuned"], 4),
            "TN": d["TN"], "FP": d["FP"], "FN": d["FN"], "TP": d["TP"]}


def split_70_30(X, y, seed):
    tr, te = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=seed)
    return tr, te


def baseline(Xtr, Xte, ytr, yte, cv, kernels):
    """Baseline-default saja (parameter tetap, tanpa tuning) -- baseline-tuned sengaja
    dihapus dari eksperimen ini: narasinya baseline-default -> ACO-tuned (progresif),
    bukan perbandingan terkontrol tuned-vs-tuned."""
    rows, models = [], {}
    for k in kernels:
        m = default_svc(k).fit(Xtr, ytr)
        rows.append(_row("baseline-default", k, Xtr.shape[1], score_model(m, Xte, yte, Xtr, ytr, cv)))
        models[k] = m
    return rows, models


def aco_select(Xtr_vt, ytr, kernels, aco_cfg):
    subsets, hist = {}, {}
    for k in kernels:
        a = AntColonyFeatureSelector(evaluator_kernel=k, **aco_cfg).fit(Xtr_vt, ytr)
        subsets[k] = a.best_subset_
        hist[k] = {"composite": a.history_auc_, "size": a.history_size_}  # riwayat skor composite per iterasi
    return subsets, hist


def aco_default_eval(Xtr_vt, Xte_vt, ytr, yte, subsets, cv, kernels):
    """Subset hasil ACO dievaluasi dgn SVM DEFAULT (tanpa tuning) -- titik antara
    baseline-default (semua fitur) & ACO-tuned (subset + tuned): isolasi efek seleksi fitur."""
    rows, models = [], {}
    for k in kernels:
        cols = np.asarray(subsets[k])
        m = default_svc(k).fit(Xtr_vt[:, cols], ytr)
        rows.append(_row("ACO-default", k, cols.size, score_model(m, Xte_vt[:, cols], yte, Xtr_vt[:, cols], ytr, cv)))
        models[k] = m
    return rows, models


def aco_tune_eval(Xtr_vt, Xte_vt, ytr, yte, subsets, cv, kernels, n_trials, seed):
    rows, models = [], {}
    for k in kernels:
        cols = np.asarray(subsets[k])
        m, _, _ = tune_svm(Xtr_vt[:, cols], ytr, cv, kernels=(k,), n_trials=n_trials, seed=seed, n_jobs=-1)
        rows.append(_row("ACO-tuned", k, cols.size, score_model(m, Xte_vt[:, cols], yte, Xtr_vt[:, cols], ytr, cv)))
        models[k] = m
    return rows, models


def run_seed(X, y, seed, vt_thresh, kernels, aco_cfg, n_trials=60):
    tr, te = split_70_30(X, y, seed)
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    Xtr_vt, Xte_vt, _ = variance_filter(Xtr, Xte, vt_thresh)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)

    b_rows, _ = baseline(Xtr_vt, Xte_vt, ytr, yte, cv, kernels)
    subsets, hist = aco_select(Xtr_vt, ytr, kernels, dict(aco_cfg, seed=seed))
    ad_rows, _ = aco_default_eval(Xtr_vt, Xte_vt, ytr, yte, subsets, cv, kernels)
    a_rows, _ = aco_tune_eval(Xtr_vt, Xte_vt, ytr, yte, subsets, cv, kernels, n_trials, seed)

    rows = b_rows + ad_rows + a_rows
    for r in rows:
        r["seed"] = seed
    return rows, subsets, hist

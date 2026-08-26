"""Metrik evaluasi + ambang optimal-F1 + diagnostik overfitting."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict, cross_val_score


def f1_optimal_threshold(scores, y_true):
    prec, rec, thr = precision_recall_curve(y_true, scores)
    if thr.size == 0:
        return 0.0
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    return float(thr[int(np.nanargmax(f1))])


W_AP, W_ROC = 0.7, 0.3


def composite_score(ap, roc):
    """Objektif gabungan (metrik variant ini): 0.7*PR-AUC + 0.3*ROC-AUC. SATU sumber rumus,
    dipakai aco.py, tuning.py, dan score_model biar konsisten."""
    return W_AP * float(ap) + W_ROC * float(roc)


def composite_cv_score(estimator, X, y, n_splits, seed, n_jobs=1):
    """composite via cross_val_score + RepeatedStratifiedKFold (5-fold x 3). Dua kali cross_val_score
    (AP & ROC) di fold yang SAMA (random_state sama), lalu digabung. Literal cross_val_score."""
    rcv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=3, random_state=seed)
    ap = cross_val_score(estimator, X, y, cv=rcv, scoring="average_precision", n_jobs=n_jobs).mean()
    roc = cross_val_score(estimator, X, y, cv=rcv, scoring="roc_auc", n_jobs=n_jobs).mean()
    return composite_score(ap, roc)


def score_model(model, X_test, y_test, X_train, y_train, cv):
    s_test = model.decision_function(X_test)
    s_train = model.decision_function(X_train)
    s_cv = cross_val_predict(model, X_train, y_train, cv=cv, method="decision_function")
    thr = f1_optimal_threshold(s_cv, y_train)

    # PR & ROC "cara biasa" (langsung di data) buat ditampilkan di train & test
    ap_tr = float(average_precision_score(y_train, s_train))
    ap_te = float(average_precision_score(y_test, s_test))
    roc_tr = float(roc_auc_score(y_train, s_train))
    roc_te = float(roc_auc_score(y_test, s_test))

    # composite: cv = metrik KEPUTUSAN (cross_val_score + RepeatedKFold); train/test = cara biasa
    comp_cv = composite_cv_score(model, X_train, y_train, cv.get_n_splits(),
                                 getattr(cv, "random_state", None), n_jobs=1)
    comp_tr = composite_score(ap_tr, roc_tr)
    comp_te = composite_score(ap_te, roc_te)

    y_pred = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    return {
        "composite_cv": comp_cv,
        "composite_train": comp_tr,
        "composite_test": comp_te,
        "gap_composite": comp_tr - comp_te,   # overfit composite (train - test)
        "auc_pr_train": ap_tr,
        "auc_pr_test": ap_te,
        "auc_roc_train": roc_tr,
        "auc_roc_test": roc_te,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred)),
        "f1_tuned": float(f1_score(y_test, (s_test >= thr).astype(int))),
        "threshold": thr,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }

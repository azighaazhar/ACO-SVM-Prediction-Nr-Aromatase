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
from sklearn.model_selection import cross_val_predict, cross_val_score


def f1_optimal_threshold(scores, y_true):
    prec, rec, thr = precision_recall_curve(y_true, scores)
    if thr.size == 0:
        return 0.0
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    return float(thr[int(np.nanargmax(f1))])


def score_model(model, X_test, y_test, X_train, y_train, cv):
    s_test = model.decision_function(X_test)
    s_train = model.decision_function(X_train)
    s_cv = cross_val_predict(model, X_train, y_train, cv=cv, method="decision_function")
    thr = f1_optimal_threshold(s_cv, y_train)
    auc_tr = float(roc_auc_score(y_train, s_train))
    auc_te = float(roc_auc_score(y_test, s_test))
    # CV-AUC di data latih (per-fold-average, konsisten aco.py & tuning.py) = metrik evaluasi
    # utama SEBELUM model final (tanpa menyentuh test). Utk ACO-tuned == study.best_value tuning.
    auc_cv = float(cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc").mean())
    y_pred = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    return {
        "auc_cv": auc_cv,
        "auc_train": auc_tr,
        "auc_test": auc_te,
        "gap_train_cv": auc_tr - auc_cv,
        "gap_train_test": auc_tr - auc_te,
        "auc_pr": float(average_precision_score(y_test, s_test)),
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

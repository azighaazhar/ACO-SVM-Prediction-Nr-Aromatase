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


def score_model(model, X_test, y_test, X_train, y_train, cv):
    s_test = model.decision_function(X_test)
    s_train = model.decision_function(X_train)
    s_cv = cross_val_predict(model, X_train, y_train, cv=cv, method="decision_function")
    thr = f1_optimal_threshold(s_cv, y_train)

    # PR-AUC (Average Precision) sebagai METRIK KEPUTUSAN, dihitung via cross_val_score +
    # RepeatedStratifiedKFold (5-fold x 3) di data latih — konsisten dgn fitness ACO & tuning,
    # dan sesuai prinsip evaluasi pra-final wajib cross-validation (tidak menyentuh test).
    rcv = RepeatedStratifiedKFold(n_splits=cv.get_n_splits(), n_repeats=3,
                                  random_state=getattr(cv, "random_state", None))
    auc_pr_cv = float(cross_val_score(model, X_train, y_train, cv=rcv,
                                      scoring="average_precision").mean())
    auc_pr_tr = float(average_precision_score(y_train, s_train))
    auc_pr_te = float(average_precision_score(y_test, s_test))
    # ROC-AUC di train & test disimpan untuk analisis (perilaku kelas mayoritas vs minoritas/PR).
    auc_roc_tr = float(roc_auc_score(y_train, s_train))
    auc_roc_te = float(roc_auc_score(y_test, s_test))

    y_pred = model.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    return {
        "auc_pr_cv": auc_pr_cv,                    # metrik keputusan
        "auc_pr_train": auc_pr_tr,
        "auc_pr_test": auc_pr_te,
        "auc_roc_train": auc_roc_tr,
        "auc_roc_test": auc_roc_te,
        "gap_pr_cv": auc_pr_tr - auc_pr_cv,        # overfit vs CV
        "gap_pr_test": auc_pr_tr - auc_pr_te,      # overfit vs test (klasik)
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

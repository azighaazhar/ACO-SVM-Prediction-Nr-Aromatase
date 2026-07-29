"""Metrik evaluasi + ambang keputusan optimal-F1 + diagnostik overfitting."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_predict


def f1_optimal_threshold(scores, y_true):
    """Ambang yang memaksimalkan F1, dihitung dari skor CV latih (anti bocor ke uji)."""
    prec, rec, thr = precision_recall_curve(y_true, scores)
    if thr.size == 0:
        return 0.0
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    return float(thr[int(np.nanargmax(f1))])


def score_model(model, X_test, y_test, X_train, y_train, cv):
    """Evaluasi model di data uji + diagnostik overfit.

    Returns dict: auc_train, auc_test, gap_train_test, auc_pr, f1, f1_tuned, threshold.
    """
    s_test = model.decision_function(X_test)
    s_train = model.decision_function(X_train)
    s_cv = cross_val_predict(model, X_train, y_train, cv=cv, method="decision_function")
    thr = f1_optimal_threshold(s_cv, y_train)
    auc_tr = float(roc_auc_score(y_train, s_train))
    auc_te = float(roc_auc_score(y_test, s_test))
    return {
        "auc_train": auc_tr,
        "auc_test": auc_te,
        "gap_train_test": auc_tr - auc_te,
        "auc_pr": float(average_precision_score(y_test, s_test)),
        "f1": float(f1_score(y_test, model.predict(X_test))),
        "f1_tuned": float(f1_score(y_test, (s_test >= thr).astype(int))),
        "threshold": thr,
    }

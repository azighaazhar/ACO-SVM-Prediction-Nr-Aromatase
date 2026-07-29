"""Perhitungan metrik evaluasi + pemilihan ambang keputusan optimal-F1."""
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
    """Ambang keputusan yang memaksimalkan F1.

    Dihitung dari skor cross-validation pada data latih supaya tidak bocor ke data uji.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if thresholds.size == 0:
        return 0.0
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[int(np.nanargmax(f1))])


def score_model(model, X_test, y_test, X_train, y_train, cv):
    """Evaluasi model di data uji + diagnostik overfitting.

    Returns dict: auc_train, auc_test, gap_train_test (auc_train - auc_test),
    auc_pr (average precision uji), f1 (ambang default), f1_tuned (ambang optimal-F1
    dari CV latih), dan nilai threshold-nya.
    """
    scores_test = model.decision_function(X_test)
    scores_train = model.decision_function(X_train)
    scores_cv = cross_val_predict(model, X_train, y_train, cv=cv, method="decision_function")
    thr = f1_optimal_threshold(scores_cv, y_train)
    y_pred_tuned = (scores_test >= thr).astype(int)
    auc_train = float(roc_auc_score(y_train, scores_train))
    auc_test = float(roc_auc_score(y_test, scores_test))
    return {
        "auc_train": auc_train,
        "auc_test": auc_test,
        "gap_train_test": auc_train - auc_test,
        "auc_pr": float(average_precision_score(y_test, scores_test)),
        "f1": float(f1_score(y_test, model.predict(X_test))),
        "f1_tuned": float(f1_score(y_test, y_pred_tuned)),
        "threshold": thr,
    }

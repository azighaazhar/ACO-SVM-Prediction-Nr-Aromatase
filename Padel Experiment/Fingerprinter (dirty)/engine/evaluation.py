"""Metrik evaluasi model + pemilihan ambang keputusan (threshold)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_predict


def best_f1_threshold(scores, y_true):
    """Ambang keputusan yang memaksimalkan F1.

    Dipilih dari skor cross-validation di data latih (anti bocor ke data uji).
    """
    prec, rec, thr = precision_recall_curve(y_true, scores)
    if len(thr) == 0:
        return 0.0
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    return float(thr[int(np.argmax(f1))])


def evaluate(model, X_test, y_test, X_train, y_train, cv):
    """Evaluasi model pada data uji.

    Mengembalikan dict: AUC-ROC, AUC-PR, F1 (ambang default 0), F1 pada ambang
    yang di-tuning dari skor CV latih, dan nilai ambangnya.
    """
    dec_test = model.decision_function(X_test)
    dec_cv = cross_val_predict(model, X_train, y_train, cv=cv, method="decision_function")
    thr = best_f1_threshold(dec_cv, y_train)
    return {
        "auc_test": float(roc_auc_score(y_test, dec_test)),
        "auc_pr": float(average_precision_score(y_test, dec_test)),
        "f1": float(f1_score(y_test, model.predict(X_test))),
        "f1_tuned": float(f1_score(y_test, (dec_test >= thr).astype(int))),
        "threshold": thr,
    }

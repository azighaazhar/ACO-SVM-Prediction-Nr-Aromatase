"""Metrik evaluasi + pemilihan ambang keputusan, dengan CV internal GroupKFold."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, cross_val_predict


def best_f1_threshold(scores, y_true):
    """Ambang yang memaksimalkan F1, dipilih dari skor CV latih (anti bocor ke uji)."""
    prec, rec, thr = precision_recall_curve(y_true, scores)
    if len(thr) == 0:
        return 0.0
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    return float(thr[int(np.argmax(f1))])


def evaluate(model, X_train, y_train, groups_train, X_test, y_test, n_splits=5):
    """Evaluasi model + hitung gap train-test (diagnostik overfitting).

    Beda dari v1: fungsi ini SENGAJA menghitung `auc_train` & `gap_train_test`
    secara eksplisit (v1 tidak menyimpan ini sama sekali, jadi audit overfit-nya
    harus dihitung ulang manual belakangan) — sekarang jadi bagian baku output.
    Threshold CV-nya juga dipindah ke GroupKFold, konsisten dengan tuning/ACO.
    """
    dec_train = model.decision_function(X_train)
    dec_test = model.decision_function(X_test)

    cv = GroupKFold(n_splits=n_splits)
    dec_cv = cross_val_predict(model, X_train, y_train, cv=cv, groups=groups_train,
                                method="decision_function")
    thr = best_f1_threshold(dec_cv, y_train)
    pred_test_default = model.predict(X_test)
    pred_test_tuned = (dec_test >= thr).astype(int)

    auc_train = float(roc_auc_score(y_train, dec_train))
    auc_test = float(roc_auc_score(y_test, dec_test))

    return {
        "auc_train": auc_train,
        "auc_test": auc_test,
        "gap_train_test": auc_train - auc_test,
        "auc_pr": float(average_precision_score(y_test, dec_test)),
        "f1": float(f1_score(y_test, pred_test_default)),
        "f1_tuned": float(f1_score(y_test, pred_test_tuned)),
        "threshold": thr,
    }

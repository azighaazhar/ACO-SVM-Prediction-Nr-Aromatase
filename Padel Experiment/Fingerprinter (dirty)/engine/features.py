"""Persiapan fitur: Variance Threshold pada fingerprint (fit HANYA di data latih).

Mengikuti E6: dua skenario dari nilai VT berbeda (0,01 -> S-1, 0,015 -> S-2).
"""
from __future__ import annotations

from sklearn.feature_selection import VarianceThreshold


def apply_variance_threshold(X_train, X_test, threshold):
    """Buang fitur bervarians rendah. VarianceThreshold di-fit HANYA di data latih
    supaya tidak bocor ke data uji.

    Returns
    -------
    (X_train_terpangkas, X_test_terpangkas, jumlah_fitur_lolos)
    """
    vt = VarianceThreshold(threshold).fit(X_train)
    X_tr = vt.transform(X_train)
    X_te = vt.transform(X_test)
    return X_tr, X_te, int(vt.get_support().sum())

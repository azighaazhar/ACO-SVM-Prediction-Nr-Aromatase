"""Reduksi fitur bervarians rendah (Variance Threshold), fit hanya di data latih."""
from __future__ import annotations

from sklearn.feature_selection import VarianceThreshold


def drop_low_variance(X_train, X_test, threshold):
    """Buang kolom fingerprint yang variansnya di bawah `threshold`.

    Selector di-fit HANYA pada `X_train` (anti bocor ke data uji). Dipakai identik
    ke train & test supaya jumlah & urutan kolom tetap konsisten di seluruh notebook.

    Returns
    -------
    X_train_reduced, X_test_reduced, n_kolom_lolos
    """
    selector = VarianceThreshold(threshold=threshold).fit(X_train)
    return selector.transform(X_train), selector.transform(X_test), int(selector.get_support().sum())

"""Seleksi fitur berbasis varians untuk fingerprint biner."""
from __future__ import annotations

from sklearn.feature_selection import VarianceThreshold


def variance_filter(X_train, X_test, threshold):
    """Buang bit fingerprint dengan varians <= threshold.

    Selector di-fit HANYA pada data latih (tidak melihat data uji), lalu mask yang
    sama diterapkan ke latih & uji.

    Returns
    -------
    (X_train_terfilter, X_test_terfilter, jumlah_bit_lolos)
    """
    keep = VarianceThreshold(threshold).fit(X_train).get_support()
    return X_train[:, keep], X_test[:, keep], int(keep.sum())

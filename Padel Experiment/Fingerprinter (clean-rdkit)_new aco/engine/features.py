"""Reduksi dimensi fingerprint biner via Variance Threshold."""
from __future__ import annotations

from sklearn.feature_selection import VarianceThreshold


def variance_filter(X_train, X_test, threshold):
    """Buang bit fingerprint dengan varians <= threshold. Fit HANYA di data latih.

    Returns (X_train_terfilter, X_test_terfilter, jumlah_bit_lolos).
    """
    mask = VarianceThreshold(threshold).fit(X_train).get_support()
    return X_train[:, mask], X_test[:, mask], int(mask.sum())

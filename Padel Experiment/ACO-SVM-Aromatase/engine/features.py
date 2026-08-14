"""Reduksi dimensi fingerprint biner via Variance Threshold."""
from __future__ import annotations

from sklearn.feature_selection import VarianceThreshold


def variance_filter(X_train, X_test, threshold):
    mask = VarianceThreshold(threshold).fit(X_train).get_support()
    return X_train[:, mask], X_test[:, mask], int(mask.sum())

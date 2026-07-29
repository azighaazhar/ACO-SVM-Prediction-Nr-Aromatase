"""Seleksi fitur Ant Colony Optimization (ACO) dengan evaluator SVM.

Implementasi mandiri mengikuti Algorithm 1 proposal (metode wrapper):
- tiap semut menyusun subset fitur secara probabilistik: P(fitur) ~ tau^alpha * eta^beta
- subset dinilai lewat rata-rata ROC-AUC stratified cross-validation (evaluator SVM RBF)
- feromon diperbarui elitist: evaporasi global + deposit oleh semut terbaik iterasi
- heuristik eta = mutual information tiap fitur terhadap label
Parameter default = konfigurasi terbaik E5/E6 (pop 40, beta 3, subset_frac 0,3).
"""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC


class AntColonyFeatureSelector:
    """Seleksi subset fitur dengan koloni semut, dievaluasi SVM lewat CV."""

    def __init__(self, n_ants=40, n_iter=100, alpha=1.0, beta=3.0, rho=0.5, q=1.0,
                 tau0=1.0, subset_frac=0.3, n_folds=5, patience=20, seed=42,
                 n_jobs=-1, verbose=False):
        self.n_ants = n_ants
        self.n_iter = n_iter
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.q = q
        self.tau0 = tau0
        self.subset_frac = subset_frac
        self.n_folds = n_folds
        self.patience = patience
        self.seed = seed
        self.n_jobs = n_jobs
        self.verbose = verbose

    def _walk(self, weight, k, rng):
        """Satu semut memilih k fitur tanpa pengembalian, proporsional ke `weight`."""
        n = weight.size
        available = np.ones(n, dtype=bool)
        chosen = np.empty(k, dtype=int)
        for i in range(k):
            w = weight * available
            total = w.sum()
            prob = (w / total) if total > 0 else (available / available.sum())
            j = rng.choice(n, p=prob)
            chosen[i] = j
            available[j] = False
        chosen.sort()
        return chosen

    def _cv_auc(self, X, y, cols, fold_seed):
        """Fitness subset = rata-rata ROC-AUC stratified k-fold (evaluator SVM RBF)."""
        cv = StratifiedKFold(self.n_folds, shuffle=True, random_state=fold_seed)
        svm = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")
        return float(cross_val_score(svm, X[:, cols], y, cv=cv, scoring="roc_auc", n_jobs=1).mean())

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        n_feat = X.shape[1]
        k = min(n_feat, max(1, round(self.subset_frac * n_feat)))
        rng = np.random.default_rng(self.seed)

        # feromon awal + heuristik (mutual information fitur -> label)
        tau = np.full(n_feat, float(self.tau0))
        mi = mutual_info_classif(X, y, discrete_features="auto", random_state=self.seed)
        eta = (mi / mi.max() if mi.max() > 0 else mi) + 1e-4

        best_cols, best_auc = None, -np.inf
        self.history_ = []
        stagnant = 0
        for t in range(self.n_iter):
            weight = (tau ** self.alpha) * (eta ** self.beta)
            ants = [self._walk(weight, k, rng) for _ in range(self.n_ants)]

            fold_seed = int(rng.integers(1, 2 ** 31 - 1))
            aucs = np.asarray(Parallel(n_jobs=self.n_jobs)(
                delayed(self._cv_auc)(X, y, cols, fold_seed) for cols in ants))

            top = int(aucs.argmax())
            if aucs[top] > best_auc:
                best_auc, best_cols, stagnant = float(aucs[top]), ants[top].copy(), 0
            else:
                stagnant += 1

            tau *= (1.0 - self.rho)          # evaporasi global
            tau[ants[top]] += self.q          # deposit elitist (semut terbaik iterasi)

            self.history_.append(best_auc)
            if self.verbose:
                print(f"  iter {t + 1:3d}/{self.n_iter} | AUC terbaik {best_auc:.4f} | |subset|={k}")
            if self.patience and stagnant >= self.patience:
                if self.verbose:
                    print(f"  >> early stop @ iter {t + 1} (stagnan {self.patience} iterasi)")
                break

        self.best_subset_ = best_cols
        self.best_score_ = best_auc
        self.subset_size_ = k
        self.n_iter_run_ = len(self.history_)
        return self

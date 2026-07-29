"""Seleksi fitur Ant Colony Optimization dengan evaluator SVM (metode wrapper).

Mengikuti Algorithm 1 proposal: tiap semut menyusun subset fitur secara probabilistik
(P(fitur) ~ feromon^alpha * heuristik^beta), dinilai lewat rata-rata ROC-AUC stratified
cross-validation, lalu feromon diperbarui elitist (evaporasi global + deposit oleh semut
terbaik iterasi). Heuristik = mutual information fitur->label. Parameter default = konfigurasi
terbaik E5/E6 (pop 40, beta 3, subset_frac 0,3).
"""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC


class AntColonyFeatureSelector:
    """Seleksi subset fitur berbasis koloni semut, dievaluasi SVM lewat CV."""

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

    def _build_subset(self, preference, size, rng):
        """Satu semut memilih `size` fitur tanpa pengembalian, proporsional ke preference."""
        n = preference.size
        free = np.ones(n, dtype=bool)
        picked = np.empty(size, dtype=int)
        for i in range(size):
            weight = preference * free
            total = weight.sum()
            probs = (weight / total) if total > 0 else (free / free.sum())
            choice = rng.choice(n, p=probs)
            picked[i] = choice
            free[choice] = False
        picked.sort()
        return picked

    def _fitness(self, X, y, cols, cv_seed):
        """Fitness subset = rata-rata ROC-AUC stratified k-fold CV (evaluator SVM RBF)."""
        folds = StratifiedKFold(self.n_folds, shuffle=True, random_state=cv_seed)
        estimator = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")
        return float(cross_val_score(estimator, X[:, cols], y, cv=folds,
                                     scoring="roc_auc", n_jobs=1).mean())

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        n_feat = X.shape[1]
        size = min(n_feat, max(1, round(self.subset_frac * n_feat)))
        rng = np.random.default_rng(self.seed)

        pheromone = np.full(n_feat, float(self.tau0))
        info = mutual_info_classif(X, y, discrete_features="auto", random_state=self.seed)
        heuristic = (info / info.max() if info.max() > 0 else info) + 1e-4

        best_cols, best_score = None, -np.inf
        self.history_ = []
        idle = 0
        for step in range(self.n_iter):
            preference = (pheromone ** self.alpha) * (heuristic ** self.beta)
            colony = [self._build_subset(preference, size, rng) for _ in range(self.n_ants)]

            cv_seed = int(rng.integers(1, 2 ** 31 - 1))
            scores = np.asarray(Parallel(n_jobs=self.n_jobs)(
                delayed(self._fitness)(X, y, cols, cv_seed) for cols in colony))

            elite = int(scores.argmax())
            if scores[elite] > best_score:
                best_score = float(scores[elite])
                best_cols = colony[elite].copy()
                idle = 0
            else:
                idle += 1

            pheromone *= (1.0 - self.rho)          # evaporasi global
            pheromone[colony[elite]] += self.q      # deposit elitist

            self.history_.append(best_score)
            if self.verbose:
                print(f"  iter {step + 1:3d}/{self.n_iter} | AUC terbaik {best_score:.4f} | |subset|={size}")
            if self.patience and idle >= self.patience:
                if self.verbose:
                    print(f"  >> early stop @ iter {step + 1} (stagnan {self.patience} iterasi)")
                break

        self.best_subset_ = best_cols
        self.best_score_ = best_score
        self.subset_size_ = size
        self.n_iter_run_ = len(self.history_)
        return self

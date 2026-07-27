"""Seleksi fitur berbasis Ant Colony Optimization (ACO) dengan evaluator SVM.

Mengikuti Algorithm 1 pada proposal (wrapper method): tiap semut membangun subset
fitur, dinilai oleh SVM lewat cross-validation (fitness = ROC-AUC), lalu feromon
diperbarui secara elitist. Parameter default mengikuti konfigurasi terbaik E5/E6
(pop 40, beta 3, subset_frac 0,3), tetapi kode ditulis mandiri untuk eksperimen ini.

Persamaan acuan:
    (1) probabilitas pemilihan  : P_i ~ tau_i^alpha * eta_i^beta
    (2) evaporasi feromon        : tau_i <- tau_i * (1 - rho)
    (3) deposit (elitist)        : tau_i <- tau_i + Q  (fitur pada subset terbaik iterasi)
"""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC


def _svm_evaluator():
    """SVM RBF (parameter default) sebagai penilai subset — kernel netral."""
    return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")


class ACOFeatureSelector:
    """Ant Colony Optimization untuk seleksi fitur (evaluator SVM).

    Parameters
    ----------
    n_ants : int
        Jumlah semut per iterasi.
    n_iterations : int
        Iterasi maksimum.
    alpha, beta : float
        Bobot feromon vs informasi heuristik (Persamaan 1).
    rho : float
        Laju evaporasi feromon (0 < rho < 1).
    tau0, Q : float
        Feromon awal & konstanta deposit.
    subset_frac : float
        Proporsi fitur yang dipilih tiap semut (jika subset_size None).
    subset_size : int or None
        Jumlah fitur per semut; menimpa subset_frac bila diisi.
    cv_folds : int
        Jumlah fold stratified CV untuk fitness.
    patience : int or None
        Early stopping bila tak membaik selama `patience` iterasi.
    random_state : int or None
    n_jobs : int
        Paralelisasi evaluasi antar semut.
    verbose : bool

    Attributes (setelah fit)
    ------------------------
    best_subset_ : np.ndarray  Indeks fitur terpilih.
    best_score_  : float        ROC-AUC CV terbaik.
    history_     : list[float]  ROC-AUC terbaik global per iterasi.
    """

    def __init__(self, n_ants=40, n_iterations=100, alpha=1.0, beta=3.0, rho=0.5,
                 tau0=1.0, Q=1.0, subset_frac=0.3, subset_size=None, cv_folds=5,
                 patience=20, random_state=42, n_jobs=-1, verbose=False):
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.tau0 = tau0
        self.Q = Q
        self.subset_frac = subset_frac
        self.subset_size = subset_size
        self.cv_folds = cv_folds
        self.patience = patience
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose

    def _construct_subset(self, weights, subset_size, rng):
        """Satu semut memilih `subset_size` fitur tanpa pengembalian (Persamaan 1)."""
        n = weights.shape[0]
        available = np.ones(n, dtype=bool)
        chosen = np.empty(subset_size, dtype=int)
        for step in range(subset_size):
            w = weights * available
            total = w.sum()
            probs = (available / available.sum()) if total <= 0 else (w / total)
            pick = rng.choice(n, p=probs)
            chosen[step] = pick
            available[pick] = False
        chosen.sort()
        return chosen

    def _fitness(self, X, y, subset, cv_seed):
        """Fitness subset = rata-rata ROC-AUC dari stratified k-fold CV."""
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=cv_seed)
        scores = cross_val_score(_svm_evaluator(), X[:, subset], y, cv=cv,
                                 scoring="roc_auc", n_jobs=1)
        return float(scores.mean())

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        n_features = X.shape[1]

        if self.subset_size is not None:
            subset_size = int(self.subset_size)
        else:
            subset_size = max(1, round(self.subset_frac * n_features))
        subset_size = min(subset_size, n_features)

        rng = np.random.default_rng(self.random_state)

        # Inisialisasi feromon + heuristik (mutual information fitur -> label)
        tau = np.full(n_features, float(self.tau0))
        mi = mutual_info_classif(X, y, discrete_features="auto", random_state=self.random_state)
        eta = mi.astype(float)
        if eta.max() > 0:
            eta = eta / eta.max()
        eta = eta + 1e-4                      # tiap fitur tetap punya peluang > 0

        best_subset, best_score, history, no_improve = None, -np.inf, [], 0

        for it in range(self.n_iterations):
            weights = (tau ** self.alpha) * (eta ** self.beta)
            subsets = [self._construct_subset(weights, subset_size, rng)
                       for _ in range(self.n_ants)]

            cv_seed = int(rng.integers(0, 2 ** 31 - 1))
            scores = np.asarray(Parallel(n_jobs=self.n_jobs)(
                delayed(self._fitness)(X, y, s, cv_seed) for s in subsets
            ))

            it_best = int(scores.argmax())
            if scores[it_best] > best_score:
                best_score = scores[it_best]
                best_subset = subsets[it_best].copy()
                no_improve = 0
            else:
                no_improve += 1

            # Update feromon: evaporasi (Persamaan 2) + deposit elitist (Persamaan 3)
            tau *= (1.0 - self.rho)
            tau[subsets[it_best]] += self.Q

            history.append(best_score)
            if self.verbose:
                print(f"  Iterasi {it + 1:3d}/{self.n_iterations} | "
                      f"AUC terbaik global: {best_score:.4f} | |subset|={subset_size}")

            if self.patience is not None and no_improve >= self.patience:
                if self.verbose:
                    print(f"  >> Early stop di iterasi {it + 1} (tak membaik {self.patience}x).")
                break

        self.best_subset_ = best_subset
        self.best_score_ = best_score
        self.history_ = history
        self.subset_size_ = subset_size
        self.n_iter_run_ = len(history)
        return self

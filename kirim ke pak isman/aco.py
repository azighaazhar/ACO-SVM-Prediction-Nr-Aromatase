"""
Ant Colony Optimization (ACO) untuk seleksi fitur, dengan SVM sebagai evaluator (wrapper method).

Cara kerja:
    1. Tiap semut memilih subset fitur secara acak berbobot: peluang tiap fitur sebanding
       dengan (feromon ** alpha) * (heuristik ** beta).
    2. Tiap subset dinilai pakai SVM lewat rata-rata ROC-AUC stratified k-fold CV.
    3. Feromon fitur-fitur pada subset terbaik di iterasi itu ditambah (deposit), lalu semua
       feromon menguap sedikit (evaporasi) -- lama-lama ACO jadi condong ke fitur yang sering
       muncul di subset-subset bagus.
"""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC


def _default_evaluator():
    """SVM RBF sebagai fungsi evaluasi subset fitur (parameter default)."""
    return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")


class ACOFeatureSelector:
    """Seleksi fitur berbasis Ant Colony Optimization dengan evaluator SVM."""

    def __init__(
        self,
        n_ants=20,
        n_iterations=100,
        alpha=1.0,
        beta=2.0,
        rho=0.5,
        tau0=1.0,
        Q=1.0,
        subset_size=None,
        subset_frac=0.1,
        cv_folds=5,
        random_state=None,
        n_jobs=1,
        patience=None,
        verbose=True,
    ):
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.tau0 = tau0
        self.Q = Q
        self.subset_size = subset_size
        self.subset_frac = subset_frac
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.patience = patience
        self.verbose = verbose

    def _construct_subset(self, base_weights, subset_size, rng):
        """Satu semut memilih `subset_size` fitur tanpa pengembalian.

        Peluang tiap fitur sebanding dengan `base_weights`; fitur yang sudah
        dipilih semut ini tidak dipilih lagi.
        """
        n = base_weights.shape[0]
        available = np.ones(n, dtype=bool)
        selected = np.empty(subset_size, dtype=int)
        for step in range(subset_size):
            w = base_weights * available
            total = w.sum()
            if total <= 0:  # fallback: pilih seragam dari yang tersisa
                probs = available / available.sum()
            else:
                probs = w / total
            choice = rng.choice(n, p=probs)
            selected[step] = choice
            available[choice] = False
        selected.sort()
        return selected

    def _evaluate_subset(self, X, y, subset, cv_seed):
        """Fitness subset = rata-rata ROC-AUC dari stratified k-fold CV."""
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=cv_seed)
        scores = cross_val_score(
            _default_evaluator(),
            X[:, subset],
            y,
            cv=cv,
            scoring="roc_auc",  # threshold-independent; SVC pakai decision_function
            n_jobs=1,  # paralelisasi dilakukan di level semut, bukan di sini
        )
        return float(scores.mean())

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        n_features = X.shape[1]

        # Tentukan ukuran subset per semut
        if self.subset_size is not None:
            subset_size = int(self.subset_size)
        else:
            subset_size = max(1, int(round(self.subset_frac * n_features)))
        subset_size = min(subset_size, n_features)

        rng = np.random.default_rng(self.random_state)

        # --- Inisialisasi feromon & heuristik ---
        tau = np.full(n_features, float(self.tau0))
        # Informasi heuristik: mutual information fitur -> label (dihitung sekali)
        mi = mutual_info_classif(
            X, y, discrete_features="auto", random_state=self.random_state
        )
        eta = mi.astype(float)
        if eta.max() > 0:
            eta = eta / eta.max()      # normalisasi ke (0, 1]
        eta = eta + 1e-4               # epsilon: tiap fitur tetap punya peluang > 0

        best_subset = None
        best_score = -np.inf
        history = []
        no_improve = 0

        # --- Loop iterasi ---
        for it in range(self.n_iterations):
            base_weights = (tau ** self.alpha) * (eta ** self.beta)

            # Tiap semut membangun subset
            subsets = [
                self._construct_subset(base_weights, subset_size, rng)
                for _ in range(self.n_ants)
            ]

            # Evaluasi tiap subset dengan SVM (paralel antar semut)
            cv_seed = int(rng.integers(0, 2**31 - 1))
            scores = Parallel(n_jobs=self.n_jobs)(
                delayed(self._evaluate_subset)(X, y, subset, cv_seed)
                for subset in subsets
            )
            scores = np.asarray(scores)

            # Perbarui solusi terbaik (iterasi & global)
            iter_best = int(scores.argmax())
            iter_best_subset = subsets[iter_best]
            iter_best_score = scores[iter_best]
            if iter_best_score > best_score:
                best_score = iter_best_score
                best_subset = iter_best_subset.copy()
                no_improve = 0
            else:
                no_improve += 1

            # Update feromon -- elitist: evaporasi dulu, baru deposit oleh semut terbaik
            tau *= (1.0 - self.rho)          # evaporasi
            tau[iter_best_subset] += self.Q  # deposit oleh semut terbaik iterasi

            history.append(best_score)
            if self.verbose:
                print(
                    f"  Iterasi {it + 1:3d}/{self.n_iterations} | "
                    f"AUC terbaik iterasi: {iter_best_score:.4f} | "
                    f"AUC terbaik global: {best_score:.4f} | "
                    f"|subset|={subset_size}"
                )

            # Early stopping: berhenti bila tak membaik selama `patience` iterasi
            if self.patience is not None and no_improve >= self.patience:
                if self.verbose:
                    print(
                        f"  >> Early stop di iterasi {it + 1} "
                        f"(tak membaik {self.patience} iterasi berturut-turut)."
                    )
                break

        self.best_subset_ = best_subset
        self.best_score_ = best_score
        self.history_ = history
        self.subset_size_ = subset_size
        self.n_iter_run_ = len(history)
        return self

"""Ant Colony Optimization untuk seleksi fitur (evaluator: SVM RBF via CV).

Ditulis ulang dari nol untuk v2 (bukan salinan `Fingerprinter (dirty)/engine/aco.py`).
Algoritma mengikuti Algorithm 1 pada proposal (wrapper method, feromon elitist),
parameter default mengikuti konfigurasi acuan E5/E6 (pop 40, beta 3, subset_frac 0,3).

Beda utama dari v1: fitness dihitung lewat **GroupKFold** (grup = struktur/SMILES),
bukan StratifiedKFold biasa — supaya duplikat internal train tidak menyeberang fold
dan skor fitness tidak ikut ter-inflate oleh kebocoran semu.

Persamaan acuan:
    (1) peluang pemilihan fitur : P_i proporsional dengan tau_i^alpha * eta_i^beta
    (2) evaporasi feromon        : tau_i <- tau_i * (1 - rho)
    (3) deposit feromon elitist  : tau_i <- tau_i + Q, untuk fitur di subset terbaik iterasi
"""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.svm import SVC


MAX_ITER = 10_000  # batas iterasi SVC -- cegah nyangkut gak konvergen (default sklearn: -1 = tanpa batas)


def _base_svm():
    return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", max_iter=MAX_ITER)


class ACOFeatureSelector:
    """ACO untuk memilih subset fitur, dinilai lewat GroupKFold CV + SVM RBF.

    Parameter mengikuti nama & makna yang sama seperti versi sebelumnya (pop, beta,
    subset_frac, dst) supaya hasil tetap bisa dibandingkan apple-to-apple, tapi
    implementasi CV internalnya diganti total ke GroupKFold.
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

    def _pick_subset(self, weight, k, rng):
        n = weight.shape[0]
        remaining = np.ones(n, dtype=bool)
        picked = np.empty(k, dtype=int)
        for step in range(k):
            w = weight * remaining
            s = w.sum()
            p = (remaining / remaining.sum()) if s <= 0 else (w / s)
            choice = rng.choice(n, p=p)
            picked[step] = choice
            remaining[choice] = False
        picked.sort()
        return picked

    def _fitness(self, X, y, groups, subset, cv_seed):
        """ROC-AUC rata-rata GroupKFold — satu struktur tidak pernah tersebar
        di lebih dari satu fold sekaligus."""
        gkf = GroupKFold(n_splits=self.cv_folds)
        rng = np.random.default_rng(cv_seed)
        order = rng.permutation(len(y))  # acak urutan sebelum split (GroupKFold tak punya shuffle)
        Xo, yo, go = X[order], y[order], groups[order]
        scores = cross_val_score(
            _base_svm(), Xo[:, subset], yo, cv=gkf, groups=go, scoring="roc_auc", n_jobs=1,
        )
        return float(scores.mean())

    def fit(self, X, y, groups):
        X = np.asarray(X)
        y = np.asarray(y)
        groups = np.asarray(groups)
        n_features = X.shape[1]

        k = int(self.subset_size) if self.subset_size is not None else max(1, round(self.subset_frac * n_features))
        k = min(k, n_features)

        rng = np.random.default_rng(self.random_state)
        tau = np.full(n_features, float(self.tau0))
        mi = mutual_info_classif(X, y, discrete_features="auto", random_state=self.random_state)
        eta = mi.astype(float)
        eta = eta / eta.max() if eta.max() > 0 else eta
        eta = eta + 1e-4

        best_subset, best_score, history, stale = None, -np.inf, [], 0

        for it in range(self.n_iterations):
            weight = (tau ** self.alpha) * (eta ** self.beta)
            ants = [self._pick_subset(weight, k, rng) for _ in range(self.n_ants)]

            seed = int(rng.integers(0, 2 ** 31 - 1))
            fitness = np.asarray(Parallel(n_jobs=self.n_jobs)(
                delayed(self._fitness)(X, y, groups, s, seed) for s in ants
            ))

            best_idx = int(fitness.argmax())
            if fitness[best_idx] > best_score:
                best_score = fitness[best_idx]
                best_subset = ants[best_idx].copy()
                stale = 0
            else:
                stale += 1

            tau *= (1.0 - self.rho)
            tau[ants[best_idx]] += self.Q
            history.append(best_score)

            if self.verbose:
                print(f"  iter {it + 1:3d}/{self.n_iterations} | AUC terbaik global {best_score:.4f} | k={k}")

            if self.patience is not None and stale >= self.patience:
                if self.verbose:
                    print(f"  early stop @ iter {it + 1} (stagnan {self.patience}x)")
                break

        self.best_subset_ = best_subset
        self.best_score_ = best_score
        self.history_ = history
        self.subset_size_ = k
        self.n_iter_run_ = len(history)
        return self

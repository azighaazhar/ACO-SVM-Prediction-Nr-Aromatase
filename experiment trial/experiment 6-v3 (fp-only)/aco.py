"""
Ant Colony Optimization (ACO) untuk Seleksi Fitur.

Implementasi mengikuti Algorithm 1 pada proposal (Bab 2.3), dengan SVM sebagai
fungsi evaluasi (wrapper method). Rumus mengacu pada:

    - Persamaan 1 : probabilitas transisi   P_i = (tau_i^alpha * eta_i^beta) / sum(...)
    - Persamaan 2 : update feromon           tau_i(t+1) = tau_i(t) * (1 - rho) + d_tau_i
    - Persamaan 3 : deposit feromon          d_tau_i = Q jika fitur i dipilih semut terbaik, else 0

Keputusan desain (tidak dieksplisitkan proposal, dipilih & didokumentasikan di sini):
    - Evaluator ACO  : SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced')
                       RBF dipilih sebagai kernel evaluasi yang netral (tidak membiaskan
                       subset ke arah pemisahan linear). Model final tetap dioptimasi
                       lintas 4 kernel pada tahap Grid Search terpisah.
    - Fitness        : rata-rata ROC-AUC dari stratified k-fold cross validation
                       (AUC threshold-independent, lebih stabil untuk data imbalance
                       dibanding F1 yang terikat satu ambang keputusan).
    - Heuristik eta  : mutual information tiap fitur terhadap label, dihitung sekali di awal.
    - Update feromon : elitist -> hanya semut dengan solusi terbaik pada iterasi tersebut
                       yang mendeposit feromon (sesuai teks Persamaan 3).
    - Ukuran subset  : jumlah fitur tetap per semut (subset_size), default = subset_frac
                       dari total fitur, sejalan dengan tujuan reduksi dimensi.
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
    """Seleksi fitur berbasis Ant Colony Optimization dengan evaluator SVM.

    Parameters
    ----------
    n_ants : int
        Jumlah semut per iterasi (m). ACO-1 = 20, ACO-2 = 30 pada proposal.
    n_iterations : int
        Jumlah iterasi maksimum (T_max). Default 100.
    alpha : float
        Bobot pengaruh feromon pada Persamaan 1. Default 1.
    beta : float
        Bobot pengaruh informasi heuristik pada Persamaan 1. Default 2.
    rho : float
        Laju evaporasi feromon (0 < rho < 1) pada Persamaan 2. Default 0.5.
    tau0 : float
        Nilai feromon awal untuk seluruh fitur. Default 1.0.
    Q : float
        Konstanta deposit feromon pada Persamaan 3. Default 1.0.
    subset_size : int or None
        Jumlah fitur yang dipilih tiap semut. Jika None, dihitung dari subset_frac.
    subset_frac : float
        Proporsi fitur yang dipilih tiap semut bila subset_size None. Default 0.1 (10%).
    cv_folds : int
        Jumlah fold stratified cross validation untuk evaluasi fitness. Default 5.
    random_state : int or None
        Seed untuk reprodusibilitas.
    n_jobs : int
        Jumlah proses paralel saat mengevaluasi subset antar semut. Default 1.
    verbose : bool
        Cetak progres tiap iterasi.

    Attributes (setelah fit)
    ------------------------
    best_subset_ : np.ndarray
        Indeks fitur terpilih (relatif terhadap kolom X yang diberikan ke fit).
    best_score_ : float
        ROC-AUC CV terbaik yang dicapai.
    history_ : list[float]
        ROC-AUC terbaik global pada tiap iterasi (untuk kurva konvergensi).
    """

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

    # ------------------------------------------------------------------ #
    # Konstruksi solusi (Persamaan 1)
    # ------------------------------------------------------------------ #
    def _construct_subset(self, base_weights, subset_size, rng):
        """Satu semut membangun subset fitur dengan sampling tanpa pengembalian.

        base_weights[i] = tau_i^alpha * eta_i^beta (numerator Persamaan 1).
        Feasible neighborhood = fitur yang belum dipilih semut ini.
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

    # ------------------------------------------------------------------ #
    # Fungsi evaluasi (fitness): ROC-AUC rata-rata dari stratified CV
    # ------------------------------------------------------------------ #
    def _evaluate_subset(self, X, y, subset, cv_seed):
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

    # ------------------------------------------------------------------ #
    # Proses utama ACO (Algorithm 1)
    # ------------------------------------------------------------------ #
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

        # --- Inisialisasi feromon & heuristik (Algorithm 1, baris 1) ---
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

        # --- Loop iterasi (Algorithm 1, baris 2-13) ---
        for it in range(self.n_iterations):
            base_weights = (tau ** self.alpha) * (eta ** self.beta)

            # Baris 3-9: tiap semut membangun subset
            subsets = [
                self._construct_subset(base_weights, subset_size, rng)
                for _ in range(self.n_ants)
            ]

            # Baris 10: evaluasi tiap subset dengan SVM (paralel antar semut)
            cv_seed = int(rng.integers(0, 2**31 - 1))
            scores = Parallel(n_jobs=self.n_jobs)(
                delayed(self._evaluate_subset)(X, y, subset, cv_seed)
                for subset in subsets
            )
            scores = np.asarray(scores)

            # Baris 11: perbarui solusi terbaik (iterasi & global)
            iter_best = int(scores.argmax())
            iter_best_subset = subsets[iter_best]
            iter_best_score = scores[iter_best]
            if iter_best_score > best_score:
                best_score = iter_best_score
                best_subset = iter_best_subset.copy()
                no_improve = 0
            else:
                no_improve += 1

            # Baris 12: update feromon (Persamaan 2 & 3) -- elitist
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

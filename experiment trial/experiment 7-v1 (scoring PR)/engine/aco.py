"""ACO seleksi fitur, binary/variable-size."""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.svm import SVC


_MAX_ITER = 50000


def _make_evaluator(kernel):
    if kernel == "linear":
        return SVC(kernel="linear", C=1.0, class_weight="balanced", max_iter=_MAX_ITER)
    if kernel == "poly":
        return SVC(kernel="poly", C=1.0, gamma="scale", degree=3, class_weight="balanced", max_iter=_MAX_ITER)
    if kernel == "sigmoid":
        return SVC(kernel="sigmoid", C=1.0, gamma="scale", coef0=0.0, class_weight="balanced", max_iter=_MAX_ITER)
    return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", max_iter=_MAX_ITER)


class AntColonyFeatureSelector:
    def __init__(self, evaluator_kernel="rbf", n_ants=40, n_iter=100, alpha=1.0, beta=1.0,
                 rho=0.5, xi=0.1, q=1.0, tau0=1.0, w_auc=0.95, w_size=0.05,
                 prescreen_k=200, n_folds=5, patience=20, seed=42, n_jobs=-1, verbose=False):
        self.evaluator_kernel = evaluator_kernel
        self.n_ants = n_ants
        self.n_iter = n_iter
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.xi = xi
        self.q = q
        self.tau0 = tau0
        self.w_auc = w_auc
        self.w_size = w_size
        self.prescreen_k = prescreen_k
        self.n_folds = n_folds
        self.patience = patience
        self.seed = seed
        self.n_jobs = n_jobs
        self.verbose = verbose

    def _construct(self, tau_sel, tau_rej, eta, rng):
        n = eta.size
        selected = np.zeros(n, dtype=bool)
        for i in rng.permutation(n):
            appeal_sel = (tau_sel[i] ** self.alpha) * (eta[i] ** self.beta)
            appeal_rej = tau_rej[i] ** self.alpha
            p_sel = appeal_sel / (appeal_sel + appeal_rej + 1e-12)
            if rng.random() < p_sel:
                selected[i] = True
                tau_sel[i] = (1 - self.xi) * tau_sel[i] + self.xi * self.tau0
            else:
                tau_rej[i] = (1 - self.xi) * tau_rej[i] + self.xi * self.tau0
        cols = np.where(selected)[0]
        if cols.size == 0:
            cols = np.array([int(eta.argmax())])
        return cols

    def _auc(self, X, y, cols, cv_seed):
        # Metrik seleksi = PR-AUC (Average Precision) via cross_val_score + RepeatedStratifiedKFold
        # (5-fold diulang 3x = 15 nilai, dirata-rata) untuk stabilitas pada kelas minoritas.
        # Tetap memakai cross_val_score (evaluasi pra-final via CV, tidak menyentuh test).
        # Nama _auc dipertahankan; isinya kini AP.
        cv = RepeatedStratifiedKFold(n_splits=self.n_folds, n_repeats=3, random_state=cv_seed)
        return float(cross_val_score(_make_evaluator(self.evaluator_kernel), X[:, cols], y,
                                     cv=cv, scoring="average_precision", n_jobs=1).mean())

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        rng = np.random.default_rng(self.seed)

        mi_full = mutual_info_classif(X, y, discrete_features=True, random_state=self.seed)
        if self.prescreen_k is not None and self.prescreen_k < X.shape[1]:
            pool = np.argsort(mi_full)[::-1][:self.prescreen_k]
            pool.sort()
        else:
            pool = np.arange(X.shape[1])
        self.pool_ = pool
        Xp = X[:, pool]
        N = Xp.shape[1]
        mi = mi_full[pool]

        tau_sel = np.full(N, float(self.tau0))
        tau_rej = np.full(N, float(self.tau0))
        eta = (mi / mi.max() if mi.max() > 0 else mi) + 1e-4

        best_cols, best_fit, best_auc = None, -np.inf, None
        self.history_, self.history_auc_, self.history_size_ = [], [], []
        idle = 0

        cv_seed = int(rng.integers(1, 2 ** 31 - 1))

        for it in range(self.n_iter):
            colony = [self._construct(tau_sel, tau_rej, eta, rng) for _ in range(self.n_ants)]

            aucs = np.asarray(Parallel(n_jobs=self.n_jobs)(
                delayed(self._auc)(Xp, y, cols, cv_seed) for cols in colony))
            sizes = np.array([c.size for c in colony], dtype=float)
            fitness = self.w_auc * aucs + self.w_size * (1.0 - sizes / N)

            top = int(fitness.argmax())
            if fitness[top] > best_fit:
                best_fit = float(fitness[top])
                best_cols = colony[top].copy()
                best_auc = float(aucs[top])
                idle = 0
            else:
                idle += 1

            tau_sel *= (1 - self.rho)
            tau_rej *= (1 - self.rho)
            sel_mask = np.zeros(N, dtype=bool)
            sel_mask[colony[top]] = True
            tau_sel[sel_mask] += self.q
            tau_rej[~sel_mask] += self.q

            self.history_.append(best_fit)
            self.history_auc_.append(best_auc)
            self.history_size_.append(int(best_cols.size))
            if self.verbose:
                print(f"  iter {it + 1:3d}/{self.n_iter} | fitness {best_fit:.4f} | "
                      f"AP {best_auc:.4f} | |S|={best_cols.size}")

            if self.patience and idle >= self.patience:
                if self.verbose:
                    print(f"  >> early stop @ iter {it + 1} (stagnan {self.patience} iterasi)")
                break

        self.best_subset_ = np.sort(pool[best_cols])
        self.best_score_ = best_auc
        self.best_fitness_ = best_fit
        self.subset_size_ = int(best_cols.size)
        self.n_iter_run_ = len(self.history_)
        return self

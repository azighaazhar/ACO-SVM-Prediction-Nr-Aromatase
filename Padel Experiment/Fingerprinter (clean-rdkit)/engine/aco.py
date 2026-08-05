"""Seleksi fitur Ant Colony Optimization — konstruksi binary / variable-size.

Karakteristik mesin (berbeda dari ACO fixed-size pada umumnya):

1. **Konstruksi variable-size (binary inclusion).** Tiap fitur diputuskan sendiri-sendiri
   "ikut / tidak ikut" oleh tiap semut, memakai feromon DUA-TRACK: `tau_sel` (daya tarik
   memilih) & `tau_rej` (daya tarik menolak). Ukuran subset jadi berbeda-beda antar semut
   dan MUNCUL sendiri (bukan ditentukan `subset_frac` di depan). Ini syarat agar penalti
   jumlah fitur di fitness beneran berpengaruh.

2. **Fitness sadar-ukuran (parsimoni).**
       fitness = w_auc * AUC + w_size * (1 - |S| / N)
   AUC = rata-rata ROC-AUC 5-fold CV (evaluator SVM). Subset kecil dengan performa hampir
   setara jadi menang atas subset besar. (Pakai AUC, bukan accuracy: dataset imbalance ~4,5%
   aktif -> accuracy menyesatkan.)

3. **Local pheromone update (Ant Colony System).** Begitu satu semut memutuskan satu fitur,
   feromon track terkait langsung didekay ke `tau0`: tau = (1-xi)*tau + xi*tau0. Efeknya
   semut berikutnya dalam iterasi yang sama melihat peta yang sedikit berubah -> kandidat
   subset lebih variatif. Konsekuensi: konstruksi semut jadi SEKUENSIAL (bukan paralel),
   tapi evaluasi fitness (bagian mahal: SVM+CV) tetap paralel.

Catatan (pra-saring MI). Fingerprint punya 1022 bit; bila ACO dibiarkan pada seluruh bit,
heuristik MI (eta^beta) terlalu mendominasi konstruksi sehingga koloni mengunci subset
MI-teratas sejak iterasi-1 dan feromon tak pernah bekerja (kurva konvergensi datar).
Karena itu disediakan `prescreen_k`: saring dulu ke K fitur ber-MI tertinggi (filter),
baru ACO (wrapper) mencari kombinasi di dalamnya. Di pool tersaring, MI antar-fitur relatif
seimbang -> FEROMON jadi penentu utama -> ACO benar-benar mengeksplorasi & konvergen,
ukuran subset tetap ringkas (terbukti di smoketest: AUC naik sambil |S| turun).

Evaluator kernel bisa dipilih (rbf / poly / linear / sigmoid).
"""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC


_MAX_ITER = 50000   # batas solver: cegah fit sigmoid (non-PSD) berputar lama


def _make_evaluator(kernel):
    """SVM evaluator sesuai kernel (parameter default, class_weight balanced)."""
    if kernel == "linear":
        return SVC(kernel="linear", C=1.0, class_weight="balanced", max_iter=_MAX_ITER)
    if kernel == "poly":
        return SVC(kernel="poly", C=1.0, gamma="scale", degree=3, class_weight="balanced", max_iter=_MAX_ITER)
    if kernel == "sigmoid":
        return SVC(kernel="sigmoid", C=1.0, gamma="scale", coef0=0.0, class_weight="balanced", max_iter=_MAX_ITER)
    return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", max_iter=_MAX_ITER)


class AntColonyFeatureSelector:
    """ACO binary/variable-size dengan local pheromone update & fitness sadar-ukuran.

    Parameters
    ----------
    evaluator_kernel : {"rbf","poly","linear","sigmoid"}
        Kernel SVM yang dipakai menilai subset (fitness).
    n_ants, n_iter : int
        Jumlah semut per iterasi & iterasi maksimum.
    alpha, beta : float
        Bobot feromon vs heuristik (mutual information) saat memutuskan tiap fitur.
    rho : float
        Evaporasi feromon GLOBAL (akhir iterasi).
    xi : float
        Koefisien LOCAL update (ACS), umumnya kecil (~0,1).
    q, tau0 : float
        Konstanta deposit & feromon awal.
    w_auc, w_size : float
        Bobot fitness: performa (AUC) vs parsimoni (1 - |S|/N).
    prescreen_k : int | None
        Pra-saring MI top-K sebelum ACO. Membuat feromon (bukan heuristik) jadi penentu
        utama sehingga ACO benar-benar mengeksplorasi & konvergen (tanpa ini kurva datar).
        None = pakai semua fitur.
    n_folds, patience, seed, n_jobs, verbose : lihat kode.

    Attributes (setelah fit)
    ------------------------
    best_subset_ : np.ndarray   indeks fitur terpilih
    best_score_  : float        AUC CV dari subset terbaik (buat pelaporan)
    best_fitness_: float        nilai fitness gabungan terbaik
    subset_size_ : int
    history_, history_auc_, history_size_ : list  (jejak per iterasi, buat kurva)
    """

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
        self.prescreen_k = prescreen_k     # pra-saring MI top-K sblm ACO (None=pakai semua)
        self.n_folds = n_folds
        self.patience = patience
        self.seed = seed
        self.n_jobs = n_jobs
        self.verbose = verbose

    # --- konstruksi 1 semut: keputusan per-fitur + local update (SEKUENSIAL) ---
    def _construct(self, tau_sel, tau_rej, eta, rng):
        n = eta.size
        selected = np.zeros(n, dtype=bool)
        for i in rng.permutation(n):                     # urutan acak tiap semut
            appeal_sel = (tau_sel[i] ** self.alpha) * (eta[i] ** self.beta)
            appeal_rej = tau_rej[i] ** self.alpha
            p_sel = appeal_sel / (appeal_sel + appeal_rej + 1e-12)
            if rng.random() < p_sel:
                selected[i] = True
                tau_sel[i] = (1 - self.xi) * tau_sel[i] + self.xi * self.tau0   # local update
            else:
                tau_rej[i] = (1 - self.xi) * tau_rej[i] + self.xi * self.tau0
        cols = np.where(selected)[0]
        if cols.size == 0:                               # safeguard: minimal 1 fitur
            cols = np.array([int(eta.argmax())])
        return cols

    # --- fitness: rata-rata ROC-AUC stratified k-fold (bagian mahal, diparalelkan) ---
    def _auc(self, X, y, cols, cv_seed):
        cv = StratifiedKFold(self.n_folds, shuffle=True, random_state=cv_seed)
        return float(cross_val_score(_make_evaluator(self.evaluator_kernel), X[:, cols], y,
                                     cv=cv, scoring="roc_auc", n_jobs=1).mean())

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        rng = np.random.default_rng(self.seed)

        # --- pra-saring MI top-K (filter) sebelum ACO (wrapper) ---
        # Alasan: tanpa pra-saring, heuristik MI (eta^beta) sangat mendominasi konstruksi
        # sehingga koloni langsung mengunci subset MI-teratas di iterasi-1 dan feromon tak
        # pernah bekerja (kurva konvergensi datar). Dengan menyaring ke K fitur ber-MI
        # tertinggi (yang MI-nya relatif seimbang), FEROMON jadi penentu utama -> ACO benar2
        # mengeksplorasi kombinasi & konvergen, sementara ukuran subset tetap ringkas.
        # fingerprint = bit biner -> discrete_features=True (cepat & tepat).
        mi_full = mutual_info_classif(X, y, discrete_features=True, random_state=self.seed)
        if self.prescreen_k is not None and self.prescreen_k < X.shape[1]:
            pool = np.argsort(mi_full)[::-1][:self.prescreen_k]
            pool.sort()
        else:
            pool = np.arange(X.shape[1])
        self.pool_ = pool                       # indeks fitur (ruang asal) yang masuk ACO
        Xp = X[:, pool]
        N = Xp.shape[1]
        mi = mi_full[pool]

        tau_sel = np.full(N, float(self.tau0))
        tau_rej = np.full(N, float(self.tau0))
        eta = (mi / mi.max() if mi.max() > 0 else mi) + 1e-4

        best_cols, best_fit, best_auc = None, -np.inf, None
        self.history_, self.history_auc_, self.history_size_ = [], [], []
        idle = 0

        # CV seed DITETAPKAN sekali: fitness subset komparabel antar-iterasi -> kurva
        # konvergensi bermakna (bukan noise fold yang beda tiap iterasi).
        cv_seed = int(rng.integers(1, 2 ** 31 - 1))

        for it in range(self.n_iter):
            # 1) konstruksi semut sekuensial (local update mengubah tau secara live)
            colony = [self._construct(tau_sel, tau_rej, eta, rng) for _ in range(self.n_ants)]

            # 2) evaluasi fitness (paralel) — pada ruang tersaring Xp
            aucs = np.asarray(Parallel(n_jobs=self.n_jobs)(
                delayed(self._auc)(Xp, y, cols, cv_seed) for cols in colony))
            sizes = np.array([c.size for c in colony], dtype=float)
            fitness = self.w_auc * aucs + self.w_size * (1.0 - sizes / N)

            # 3) semut terbaik iterasi
            top = int(fitness.argmax())
            if fitness[top] > best_fit:
                best_fit = float(fitness[top])
                best_cols = colony[top].copy()
                best_auc = float(aucs[top])
                idle = 0
            else:
                idle += 1

            # 4) update feromon GLOBAL elitist (2 track): evaporasi + deposit semut terbaik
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
                      f"AUC {best_auc:.4f} | |S|={best_cols.size}")

            if self.patience and idle >= self.patience:
                if self.verbose:
                    print(f"  >> early stop @ iter {it + 1} (stagnan {self.patience} iterasi)")
                break

        # petakan indeks subset dari ruang tersaring (Xp) kembali ke ruang fitur asal
        self.best_subset_ = np.sort(pool[best_cols])
        self.best_score_ = best_auc
        self.best_fitness_ = best_fit
        self.subset_size_ = int(best_cols.size)
        self.n_iter_run_ = len(self.history_)
        return self

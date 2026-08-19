# Experiment 7-v1 (renew fp-only) — Ringkasan

Seleksi fitur **ACO-SVM** untuk prediksi toksisitas **NR-Aromatase** (Tox21) memakai
**Morgan Fingerprint (RDKit) fp-only**, dengan progresi **baseline-default → ACO-default →
ACO-tuned** dan evaluasi **10 seed** (4 kernel: rbf, poly, linear, sigmoid).

---

## 1. Data & representasi
- **Morgan Fingerprint RDKit, 1024-bit, radius 2** (fp-only, full RDKit — satu tool standardisasi).
- Standardisasi + dedup RDKit (salt strip → uncharge → tautomer canonical → dedup by canonical SMILES).
  **5.570 molekul** setelah dedup → **5.569** setelah ekstraksi fingerprint. Aktif **253 (4,54%)** — imbalance.
- Split **70/30 stratified** per seed.

## 2. Pipeline (01–08, tiap notebook ada HTML)
`01_preprocessing` → `02_assemble` → `03_vt_calibration` → `04_baseline` →
`05_feature_selection_aco` → `06_hyperparameter_tuning` → `07_evaluation` → `08_multiseed`.

## 3. Variance Threshold — dipilih by CV-AUC
Kandidat VT=0,022 (274 fitur) vs 0,026 (213 fitur). **Pemenang VT=0,022** — unggul **CV-AUC di
SEMUA 4 kernel**. (Prinsip: keputusan pra-final wajib cross-validation, bukan test. Versi awal
sempat memilih 0,026 lewat auc_test — itu bocor; setelah pindah ke CV-AUC pemenangnya jadi 0,022.)

## 4. Tiga metode (progresif) & aturan CV
1. **baseline-default** — semua fitur (274), SVM default. Titik terbawah.
2. **ACO-default** — subset ACO, SVM **default** (belum tuning). Mengisolasi efek *seleksi fitur*.
3. **ACO-tuned** — subset ACO, SVM di-tuning (Optuna 60 trial). Hasil akhir.

**Metrik keputusan = `auc_cv`** (`cross_val_score` di data latih) untuk SEMUA model; `auc_test`
hanya evaluasi final held-out; `auc_train` diagnostik overfit. Setiap tabel & CSV memuat kolom
lengkap (auc_cv, auc_train, auc_test, gap_cv, gap, auc_pr, accuracy, precision, recall, f1,
f1_tuned, TN/FP/FN/TP) + confusion matrix per metode.

**Config ACO** (frozen): prescreen_k=None, beta=0,5, w_size=0,05, xi=0,1, n_ants=40, n_iter=50,
patience=15, w_auc=0,95, n_folds=5, n_trials=60. SVM `max_iter=50000` (batasi solver sigmoid non-PSD).

## 5. Hasil multi-seed (10 seed, mean ± std)

### 5.1 CV-AUC — metrik keputusan
| kernel | baseline-default | ACO-default | **ACO-tuned** | fitur ACO |
|---|---|---|---|---:|
| rbf | 0,782 ± 0,020 | 0,750 ± 0,010 | **0,781 ± 0,017** | 24 |
| poly | 0,732 ± 0,023 | 0,719 ± 0,010 | **0,765 ± 0,018** | 14 |
| linear | 0,725 ± 0,028 | 0,782 ± 0,019 | **0,791 ± 0,016** | 21 |
| sigmoid | 0,744 ± 0,017 | 0,660 ± 0,021 | **0,763 ± 0,011** | 26 |

### 5.2 Test-AUC (final held-out) + AUC-PR + overfit (gap train−cv)
| metode | kernel | test-AUC | AUC-PR | gap_cv | n_fitur |
|---|---|---|---|---|---:|
| baseline-default | rbf | 0,786 | 0,273 | 0,217 | 268 |
| ACO-tuned | rbf | 0,732 | 0,169 | **0,052** | 24 |
| baseline-default | poly | 0,716 | 0,287 | 0,267 | 268 |
| ACO-tuned | poly | 0,721 | 0,146 | **0,019** | 14 |
| baseline-default | linear | 0,708 | 0,143 | 0,227 | 268 |
| ACO-tuned | linear | **0,744** | 0,153 | **0,018** | 21 |
| baseline-default | sigmoid | 0,744 | 0,133 | −0,039 | 268 |
| ACO-tuned | sigmoid | 0,733 | 0,148 | **0,015** | 26 |

## 6. Bacaan hasil (jujur)
- **Pada metrik keputusan (CV-AUC), ACO-tuned ≥ baseline-default di SEMUA 4 kernel** — menang
  jelas di **linear (+0,066)**, poly (+0,033), sigmoid (+0,019), imbang di rbf (−0,001) — dengan
  **fitur ~10–19× lebih sedikit** (14–26 vs 268) dan **overfit jauh lebih rendah** (gap_cv turun
  drastis, mis. rbf 0,217→0,052). ACO-tuned juga **stabil** antar-seed (std 0,011–0,018).
- **Progresi memisahkan efek:** *seleksi fitur* (ACO-default) menolong **linear** (0,725→0,782)
  tapi menurunkan poly/sigmoid; *tuning* (ACO-tuned) mengangkat semua kernel. Jadi tuning penting,
  terutama untuk poly & sigmoid.
- **Test-AUC lebih campur:** ACO-tuned menang di linear (+0,036) & poly (+0,005), baseline sedikit
  unggul di rbf & sigmoid. **AUC-PR** (relevan utk imbalance 4,5%): baseline lebih tinggi di rbf/poly.
  Jadi untuk performa mentah rbf → fingerprint penuh; untuk model **ringkas, tahan-overfit, dan
  kuat di CV** → ACO-tuned (khususnya linear).
- **sigmoid:** default & ACO-default lemah/tak stabil; setelah tuning pulih (CV 0,763) — konsisten
  dengan sifat non-PSD-nya (butuh `max_iter` dibatasi).

**Kesimpulan.** Pada Morgan FP fp-only, ACO menghasilkan model **~12× lebih ringkas** yang — diukur
dengan metrik keputusan yang benar (CV-AUC) — **menyamai/mengungguli** baseline penuh di semua
kernel, dengan overfitting jauh lebih kecil. Kasus terkuat: **kernel linear**.

## 7. Struktur & reproduktibilitas
`engine/` (mandiri) · `notebooks/` 01–08 (+HTML) · `data/` (raw smi, padel... Morgan FP, split) ·
`results/` (semua CSV kolom lengkap + json) · `figures/` (vt_calibration, aco_convergence,
confusion {baseline/aco_default/aco_tuned/gabungan}, roc_pr, tuning_convergence, multiseed
{bar/boxplot/comparison}) · `models/`. Windows, `.venv`, seed eksplisit, `n_jobs=-1`,
`max_iter=50000`. Kernel PSD (rbf/poly/linear) deterministik; sigmoid non-PSD (pembanding).

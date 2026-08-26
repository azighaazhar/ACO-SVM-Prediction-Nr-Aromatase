# Experiment 7-v1 (scoring PR) — Ringkasan

> **Status: rencana / belum dijalankan.** Folder ini salinan identik dari variant ROC-AUC
> (`experiment 7-v1 (renew fp-only)`); metrik optimasi akan diganti ke **PR-AUC (Average Precision)**.
> Bagian **Hasil** diisi setelah eksekusi. Angka pembanding di bawah berasal dari **variant ROC-AUC**
> (bukan hasil variant ini).

Seleksi fitur **ACO-SVM** untuk prediksi toksisitas **NR-Aromatase** (Tox21) memakai **Morgan
Fingerprint (RDKit) fp-only**, dengan **metrik optimasi PR-AUC (AP)** menggantikan ROC-AUC.
Perbandingan terhadap variant ROC-AUC menjadikan eksperimen ini sebuah **studi ablation metrik**.

---

## 1. Latar & motivasi
- Data timpang: **5.569 molekul, 253 aktif (4,54%)** → **PR-AUC** metrik paling relevan untuk kelas minoritas.
- Di variant ROC-AUC, PR-AUC rendah dan **ACO-tuned justru lebih rendah dari baseline-default** —
  wajar, karena ACO & tuning di sana dioptimasi untuk ROC-AUC, bukan PR-AUC.
- **Hipotesis:** dengan menjadikan PR-AUC sebagai target optimasi (ditemani stabilisasi), ACO-tuned
  dapat menutup / membalik selisih PR-AUC tersebut.

**Pembanding (PR-AUC / AP, mean 10 seed, dari variant ROC-AUC — yang ingin dilampaui):**

| kernel | baseline-default | ACO-default | ACO-tuned |
|---|---|---|---|
| rbf | 0,273 | 0,155 | 0,169 |
| poly | 0,287 | 0,145 | 0,146 |
| linear | 0,143 | 0,155 | 0,153 |
| sigmoid | 0,133 | 0,078 | 0,148 |

*(Lantai PR-AUC "no-skill" = prevalensi = 0,045.)*

## 2. Yang berubah vs variant ROC-AUC
- **Metrik optimasi** `roc_auc` → **`average_precision`** di dua tempat: fitness ACO
  (`engine/aco.py`) dan tuning Optuna (`engine/tuning.py`).
- **Estimasi AP stabil — `cross_val_score` + `RepeatedStratifiedKFold` (5-fold × 3)**: dengan ~35
  aktif per fold, AP per-fold *noisy*; mengulang 5-fold 3× (15 nilai, dirata-rata) meredam noise —
  tetap memakai `cross_val_score` (evaluasi pra-final via cross-validation, bukan test).
- Semua elemen lain **identik**: data, split, seed, **VT=0,022 (274 fitur)**, config ACO,
  term parsimoni (0,05), `class_weight="balanced"`, progresi 3 metode, kolom lengkap + confusion.

## 3. Ditunda (Level 2, bila perlu)
- Objective gabungan `0,7·AP + 0,3·ROC-AUC` (menjaga kelas mayoritas).
- RepeatedStratifiedKFold; uji Wilcoxon antar-seed + bootstrap CI.

## 4. Pipeline
`01_preprocessing` → `02_assemble` → `03_vt_calibration` → `04_baseline` (dipakai apa adanya) →
**`05_feature_selection_aco` → `06_hyperparameter_tuning` → `07_evaluation` → `08_multiseed`**
(dijalankan ulang untuk metrik PR).

---

## 5. Hasil (PR-AUC scoring) — *diisi setelah eksekusi*

_Belum ada. Setelah notebook 05–08 selesai, isi di sini:_
- Tabel 10-seed (mean ± std) untuk PR-AUC, ROC-AUC, accuracy, recall, gap, n_fitur per metode & kernel.
- **Perbandingan ROC-AUC-scoring vs PR-AUC-scoring** (ablation): apakah ACO-tuned menutup/membalik
  selisih PR-AUC; efek terhadap ROC-AUC & spesifisitas (trade-off); stabilitas antar-seed (std).

## 6. Struktur & reproduktibilitas
`engine/` (aco/tuning diubah ke AP + RepeatedStratifiedKFold via cross_val_score) · `notebooks/` 01–08 · `data/` (identik variant ROC) ·
`results/` · `figures/` · `models/`. Windows, seed eksplisit, `n_jobs=-1`, `max_iter=50000`.
Kernel PSD (rbf/poly/linear) deterministik; sigmoid non-PSD (pembanding).

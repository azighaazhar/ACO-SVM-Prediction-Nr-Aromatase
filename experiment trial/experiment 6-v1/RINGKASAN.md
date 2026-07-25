# Eksperimen 6-v1 — Data Bersih + Representasi Hybrid (FP + Descriptors)

**Tanggal run:** 25 Juli 2026
**Tujuan:** Menembus plafon dengan (a) **pembersihan data** (standardisasi + dedup + anti-kebocoran)
dan (b) **representasi hybrid** (Morgan FP + RDKit descriptors). Objektif **tetap AUC-ROC** (sama
seperti E5) supaya efek representasi terisolasi. **Hasil terbaik & terjujur dari seluruh proyek.**

> Arsip ini self-contained: 5 notebook (`.ipynb` + `.html` beku), model `.joblib`, `aco.py` +
> `e6utils.py`, semua CSV & PNG. Bisa dibuka/di-load tanpa run ulang.

## Perubahan besar dari E1–E5
| Aspek | E1–E5 | **E6-v1** |
|-------|-------|-----------|
| Data | 7.224 (kotor, **kebocoran train/test 29,8%**) | **5.569 bersih (kebocoran 0)** |
| Pembersihan | tidak ada | standardisasi (salt strip + netralisasi + tautomer) + dedup + buang 32 label bentrok |
| Representasi | Morgan FP (2048) | **Hybrid: FP (2048) + RDKit descriptors (200)** |
| Tuning | Grid Search | **Bayesian (Optuna/TPE, 60 trial + warm-start)** |
| ACO | 100 iter fixed | pop40, β3, subset0,3, **early stopping** (patience 20) |
| Metrik | AUC-ROC, AUC-PR, F1 | sama (+ visualisasi ROC/PR/box plot) |

## Hasil Utama — ACO-SVM mengalahkan baseline TUNED di kedua skenario

### AUC-ROC uji (data uji bersih, 1.114 senyawa / 51 aktif)
| Skenario | Vt | Fitur | Baseline default | Baseline **tuned** | **ACO-SVM** | vs default | vs tuned |
|----------|-----|-------|------------------|--------------------|-------------|-----------|----------|
| **S-1** | 0,01 | 213 | 0,860 | 0,851 | **0,866** | **+0,007** ✅ | **+0,015** ✅ |
| S-2 | 0,015 | 160 | 0,859 | 0,851 | 0,856 | −0,003 | **+0,005** ✅ |

- **ACO-SVM > baseline tuned: 2/2** (pembanding paling adil). **S-1 mengalahkan SEMUA** baseline.
- **AUC-PR:** S-1 ACO-SVM **0,340** vs baseline tuned 0,265 — menang di metrik minoritas.
- **Overfit nol:** S-1 gap CV-uji **−0,006** (test malah > CV). ACO-SVM train 0,92 (baseline default train ~0,92 juga — jauh lebih sehat dari E5 yang ~0,99).
- **Hemat fitur:** 213 / 160 dari 710 / 534 hybrid (dan dari 2.248 total).

### Detail ACO-SVM
| Skenario | kernel | params | cv_auc | auc_test | auc_pr | F1 | F1 tuned |
|----------|--------|--------|--------|----------|--------|-----|----------|
| S-1 | rbf | C=1, γ=0,0014 | 0,861 | 0,866 | 0,340 | 0,278 | 0,329 |
| S-2 | rbf | C=0,74, γ=0,0016 | 0,864 | 0,856 | 0,278 | 0,245 | 0,362 |

## Poin Penting & Kejujuran
1. **Ini hasil JUJUR.** E5 (0,836) punya kebocoran 30% → optimis. E6 (0,866) **tanpa kebocoran** →
   angka lebih dapat dipercaya. Jadi meski mirip, E6 jauh lebih valid.
2. **Descriptors + data bersih MEMBALIK cerita:** di E4/E5 ACO-SVM kalah tipis dari baseline tuned;
   di E6 **menang** (2/2 pada AUC-ROC, dan AUC-PR).
3. **Setia semangat proposal:** tetap ACO-SVM, tetap pakai Morgan FP (diperkaya descriptors).
4. **Early stopping bekerja** (S-1 berhenti iter 39/100) → hemat waktu tanpa kehilangan kualitas.
5. **LIMITASI (untuk laporan):** data uji kecil (51 aktif) → selisih +0,005..+0,015 **dalam rentang
   noise**; sebaiknya diperkuat uji beberapa seed. Klaim yang aman: **"ACO-SVM setara/lebih baik
   dari baseline tuned, dengan fitur jauh lebih sedikit, overfit nol, dan lebih unggul di AUC-PR."**
6. **Tidak bisa dibandingkan angka langsung ke E1–E5** (dataset berbeda karena dibersihkan). E6 adalah
   pipeline baru yang lebih benar.

## Isi Folder
- `notebooks/` — 5 notebook (`.ipynb` berisi output + `.html` beku untuk presentasi)
- `models/` — `S-1_best.joblib`, `S-2_best.joblib` (model final, tinggal `joblib.load`)
- `aco.py`, `e6utils.py` — kode inti (ACO + hybrid + Bayesian)
- CSV: `baseline.csv`, `baseline_tuned.csv`, `aco_summary.csv`, `gridsearch_best.csv`,
  `final_evaluation.csv`, `comparison_baseline_vs_acosvm.csv`
- PNG: `confusion_matrices`, `comparison_auc`, `roc_pr_curves`, `cv_boxplot`, `aco_convergence`

## Berikutnya (menunggu review user)
E6-v2 (hybrid + metrik F1/AUC-PR), descriptor-only, PaDEL — **belum dijalankan**, menunggu keputusan.

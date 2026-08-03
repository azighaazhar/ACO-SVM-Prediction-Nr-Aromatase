# Fingerprinter (clean-rdkit) — Ringkasan

Eksperimen ACO-SVM dengan **PaDEL Fingerprinter (1024-bit, depth 8)** pada data bersih,
tapi **standardisasi + dedup pakai RDKit** (varian "RDKit-first"). RDKit men-standardisasi
(salt strip + netralisasi + kanonik tautomer) & dedup **by canonical SMILES**, lalu PaDEL
(standardisasi OFF) hanya menghitung fingerprint. Engine & notebook **ditulis mandiri**
(bukan salinan). Tujuan: **apple-to-apple dengan E6** (himpunan molekul identik).

## Dataset — IDENTIK dengan E6
- **5.570 molekul** (standardisasi RDKit = sama seperti E6 clean 5.569) | aktif **253 (4,54%)**
- Split stratified 80/20: latih **4.456** / uji **1.114**
- Perbandingan ke E6 jadi adil: **cuma representasi fitur yang beda.**

## Metode (parameter E5/E6, implementasi mandiri)
VT 0,01 (S-1, 1022 fitur) · ACO pop40 β3 α1 ρ0,5 subset_frac **sweep {0,15;0,3}** ·
Bayesian 60 trial · 5-fold StratifiedKFold · max_iter −1 · n_jobs −1 · diagnostik auc_train/gap.

## Hasil

| Model | Fitur | Kernel | AUC uji | AUC-PR | gap_train_test | F1 tuned |
|-------|-------|--------|---------|--------|----------------|----------|
| Baseline default | 1022 | rbf | 0,859 | 0,299 | 0,140 | 0,367 |
| **Baseline tuned** | 1022 | rbf | **0,860** | 0,304 | 0,067 | 0,350 |
| ACO-SVM frac0,15 | 153 | rbf | 0,839 | 0,311 | 0,120 | 0,423 |
| ACO-SVM frac0,3 | 307 | rbf | 0,840 | 0,294 | 0,110 | 0,376 |

**Temuan jujur:** di data RDKit-clean ini, **ACO-SVM (0,840) TIDAK mengalahkan baseline (0,860)**
pada AUC-ROC (−0,02). Seleksi fitur memangkas 1022→307 tapi tidak menaikkan performa di sini.
AUC-PR: frac0,15 (0,311) sedikit di atas baseline tuned (0,304); frac0,3 (0,294) sedikit di bawah.
Semua kernel **rbf → deterministik/reproducible** (tidak ada isu sigmoid seperti clean-PaDEL).

## Perbandingan 3-arah ke E6 (adil — himpunan molekul SAMA, standardisasi RDKit)

| Representasi | Baseline tuned | ACO-SVM (AUC) | AUC-PR |
|--------------|----------------|---------------|--------|
| Morgan FP (E6-v3, fp-only) | – | 0,811 | 0,233 |
| **PaDEL FP (clean-rdkit, fp-only)** | **0,860** | 0,840 | ~0,31 |
| RDKit hybrid (E6-v1) | 0,851 | 0,866 | 0,340 |

**Temuan besar:**
1. **PaDEL fingerprint > Morgan fingerprint** (fp-only): ACO-SVM 0,840 vs 0,811, AUC-PR juga lebih baik.
2. **PaDEL fingerprint baseline (0,860) hampir setara E6-v1 HYBRID (0,866)** — padahal hybrid punya
   descriptor kontinu. Artinya **fingerprint PaDEL sangat informatif**.
3. Tapi **ACO feature selection tidak membantu** di representasi ini (baseline penuh sudah kuat) —
   beda dari E6 & clean-PaDEL yang ACO-nya menang.

## Perbandingan ke clean-PaDEL (efek tool standardisasi)
| | Standardisasi | Molekul | Baseline tuned | ACO-SVM |
|---|---|---|---|---|
| clean-PaDEL | PaDEL | 5.318 | 0,807 (sigmoid) | 0,819 (menang) |
| **clean-rdkit** | RDKit | 5.570 | 0,860 (rbf) | 0,840 (kalah) |

Standardisasi RDKit menghasilkan baseline yang jauh lebih kuat (0,860 vs 0,807) & semua rbf
(reproducible). Ceritanya jadi beda: di RDKit-clean, baseline penuh yang terbaik.

## Catatan
- Model utama semua **rbf → deterministik** ✅ (nb01 juga deterministik).
- Angka clean-rdkit bisa dibandingkan **langsung** ke E6 (molekul sama); clean-PaDEL tidak.

## Berikutnya (ide)
- **Hybrid PaDEL** (fingerprint + descriptor PaDEL) — karena fingerprint PaDEL saja sudah ~hybrid E6,
  menambah descriptor berpotensi **menembus E6-v1 (0,866)**.
- Varian scoring **AUC-PR**.

## Struktur folder
```
notebooks/  01 preprocessing(RDKit) · 02 assemble · 03 baseline · 04 aco · 05 tuning · 06 evaluation (+ .html)
engine/     aco.py, tuning.py, evaluation.py, features.py  (mandiri, fresh)
data/       input_smi/ · padel_output/ · clean_molecules.csv · processed/{features,split,aco_subset}
results/    baseline, aco_summary, bayesian_best, final_evaluation, comparison (CSV)
figures/    aco_convergence, roc_pr_curves, confusion_matrix, comparison_auc (PNG)
models/     S-1_frac0.15_best.joblib, S-1_frac0.3_best.joblib
```

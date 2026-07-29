# Fingerprinter (clean) — Ringkasan

Eksperimen ACO-SVM dengan **PaDEL Fingerprinter (CDK, 1024-bit, search depth 8)** pada
**data BERSIH**. Pendekatan **PaDEL-first**: PaDEL men-standardisasi struktur (salt strip +
tautomer + aromaticity) lalu menghitung fingerprint, kemudian **deduplikasi di pandas**.
Mengikuti **parameter** E5/E6, tapi seluruh `engine/` & notebook **ditulis mandiri** (bukan
salinan dari eksperimen lain).

## Dataset
- **5.318 molekul** (dari 7.226 → PaDEL standardisasi → dedup buang duplikat + label bentrok)
- 1024-bit fingerprint | aktif **262 (4,93%)**
- Split stratified 80/20: latih **4.254** / uji **1.064** (dedup sebelum split → kebocoran 0)

## Metode (parameter E5/E6, implementasi mandiri)
- Variance Threshold **0,01** (1 skenario S-1 → 1022 fitur)
- ACO: pop **40**, β **3**, α **1**, ρ **0,5**, maks 100 iter (patience 20), fitness ROC-AUC **5-fold StratifiedKFold**
- **Sweep subset_frac {0,15 ; 0,3}**
- Tuning **Bayesian (Optuna, 60 trial)** · **SVC max_iter −1** (konvergen penuh, Windows) · **n_jobs −1**
- Tanpa StandardScaler (fingerprint biner) · diagnostik **auc_train + gap_train_test + gap_cv_test**

## Hasil

| Model | Fitur | Kernel | AUC uji | AUC-PR | gap_train_test | gap_cv_test | F1 tuned |
|-------|-------|--------|---------|--------|----------------|-------------|----------|
| Baseline default | 1022 | rbf | 0,817 | 0,338 | 0,180 | – | 0,367 |
| Baseline tuned | 1022 | sigmoid | 0,807 | 0,215 | 0,088 | −0,022 | 0,311 |
| ACO-SVM frac0,15 | 153 | rbf | 0,805 | 0,374 | 0,165 | −0,002 | 0,407 |
| **ACO-SVM frac0,3** | **307** | **rbf** | **0,819** | **0,400** | 0,131 | −0,022 | 0,417 |

**Model terbaik = ACO-SVM frac0,3 (rbf, 307 fitur):**
- ✅ Menang vs baseline default (+0,003 AUC) & baseline tuned (+0,012 AUC)
- ✅ **Menang telak AUC-PR** (0,400 vs baseline tuned 0,215; vs default 0,338) — metrik paling relevan kelas minoritas
- ✅ Fitur **70% lebih sedikit** (307 vs 1022) & overfit lebih rendah (gap 0,131 vs default 0,180)

## Perbandingan ke E6 (RDKit) — kasar, dataset tak identik

| Eksperimen | Representasi | AUC | AUC-PR |
|------------|--------------|-----|--------|
| E6-v3 (RDKit Morgan, fp-only) | fingerprint biner | 0,811 | 0,233 |
| **PaDEL (fp-only, clean)** | fingerprint biner | **0,819** | **0,400** |
| E6-v1 (RDKit hybrid) | FP + descriptor | 0,866 | 0,340 |

- **PaDEL fingerprint > Morgan fingerprint** (fp-only): AUC 0,819 vs 0,811, dan **AUC-PR jauh lebih baik** (0,400 vs 0,233).
- Masih **di bawah E6-v1 hybrid** (0,866) di AUC-ROC — wajar, hybrid punya descriptor kontinu.
- ⚠️ **Tidak apple-to-apple**: himpunan molekul beda (PaDEL 5.318 vs E6 5.569) karena standardisasi PaDEL ≠ RDKit.

## Catatan kernel & reproducibility
- **ACO-SVM (model utama) = rbf → deterministik, reproducible.** ✅
- **Baseline tuned = sigmoid**. Kernel sigmoid **tidak positive semi-definite** → solusi SVM non-konveks → **hasil bisa geser antar-run** (mis. 0,785 vs 0,807). Ini **bukan bug pipeline** (nb01 terbukti deterministik: hash X identik) — sifat matematis sigmoid. Karena hanya di baseline (bukan model utama), tidak memengaruhi kesimpulan.
- Sama seperti E6-v3 (Morgan fp-only) yang juga sigmoid — fingerprint biner cenderung memilih sigmoid saat tuning.

## Berikutnya (ide)
- Varian **standardisasi RDKit** (himpunan molekul identik E6 → perbandingan paling adil).
- Varian scoring **AUC-PR** (fitness ACO + tuning) — headline imbalanced.
- **Hybrid PaDEL** (fingerprint + descriptor PaDEL) — berpotensi menembus E6-v1 (0,866).

## Struktur folder
```
notebooks/   01_preprocessing .. 05_evaluation (+ .html)
engine/      aco.py, tuning.py, evaluation.py, features.py  (mandiri, fresh)
data/        input_smi/ · padel_output/ · processed/{features,split,aco_subset}
results/     baseline, aco_summary, bayesian_best, final_evaluation, comparison (CSV)
figures/     aco_convergence, roc_pr_curves, confusion_matrix, comparison_auc (PNG)
models/      S-1_frac0.15_best.joblib, S-1_frac0.3_best.joblib
```

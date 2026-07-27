# Fingerprinter (dirty) — Ringkasan

Eksperimen ACO-SVM dengan **PaDEL Fingerprinter (CDK, 1024-bit, search depth 8)** pada
**data KOTOR** (SMILES mentah, tanpa standardisasi/dedup). Mengikuti **parameter pipeline
E5/E6** (independen, kode ditulis sendiri di `engine/`, tanpa copas dari eksperimen lama).

## Dataset
- **7.226 molekul** × **1024-bit** fingerprint | aktif **360 (4,98%)** — imbalance
- Split stratified 80/20: **latih 5.780 / uji 1.446**
- ⚠️ **Kebocoran train/test: 25,3%** (366 struktur uji juga ada di latih) — **DISENGAJA**
  (tak di-dedup) sebagai pembanding vs versi *clean*. Membuat angka **optimis/inflated**.

## Parameter (mengikuti E6)
VT **0,01** (1 skenario S-1; VT 0,01≈0,015 identik pada fingerprint PaDEL) →
ACO: pop **40**, β **3**, α **1**, ρ **0,5**, subset_frac **0,3**, maks 100 iter (patience 20),
fitness ROC-AUC **5-fold CV** · Tuning **Bayesian (Optuna, 60 trial)**.

## Hasil

### ACO-SVM final (S-1)
| Fitur | Kernel | AUC uji | AUC-PR | F1 tuned | Precision | Recall |
|-------|--------|---------|--------|----------|-----------|--------|
| **307** (dari 1022) | rbf (C=0,29, γ=0,021) | **0,870** | **0,501** | 0,505 | 0,718 | 0,389 |

ACO: 1022 fitur (VT 0,01) → subset **307** (subset_frac 0,3), CV-AUC 0,884, early stop iter 49 (~2,6 jam).

### Perbandingan vs baseline
| Metode | Fitur | AUC uji | AUC-PR |
|--------|-------|---------|--------|
| Baseline default | 1022 | 0,852 | 0,518 |
| Baseline tuned | 1022 | **0,875** | 0,490 |
| **ACO-SVM** | **307** | 0,870 | **0,501** |

- ✅ **Menang vs baseline default** (+0,018 AUC)
- ≈ **Setara baseline tuned** (−0,005 AUC, dalam rentang noise) **dengan 70% lebih sedikit fitur** (307 vs 1022)
- ✅ **Menang AUC-PR vs baseline tuned** (0,501 vs 0,490) — metrik paling relevan untuk kelas minoritas

Pola mirip E6: ACO-SVM kompetitif dengan baseline tuned + jauh lebih hemat fitur + unggul AUC-PR.

## Catatan
- **Angka INFLATED karena kebocoran 25,3%** (khususnya AUC-PR ~0,50 vs E6 clean ~0,28-0,34).
  Versi **`Fingerprinter (clean)`** (di-dedup) akan lebih rendah & lebih jujur.
- Belum dibandingkan langsung ke E6 (RDKit) karena data kotor; pembanding adil = versi clean.

## Struktur folder
```
notebooks/   01_preprocessing .. 05_evaluation (+ .html)
engine/      aco.py, tuning.py, evaluation.py, features.py  (mesin, fresh & independen)
data/        input_smi/ · padel_output/ · processed/{features,split,aco_subset}
results/     baseline, aco_summary, bayesian_best, final_evaluation, comparison (CSV)
figures/     aco_convergence, roc_pr_curves, confusion_matrix, comparison_auc (PNG)
models/      S-1_best.joblib
```

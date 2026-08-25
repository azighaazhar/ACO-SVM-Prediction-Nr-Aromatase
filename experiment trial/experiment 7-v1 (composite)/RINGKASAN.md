# Experiment 7-v1 (composite) — Ringkasan

> **Status: sebagian jalan.** nb01–04 selesai; nb05–08 menyusul. Bagian **Hasil** diisi setelah eksekusi.

Seleksi fitur **ACO-SVM** untuk toksisitas **NR-Aromatase** (Tox21), Morgan FP fp-only, dengan
**metrik optimasi composite** `0,7·PR-AUC + 0,3·ROC-AUC`. Bagian dari ablation metrik
(ROC / PR / composite).

## 1. Motivasi
- Variant **pure-PR** memangkas subset terlalu kecil → ACO-tuned kalah dari baseline di rbf/poly.
- **Composite** menahan skala objektif (komponen ROC) → parsimoni relatif lebih seimbang →
  subset lebih memadai, PR & ROC lebih terjaga. **Gate: ACO-tuned ≥ baseline.**

## 2. Yang berubah vs variant lain
- Metrik optimasi = **composite** (`composite_cv` via `cross_val_score` + RepeatedStratifiedKFold 5×3).
- Kolom: `composite_cv/train/test`, `gap_composite`, `auc_pr_train/test`, `auc_roc_train/test`
  (hanya composite_cv yang cross-validated; PR & ROC train/test langsung).
- Sama seperti variant lain: VT=0,022 (274 fitur, menang 4/4 by composite-CV), config ACO frozen,
  parsimoni utuh, class_weight balanced, 3 metode progresif.

## 3. Pipeline
`01_preprocessing → 02_assemble → 03_vt_calibration → 04_baseline` (selesai) →
`05_feature_selection_aco → 06_hyperparameter_tuning → 07_evaluation → 08_multiseed` (menyusul).

## 4. Hasil sementara (01–04)
- Data & baseline **identik renew** (auc_roc_test: rbf 0,795 / poly 0,748 / linear 0,697 / sigmoid 0,761).
- VT=0,022 menang **4/4 kernel** by composite-CV (linear 0,330 / poly 0,411 / rbf 0,435 / sigmoid 0,319).

## 5. Hasil composite (ACO) — *diisi setelah nb05–08*
_Belum ada. Isi: tabel 3 metode × 4 kernel (composite_cv, auc_pr_test, auc_roc_test, gap), ukuran
subset, apakah ACO-tuned ≥ baseline; lalu 10-seed (mean ± std) + perbandingan ROC/PR/composite._

## 6. Struktur
`engine/` (composite_cv_score, satu sumber rumus) · `notebooks/` 01–08 · `data/` (identik renew) ·
`results/` · `figures/` · `models/`. Windows, seed eksplisit, `max_iter=50000`.

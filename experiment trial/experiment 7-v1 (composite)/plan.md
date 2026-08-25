# Eksperimen 7-v1 (composite) — Plan

## Tujuan

Variant dari **Eksperimen 7-v1 (fp-only)** yang memakai **objektif gabungan (composite)** sebagai
metrik optimasi: **`composite = 0,7·PR-AUC + 0,3·ROC-AUC`**. Motivasinya: variant *pure-PR*
(`scoring PR`) memangkas subset terlalu kecil sehingga tidak mengalahkan baseline pada rbf/poly;
composite menjaga skala objektif tetap tinggi (komponen ROC) supaya tekanan parsimoni relatif lebih
seimbang → subset lebih memadai + PR & ROC lebih terjaga. Ini melengkapi studi **ablation metrik**
(ROC / PR / composite).

**Syarat desain:** ACO-tuned **tidak boleh lebih jelek dari baseline** (gate utama).

## Basis: salinan dari renew (ROC), pristine

Folder ini salinan byte-identik dari `experiment 7-v1 (renew fp-only)` (checksum 57/57), lalu
di-set ke composite. Data, split, seed, config ACO identik → pembanding lintas-variant adil.

Dipertahankan sama: Morgan FP 1024-bit; 5.569 molekul (253 aktif, 4,54%); split 70/30 stratified;
10 seed [42..51]; **VT=0,022 (274 fitur)** dipilih via **composite-CV** (menang 4/4 kernel — sama
seperti variant lain, jadi ruang fitur tetap identik); config ACO frozen (n_ants=40, n_iter=50,
w_size=0,05, dst); parsimoni + local pheromone update **tidak disentuh**; `class_weight="balanced"`;
`max_iter=50000`; progresi 3 metode (baseline-default → ACO-default → ACO-tuned).

## Metrik / kolom (skema composite)

| kolom | isi |
|---|---|
| `composite_cv` | **metrik KEPUTUSAN** — 0,7·PR + 0,3·ROC, via cross_val_score + RepeatedStratifiedKFold (5-fold×3) |
| `composite_train`, `composite_test` | composite "cara biasa" (langsung di data) |
| `gap_composite` | overfit composite (= train − test) |
| `auc_pr_train`, `auc_pr_test` | PR (cara biasa) — sisi minoritas |
| `auc_roc_train`, `auc_roc_test` | ROC (cara biasa) — sisi mayoritas |
| accuracy, precision, recall, f1, f1_tuned, TN/FP/FN/TP | seperti biasa |

Hanya `composite_cv` yang lewat cross-validation; PR & ROC train/test dihitung langsung. Overfit
dibaca dari train vs test. (composite_test bisa diverifikasi manual: 0,7·auc_pr_test + 0,3·auc_roc_test.)

## Engine

- **`evaluation.py`**: `composite_score(ap, roc)` (satu sumber rumus 0,7/0,3) + `composite_cv_score(...)`
  (dua panggilan `cross_val_score` — AP & ROC — pada RepeatedStratifiedKFold(5×3), lalu digabung).
  `score_model` melaporkan skema composite di atas.
- **`aco.py`** (`_auc`) & **`tuning.py`** (objective): pakai `composite_cv_score` → **literal
  cross_val_score** (sesuai prinsip: keputusan pra-final wajib cross-validation, tidak menyentuh test).
- **`pipeline.py`**: `_row` kolom composite; `aco_select` menyimpan riwayat skor composite.
- Mesin ACO (fitness parsimoni, local pheromone, variable-size, dual-track) **tidak diubah**.

## Yang ditunda
- Bobot 0,7/0,3 bisa digeser; resampling; descriptors (representasi lebih kaya) → eksperimen terpisah.

## Cara menjalankan (Windows)
```bash
cd "experiment trial/experiment 7-v1 (composite)/notebooks"
# 01-04 dulu (data + VT + baseline); lalu 05-08 berurutan
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 05_feature_selection_aco.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 06_hyperparameter_tuning.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 07_evaluation.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 08_multiseed.ipynb
```
Composite = 2× cross_val_score per evaluasi → ACO/tuning ~2× lebih lambat dari pure-PR (nb08 berjam-jam).
Catatan: `KeyError joblib_memmapping` (Windows, cleanup paralel) non-fatal — hasil tetap benar.

## Status
- [x] Copy renew → composite (checksum 57/57), bersih, teraudit.
- [x] Engine + notebook di-set composite; audit statik + smoke LOLOS; verifikasi rumus composite cocok.
- [x] nb01–04 dijalankan; **VT=0,022 menang 4/4 (composite-CV)**; baseline reproduksi (auc_roc identik renew).
- [ ] nb05–07 (seed 42) → gate ACO-tuned ≥ baseline; lalu nb08 (10 seed).
- [ ] RINGKASAN.md diisi setelah hasil lengkap.

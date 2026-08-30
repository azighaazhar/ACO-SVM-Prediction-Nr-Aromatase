# Checklist Revisi — Single-Notebook (renew fp-only)

Catatan kerja untuk revisi `07v1_pipeline.ipynb` setelah bimbingan Pak Isman.
Status per 2026-08-26. Legenda: ✓ = sudah ada · ✗ = belum · 🆕 = tambahan baru.

## Keputusan & konfigurasi (fixed)
- **Edit HANYA** file `07v1_pipeline.ipynb` (folder single-notebook). Folder lain tidak disentuh.
- **Drop sigmoid** → `KERNELS = ["rbf", "poly", "linear"]`.
- **`max_iter = -1`** (tanpa batas) — cap 50000 dulu khusus sigmoid non-PSD; sigmoid lepas → aman.
- **AUC-PR dibalikin** sebagai metrik laporan (buat pembanding literatur). **MCC + Balanced Accuracy DITUNDA** (nanti).
- **Metrik keputusan/fitness tetap ROC-AUC cross-validation** (tidak diubah).
- **Konsistensi:** satu daftar `METRICS` dipakai di SEMUA tabel & multiseed (anti-kelupaan).
  `METRICS = [auc_cv, auc_train, auc_test, auc_pr, gap_cv, gap, accuracy, precision, recall, f1, f1_tuned, TN, FP, FN, TP]`
- **Multiseed:** gabung `mean ± std` jadi 1 kolom per metrik (string `"0,782 ± 0,020"`) biar ramping.
  Simpan 2 versi: `multiseed_raw.csv` (per-seed) + `multiseed_summary.csv` (versi ± untuk dibaca).
- Konsekuensi: hasil akan **beda dari renew** (config baru) — wajar, ini eksperimen fresh untuk PDF.

## Checklist per tahap

### 0. Setup — SELESAI 2026-08-26
- ✓ import · ✓ konstanta
- ✓ drop sigmoid (KERNELS = rbf/poly/linear)
- ✓ `max_iter = -1`
- ✓ import `average_precision_score` (AUC-PR)
- ✓ definisikan `METRICS` (15 metrik, satu sumber)

### 1. Preprocessing — SELESAI 2026-08-26
- ✓ baris berlabel · ✓ invalid SMILES · ✓ label bertentangan · ✓ duplikat · ✓ dataset bersih+%aktif · ✓ simpan `data/clean_molecules.csv`
- ✓ class ratio RAW (aktif 4,98% | non-aktif 95,02%)
- ✓ jumlah salt/mixture ditangani (1364)
- ✓ ringkasan bertingkat (Standardisasi/Deduplikasi/Bersih); clean_molecules identik

### 2. Feature Extraction (Morgan FP)
- ✓ failed generation · ✓ X shape + %aktif
- 🆕 ✗ tabel sampel (`sample_id · canonical · fp_0 · fp_1 · fp_2`, `.head()`)
- ✗ rapihin output

### 3. Train-Test Split
- ✓ jumlah train/test + aktif
- ✗ % distribusi kelas train & test

### 4. Variance Threshold
- ✓ tabel kalibrasi 2 VT · ✓ pemenang · ✓ figure
- ✗ jumlah & % fitur dibuang

### 5. Baseline SVM
- ✓ jumlah fitur+split · ✓ figure confusion
- ✗ tabel parameter default per kernel
- 🆕 ✗ tabel performa baseline-only (label "tahap 1") — pakai `METRICS` incl AUC-PR

### 6. ACO Feature Selection
- ✓ fitur terpilih + best CV-AUC · ✓ figure konvergensi
- ✗ % feature reduction (274→N)
- ✗ best_fitness (nilai fitness)
- ✗ tabel parameter ACO (config) di-print
- 🆕 ✗ tabel performa baseline + ACO-default (2 metode) + grouped bar (2 bar/kernel)
- ✗ simpan selected features ke file

### 7. Hyperparameter Tuning (ACO-tuned)
- ✓ evaluasi ACO-default + ACO-tuned
- ✗ print best_params per kernel (C/gamma/degree)
- ✗ tabel final hyperparameter (kernel × param + best CV)
- 🆕 ✗ tabel performa 3 metode + grouped bar (3 bar/kernel)
- ✗ simpan hyperparams ke file

### 8. Evaluasi (seed 42)
- ✓ confusion 3 metode · ✓ kurva ROC
- 🆕 ✗ kurva PR (AUC-PR balik)

### 9. Multiseed
- ✓ 10 seed · ✓ raw.csv · ✓ bar chart
- ✗ F1 + f1_tuned di summary
- 🆕 ✗ AUC-PR di summary
- 🆕 ✗ summary versi `mean ± std` gabungan (1 kolom/metrik)
- ✗ grouped bar progresi diperjelas

### 10. Artifacts & Best Config
- ✓ `results/` CSV
- ✗ `models/*.joblib` (simpan model)
- ✗ simpan selected features (file)
- ✗ simpan hyperparams (file)
- ✗ tentukan & tampilkan best config

## Yang akan dikerjakan sekarang (urutan)
1. Setup: drop sigmoid, `max_iter=-1`, import AUC-PR, definisikan `METRICS`.
2. Update `score_model` → tambah `auc_pr`; semua tabel & multiseed ambil dari `METRICS`.
3. Rapihin print tahap 1-4 (ratio raw, salt count, % distribusi, % fitur dibuang) + tabel sampel fitur (tahap 2).
4. Tahap 4-7: tabel param default; tabel performa bertahap (baseline → +ACO-default → +ACO-tuned) + grouped bar tiap tahap; % reduction + best_fitness + tabel config ACO; print best_params + tabel final hyperparameter.
5. Tahap 8: tambah kurva PR.
6. Tahap 9: F1 + AUC-PR + summary `mean ± std` gabungan.
7. Tahap 10: simpan `models/*.joblib`, selected features, hyperparams; tentukan best config.
8. Audit statik + smoke → run full (3 kernel) → audit hasil.

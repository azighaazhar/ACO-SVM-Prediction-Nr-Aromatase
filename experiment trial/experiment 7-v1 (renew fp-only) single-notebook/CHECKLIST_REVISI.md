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

### 2. Feature Extraction (Morgan FP) — SELESAI 2026-08-26
- ✓ failed generation · ✓ X shape + %aktif (+ non-aktif)
- ✓ tabel sampel (`sample_id · canonical · fp_0 · fp_1 · fp_2`, `.head()`)
- ✓ rapihin output; X & y IDENTIK renew (array_equal)

### 3. Train-Test Split — SELESAI 2026-08-26
- ✓ jumlah train/test + aktif
- ✓ % distribusi kelas train (4,54%) & test (4,55%); split identik renew

### 4. Variance Threshold — DIEDIT + smoke OK 2026-08-26 (run di akhir)
- ✓ tabel kalibrasi 2 VT · ✓ pemenang · ✓ figure
- ✓ FIX konsistensi: `COLS = ["vt","kernel","n_fitur"] + METRICS` (auc_pr masuk)
- ✓ jumlah & % fitur dibuang (1024 -> N)
- ✓ pecah baris semicolon (cell 13 & 14)

### 5. Baseline SVM — DIEDIT + smoke OK 2026-08-26 (run di akhir)
- ✓ jumlah fitur+split · ✓ figure confusion
- ✓ tabel parameter default per kernel (dari default_svc.get_params())
- ✓ tabel performa baseline-only "Tahap 1" (auto `METRICS`, auc_pr masuk)
- ✓ FIX confusion subplots(1,4) -> (1,len(KERNELS)) [no panel kosong]; nol semicolon

### 6. ACO Feature Selection — DIEDIT + smoke OK 2026-08-26 (run di akhir)
- ✓ fitur terpilih + best CV-AUC · ✓ figure konvergensi (semicolon dipecah)
- ✓ % feature reduction (274→N)
- ✓ best_fitness (aco_hist['fitness'][-1])
- ✓ tabel parameter ACO (config, 13 param) di-print
- ✓ tabel performa baseline + ACO-default (2 metode) + grouped bar (2 bar/kernel)
- ✓ simpan selected_features.json
- CATATAN: cell tahap-7 masih recompute aco_default_rows → dibersihin di tahap 7

### 7. Hyperparameter Tuning (ACO-tuned) — DIEDIT + smoke OK 2026-08-26 (run di akhir)
- ✓ evaluasi ACO-default + ACO-tuned (tahap-7 reuse aco_default_rows dari tahap 6, no recompute)
- ✓ tune_svm/aco_tune_eval return best_params + best_CV; run_seed unpack 3
- ✓ tabel final hyperparameter (kernel × C/gamma/degree/coef0 + best_CV)
- ✓ tabel performa 3 metode + grouped bar (3 bar/kernel)
- ✓ simpan hyperparams.csv + hyperparams.json

### 8. Evaluasi (seed 42) — DIEDIT + smoke OK 2026-08-26 (run di akhir)
- ✓ confusion 3 metode · ✓ kurva ROC
- ✓ FIX confusion subplots(3,4)->(3,len(KERNELS)) & ROC (1,4)->(1,len(KERNELS)); nol semicolon
- ✓ kurva PR (precision_recall_curve + AP)

### 9. Multiseed — DIEDIT + smoke OK 2026-08-26 (run di akhir)
- ✓ 10 seed · ✓ raw.csv · ✓ bar chart
- ✓ FIX: agg summary pakai METRICS (auto incl f1, f1_tuned, auc_pr); TN/FP/FN/TP dikecualiin
- ✓ summary versi `mean ± std` gabungan (1 kolom/metrik) -> multiseed_summary.csv
- ✓ grouped bar progresi (hitung dari multiseed_raw; buang ylim hardcoded; semicolon dipecah)
- 🐛 cacat ketangkep: bar cell awalnya ga ke-replace (masih pakai kolom `_mean` yg hilang) -> fixed
- 🐛 print count `120/4 kernel` -> `90/3 kernel`; 4 markdown leftover (sigmoid/"4 kernel") dibenerin

> Prinsip revisi: pakai `METRICS` di SEMUA tabel (nol list kolom hardcoded); pecah baris semicolon;
> edit-only tahap 4-10 lalu 1x full run di akhir; audit statik + smoke tiap edit.

### Polish akhir (pra-run) — SELESAI 2026-08-26
- ✓ hapus dead-branch sigmoid di `default_svc` + `_search_space` (inert; tak ubah urutan suggest rbf/poly/linear)
- ✓ pecah 16 semicolon di kelas ACO (`__init__`/`fit`) -> nol semicolon di seluruh code
- ✓ audit menyeluruh: syntax OK, no jembatan, semua path relatif simpel, no hardcoded metric list
- SIAP full run 01-09 (edit-only tahap 4-10 kelar). Full run + audit hasil + reproducibility = langkah terakhir.

### 10. Artifacts & Best Config — DIEDIT + smoke OK 2026-08-26 (run di akhir)
- ✓ `results/` CSV
- ✓ `models/*.joblib` (baseline + ACO-tuned per kernel, seed 42)
- ✓ selected features (results/selected_features.json, tahap 6)
- ✓ hyperparams (results/hyperparams.csv + .json, tahap 7)
- ✓ tentukan & tampilkan best config (dasar auc_cv) -> results/best_config.json

## Yang akan dikerjakan sekarang (urutan)
1. Setup: drop sigmoid, `max_iter=-1`, import AUC-PR, definisikan `METRICS`.
2. Update `score_model` → tambah `auc_pr`; semua tabel & multiseed ambil dari `METRICS`.
3. Rapihin print tahap 1-4 (ratio raw, salt count, % distribusi, % fitur dibuang) + tabel sampel fitur (tahap 2).
4. Tahap 4-7: tabel param default; tabel performa bertahap (baseline → +ACO-default → +ACO-tuned) + grouped bar tiap tahap; % reduction + best_fitness + tabel config ACO; print best_params + tabel final hyperparameter.
5. Tahap 8: tambah kurva PR.
6. Tahap 9: F1 + AUC-PR + summary `mean ± std` gabungan.
7. Tahap 10: simpan `models/*.joblib`, selected features, hyperparams; tentukan best config.
8. Audit statik + smoke → run full (3 kernel) → audit hasil.

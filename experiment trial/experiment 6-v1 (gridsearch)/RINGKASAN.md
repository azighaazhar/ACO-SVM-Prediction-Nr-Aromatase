# Eksperimen 6-v1 (GridSearch) — Sanity Check Metode Tuning

**Tanggal run:** 26 Juli 2026
**Tujuan:** Membuktikan hasil E6-v1 **bukan artefak metode tuning**. E6-v1 memakai
Bayesian (Optuna/TPE); di sini pipeline yang SAMA PERSIS di-tuning ulang dengan
**GridSearchCV** sebagai pembanding. Jawaban untuk pertanyaan dosen: *"kenapa ganti ke
Bayesian, sudah dicek dengan Grid Search belum?"*

## Yang SAMA dengan E6-v1 (tidak diubah)
- Data bersih (5.569 senyawa, kebocoran 0, 4,54% aktif), split latih 4.455 / uji 1.114.
- Representasi **hybrid** (Morgan FP 2048 + RDKit descriptors 200 = 2.248).
- **Subset fitur ACO IDENTIK** — dibaca dari `Data/processed/aco/{S-1,S-2}_features.npy`
  (213 & 160 fitur). **ACO TIDAK dijalankan ulang.**
- VarianceThreshold (S-1=0,01, S-2=0,015) + StandardScaler khusus kolom descriptor.

## Satu-satunya yang BEDA
- Tuning SVM final: **GridSearchCV** (4 kernel; C ∈ {0,01..1000}; gamma ∈ {1e-4..1};
  poly degree 2-3; class_weight balanced; scoring roc_auc; 5-fold stratified, seed 42)
  menggantikan Bayesian (Optuna/TPE 60 trial).

## Hasil — Grid ≈ Bayesian (kesimpulan tidak berubah)

| Skenario | Fitur | Kernel terbaik | AUC uji **Grid** | AUC uji **Bayes** | Δ | AUC-PR Grid | F1 tuned Grid |
|----------|-------|----------------|------------------|-------------------|-----|-------------|---------------|
| S-1 | 213 | rbf, C=1, γ=0,001 | **0,8634** | 0,866 | −0,0026 | 0,339 | 0,333 |
| S-2 | 160 | rbf, C=1, γ=0,001 | **0,8524** | 0,856 | −0,0036 | 0,266 | 0,356 |

## Kesimpulan
1. **Grid & Bayesian konsisten:** keduanya memilih **rbf, C=1**, AUC uji ~0,86.
   Selisih hanya **−0,003** (dalam rentang noise). Hasil E6-v1 **robust** terhadap
   metode tuning — bukan keberuntungan Bayesian.
2. **Bayesian sedikit lebih unggul** (0,866 vs 0,863) karena bisa mencari gamma di ruang
   **kontinu** (γ=0,0014) sementara Grid terbatas titik diskret (γ=0,001) — memvalidasi
   pilihan Bayesian: sedikit lebih baik + lebih efisien.
3. Aman untuk sidang: klaim ACO-SVM > baseline tidak bergantung pada metode tuning.

## Isi Folder
- `run_gridsearch.py` — script reproducible (pakai subset ACO E6-v1, tuning GridSearch).
- `gridsearch_evaluation.csv` — hasil lengkap per skenario.
- `comparison_grid_vs_bayes.csv` — selisih AUC uji Grid vs Bayesian.
- `S-1_best_grid.joblib`, `S-2_best_grid.joblib` — model SVM final hasil Grid.

## Catatan
- Runtime ~57 menit total (~30 mnt/skenario) — lambat karena kernel poly & sigmoid
  dengan C besar. Bisa dipangkas (buang sigmoid, kurangi titik C) bila butuh cepat.
- **Tidak dijalankan sebagai bagian pipeline utama** — murni sanity check. Model final
  proyek tetap E6-v1 (Bayesian).

# Eksperimen 7-v1 (scoring PR) — Plan

## Tujuan

Variant dari **Eksperimen 7-v1 (fp-only)** yang mengganti **metrik optimasi** dari **ROC-AUC**
menjadi **PR-AUC (Average Precision / AP)**. Semua elemen lain dipertahankan identik dengan variant
ROC-AUC, sehingga perbedaan hasil murni berasal dari pergantian metrik — sebuah **studi ablation
metrik** (ROC-AUC vs PR-AUC) untuk seleksi fitur ACO dan tuning SVM pada prediksi toksisitas
NR-Aromatase (Tox21) dengan representasi **Morgan Fingerprint (RDKit) fp-only**.

## Motivasi

Data sangat timpang (**4,54% aktif**), sehingga **PR-AUC** adalah metrik yang paling relevan untuk
kelas minoritas. Pada variant ROC-AUC, PR-AUC (dilaporkan di data uji) tergolong rendah, dan
menariknya **ACO-tuned lebih rendah PR-AUC dibanding baseline-default** — konsisten dengan fakta
bahwa ACO dan tuning di variant itu dioptimasi untuk **ROC-AUC**, bukan PR-AUC. Variant ini menguji
hipotesis langsung: **jika PR-AUC yang menjadi target optimasi, apakah ACO-tuned dapat menutup /
membalik selisih PR-AUC?**

## Basis: salinan identik dari variant ROC-AUC

Folder ini adalah **salinan byte-identik** dari `experiment 7-v1 (renew fp-only)` (terverifikasi
checksum 57/57 file). Dengan begitu **data, split, seed, VT, dan konfigurasi ACO benar-benar sama**
— syarat agar perbandingan ROC-AUC vs PR-AUC bersifat *apple-to-apple*.

Yang **dipertahankan sama persis** (tidak diubah):
- Data & fingerprint: Morgan FP 1024-bit radius 2; 5.569 molekul, 253 aktif (4,54%); split 70/30
  stratified per seed; 10 seed [42..51].
- **Variance Threshold = 0,022 (274 fitur)** — tetap dipilih via ROC-CV di `03_vt_calibration`.
  Sengaja **tidak** ikut diganti ke PR-AUC agar ruang fitur identik dengan variant ROC (isolasi
  bersih). Pergantian metrik VT bisa dieksplor terpisah bila diperlukan.
- Config ACO (frozen): `prescreen_k=null, beta=0.5, w_size=0.05, xi=0.1, n_ants=40, n_iter=50,
  patience=15, alpha=1.0, rho=0.5, q=1.0, tau0=1.0, w_auc=0.95, n_folds=5`, `n_trials` Optuna=60.
- **Term parsimoni tetap** (bobot 0,05) — hanya bagian "kualitas" pada fitness yang diganti.
- `class_weight="balanced"` di semua SVC; `max_iter=50000`.
- Progresi **3 metode**: baseline-default → ACO-default → ACO-tuned; semua tabel kolom lengkap +
  confusion matrix (tabel + figure).

## Perubahan yang akan dilakukan (Level 1)

Perubahan minimal dan terkurung di lapisan metrik:

1. **Fitness ACO** (`engine/aco.py`): metrik "kualitas" `roc_auc` → **`average_precision`**.
   - Struktur fitness tidak berubah: `0,95 · [kualitas] + 0,05 · (1 − |S|/N)`. Yang berganti hanya
     isi `[kualitas]`, dari ROC-AUC menjadi AP.
2. **Tuning Optuna** (`engine/tuning.py`): parameter `scoring` `roc_auc` → **`average_precision`**.
3. **Estimasi AP secara stabil — `cross_val_score` + `RepeatedStratifiedKFold` (5-fold × 3)**.
   - Alasan: dengan ~177 aktif di data latih dan 5-fold, tiap fold hanya berisi ~35 aktif → AP
     per-fold *noisy*. Mengulang 5-fold sebanyak 3× (15 nilai fold, dirata-rata) meredam noise.
   - **Tetap memakai `cross_val_score`** (bukan `cross_val_predict`) — sesuai prinsip evaluasi
     pra-final wajib cross-validation; yang berubah hanya skema fold-nya (diulang), bukan fungsinya.
4. **Pelaporan** (`engine/evaluation.py`): tetap laporkan `auc_cv` versi ROC untuk pembanding, dan
   pastikan `auc_pr` (AP di data uji) tersaji lengkap seperti biasa.

Setelah engine diubah, **notebook 05–08 dijalankan ulang** (yang terkena metrik ACO/tuning).
**Notebook 01–04 tidak perlu dijalankan ulang** — preprocessing, assemble, kalibrasi VT, dan
baseline-default tidak bergantung pada metrik scoring ACO/tuning; artefaknya dipakai apa adanya.

## Yang DITUNDA (Level 2 — hanya bila Level 1 belum memadai)

- **Objective gabungan (composite):** `[kualitas] = 0,7 · AP + 0,3 · ROC-AUC` untuk menjaga kelas
  mayoritas (AP mengabaikan TN, sehingga optimasi AP murni berisiko menurunkan spesifisitas).
- **RepeatedStratifiedKFold** (mis. 5-fold × 3) untuk stabilitas tambahan.
- **Uji statistik:** Wilcoxon signed-rank antar-seed + bootstrap CI pada PR-AUC data uji.

## Aturan evaluasi (tetap)

- Keputusan pra-final memakai **cross-validation** di data latih; `auc_test` hanya evaluasi final
  held-out; `auc_train` diagnostik overfit.
- Setiap tabel/CSV memuat kolom **lengkap**: auc_cv, auc_train, auc_test, gap_cv, gap, auc_pr,
  accuracy, precision, recall, f1, f1_tuned, TN/FP/FN/TP.

## Struktur folder

```
experiment 7-v1 (scoring PR)/
├── plan.md                          # file ini
├── data/                            # identik variant ROC (raw, clean_molecules, X/y, split, vt_mask 274)
├── engine/
│   ├── aco.py, tuning.py            # DIUBAH: scoring average_precision + RepeatedStratifiedKFold (cross_val_score)
│   ├── evaluation.py, pipeline.py   # auc_cv (ROC, pembanding) + kolom lengkap + 3 metode
│   └── features.py, __init__.py
├── notebooks/                       # 01-08; 05-08 dijalankan ulang untuk variant PR
├── results/                         # CSV kolom lengkap (akan ditimpa hasil PR setelah run)
├── figures/                         # akan diperbarui dari hasil PR
├── models/                          # svm_<kernel>.joblib (ACO-tuned PR, seed 42)
└── RINGKASAN.md                     # diisi setelah hasil PR tersedia
```

## Cara menjalankan (Windows)

Prasyarat: environment Python berisi rdkit, scikit-learn, optuna, joblib, pandas, numpy,
matplotlib, jupyter/nbconvert.

Notebook 01–04 memakai artefak yang sudah ada (tidak terpengaruh metrik). Setelah engine diubah,
jalankan berurutan (05 harus selesai lebih dulu; 06 & 07 butuh subset & config dari 05; 07 butuh
`models/*.joblib` dari 06; 08 butuh config dari 05):

```bash
cd "experiment trial/experiment 7-v1 (scoring PR)/notebooks"

jupyter nbconvert --to notebook --execute --inplace 05_feature_selection_aco.ipynb
jupyter nbconvert --to notebook --execute --inplace 06_hyperparameter_tuning.ipynb
jupyter nbconvert --to notebook --execute --inplace 07_evaluation.ipynb
jupyter nbconvert --to notebook --execute --inplace 08_multiseed.ipynb
```

Estimasi: 05+06+07 (seed 42) sekitar 30–60 menit; 08 (10 seed) paling lama, bisa beberapa jam.
`--inplace` menyimpan hasil ke notebook begitu selesai. Bila ada error, perbaiki dan ulangi dari
notebook yang gagal (tidak perlu mengulang 01–04).

## Status

- [x] Salinan folder dibuat dari `experiment 7-v1 (renew fp-only)` — checksum 57/57 identik, tanpa
  path absolut (folder berdiri sendiri), teraudit.
- [x] Engine diubah ke metrik PR-AUC (Level 1): `aco.py` + `tuning.py` (scoring `average_precision`
  via `cross_val_score` + `RepeatedStratifiedKFold` 5×3); komentar `evaluation.py`/`pipeline.py` +
  label konvergensi nb05/nb07 disesuaikan (AP). Audit statik + smoke-test LOLOS.
- [ ] Notebook 05–08 dijalankan penuh (variant PR).
- [ ] Figures multiseed diperbarui dari hasil PR.
- [ ] `RINGKASAN.md` ditulis + perbandingan ROC-AUC vs PR-AUC (ablation).

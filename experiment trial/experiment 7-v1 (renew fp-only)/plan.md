# Eksperimen 7-v1 (renew fp-only) — Plan

## Tujuan

Eksperimen ACO-SVM untuk prediksi toksisitas NR-Aromatase (Tox21), memakai representasi
**Morgan Fingerprint (RDKit)** sebagai satu-satunya fitur (fp-only), dengan mesin ACO yang
**sudah diperbaiki** (parsimony-aware fitness + local pheromone update + variable-size,
dua-jalur pheromone select/reject) — versi yang sama dengan yang dipakai di
`Padel Experiment/Fingerprinter (clean-rdkit)/engine/`.

Ini bukan lanjutan/perbaikan dari `experiment trial/experiment 6-v3 (fp-only)` — folder itu
dibiarkan apa adanya (arsip), karena ACO-nya versi lama (fitness AUC-only, tanpa local update,
fixed-size subset, evaluator selalu RBF, tanpa `max_iter` cap). Effort membenerinnya di tempat
sama besarnya dengan bikin baru, dan config barunya sudah tervalidasi di `clean-rdkit`.

**Alasan kenapa bukan gabungan RDKit+PaDEL:** Pak Isman minta satu pendekatan yang jelas (tidak
mencampur dua tool standardisasi biar tidak membingungkan). Karena dedup via PaDEL susah,
dipilih **full RDKit** (standardize + ekstraksi Morgan FP, satu tool, satu aturan standardisasi).

## Representasi fitur

- **Morgan Fingerprint, 1024-bit, radius 2** (RDKit `rdFingerprintGenerator.GetMorganGenerator`).
  Dipilih 1024-bit (bukan 2048) supaya sebanding langsung dengan PaDEL Fingerprinter 1024-bit di
  `clean-rdkit` — cuma algoritma fingerprint yang beda, bit-length sama.
- Standardisasi + dedup: **RDKit murni** (sama seperti `clean-rdkit`): strip garam
  (`rdMolStandardize.FragmentParent`) → netralisasi (`Uncharger`) → kanonik tautomer
  (`TautomerEnumerator`) → canonical SMILES. Dedup: buang grup label bertentangan (canonical
  SMILES sama, label beda), lalu `drop_duplicates` by canonical SMILES.
- Target hasil dedup: **5.570 molekul, aktif 253 (4,54%)** — harus identik dengan `clean-rdkit`
  karena proses standardize+dedup-nya sama persis (cuma beda ekstraksi fingerprint-nya).

## Variance Threshold (VT) — perlu kalibrasi ulang

VT **tidak** bisa pakai nilai 0,15 dari `clean-rdkit` apa adanya — itu dikalibrasi khusus untuk
statistik bit PaDEL Fingerprinter, Morgan FP kepadatan bit-nya beda. Constraint dari Bu Angel:
fitur hasil VT harus jatuh di **~200-300 fitur**.

**Cara kalibrasi (lihat `notebooks/03_vt_calibration.ipynb`):**
1. Coba 2 kandidat nilai VT (dipilih saat eksekusi, cek dulu berapa fitur yang lolos tiap
   kandidat sebelum commit).
2. Untuk tiap kandidat: fit **baseline-default** (SVM parameter default, TANPA tuning) di
   4 kernel (rbf, poly, linear, sigmoid), **1 seed (42) saja**, catat **auc_cv** (cross_val_score,
   metrik keputusan) + auc_train + auc_test + auc_pr + accuracy + precision + recall + F1 +
   confusion matrix (TN/FP/FN/TP).
3. Bandingkan berdasarkan **CV-AUC** (bukan auc_test — aturan Pak Isman: keputusan pra-final wajib
   cross-validation, jangan ngintip test): pilih VT yang fiturnya masuk rentang 200-300 dan unggul
   CV-AUC di lebih banyak kernel.
4. Simpan hasil perbandingan ke `results/vt_calibration.csv` + `figures/vt_calibration.png`.
   **Notebook ini JANGAN dihapus setelah VT dipilih** — ini bukti/dokumentasi ke pembimbing,
   pelajaran dari `clean-rdkit` yang sempat gak bisa menunjukkan bukti kalibrasi VT-nya karena
   dulu dicoba interaktif dan tidak disimpan.
5. VT pemenang di-hardcode di `notebooks/04_baseline.ipynb` (`WINNING_VT = ...`), dan dari situ
   dipakai konsisten ke SEMUA tahap berikutnya (ACO, tuning, 10 seed multiseed) — TIDAK ada dua
   jalur VT yang jalan sampai akhir. 2 VT itu cuma hidup di tahap kalibrasi (murah, cepat,
   baseline-only, 1 seed); begitu menang satu, ACO dan multiseed cuma jalan sekali.

**HASIL KALIBRASI (berdasarkan CV-AUC):** kandidat yang diuji VT=0,022 (274 fitur) vs VT=0,026
(213 fitur). **Pemenang: VT=0,022** — unggul **CV-AUC di SEMUA 4 kernel** (rbf 0,782 vs 0,776,
poly 0,725 vs 0,717, linear 0,734 vs 0,729, sigmoid 0,723 vs 0,715). VT=0,022 di-hardcode di
`04_baseline.ipynb` / `05` / `08`.

> **Catatan koreksi penting:** versi awal memilih VT=0,026 berdasarkan **auc_test** (3/4 kernel).
> Itu **bocor** (keputusan pra-final ngintip test set, langgar aturan Pak Isman). Setelah dipilih
> ulang pakai **CV-AUC** (yang benar), pemenangnya **berubah jadi VT=0,022** — bukti bahwa memakai
> test-AUC untuk keputusan memang bisa memberi jawaban berbeda/menyesatkan.

## Baseline & progresi 3 metode

- **`baseline-tuned` DIHAPUS** (arahan Pak Isman). Narasi = **progresif 3 metode**:
  1. **`baseline-default`** — semua fitur (274), SVM default. Titik terbawah.
  2. **`ACO-default`** — subset hasil ACO, SVM **default** (belum di-tuning). Mengisolasi efek
     *seleksi fitur* saja. Dihitung di `05_feature_selection_aco.ipynb` (`aco_default_eval`).
  3. **`ACO-tuned`** — subset ACO, SVM di-tuning (Optuna). Hasil akhir.
- **Aturan evaluasi (Pak Isman): semua model wajib punya CV-AUC** (`cross_val_score`, di data
  latih) sebagai metrik keputusan pra-final. `auc_test` HANYA evaluasi final held-out. `score_model`
  menghitung `auc_cv` untuk SEMUA model (baseline-default, ACO-default, ACO-tuned). Untuk ACO-tuned,
  `auc_cv` == `study.best_value` tuning (identik, terverifikasi).
- **Setiap tabel output WAJIB kolom LENGKAP, tidak ada yang dibuang:** auc_cv, auc_train, auc_test,
  gap_cv, gap, auc_pr, accuracy, precision, recall, f1, f1_tuned, TN/FP/FN/TP. CSV harus lengkap
  (termasuk TN/FP/FN/TP); di notebook disajikan juga sebagai **tabel confusion matrix**.
- **Confusion matrix (tabel + figure) untuk KETIGA metode:** baseline-default (nb04), ACO-default
  (nb05), ACO-tuned (nb06), + figure gabungan 3 metode (nb07).

## Config ACO — TETAP, tidak dibuat skenario

Reuse persis dari `Padel Experiment/Fingerprinter (clean-rdkit)/results/aco_config.json`:
```json
{
  "prescreen_k": null, "beta": 0.5, "w_size": 0.05, "xi": 0.1,
  "n_ants": 40, "n_iter": 50, "patience": 15, "alpha": 1.0, "rho": 0.5,
  "q": 1.0, "tau0": 1.0, "w_auc": 0.95, "n_folds": 5
}
```
(`vt` diisi sesuai hasil kalibrasi, bukan 0,15).

**Kenapa tidak dibuat skenario config ACO:** sudah pernah diuji populasi semut (20 vs 30) di
`experiment trial/experiment 1/`, hasilnya jumlah semut TIDAK berpengaruh signifikan
(S-1≈S-3, S-2≈S-4, lihat `RINGKASAN.md` eksperimen itu). Config `n_ants=40` dkk juga sudah
dikalibrasi di eksperimen precursor `Padel Experiment/Fingerprinter (clean-rdkit)_new aco/`.
Variabel yang sensitif terhadap ganti representasi fitur itu VT, bukan hyperparameter ACO.

## Mesin ACO & tuning — reuse dari clean-rdkit

Copy `engine/aco.py`, `engine/features.py`, `engine/pipeline.py`, `engine/tuning.py` dari
`Padel Experiment/Fingerprinter (clean-rdkit)/engine/` apa adanya (sudah tervalidasi: fitness
parsimoni, local pheromone update ACS-style, dual-track tau_sel/tau_rej, `max_iter=50000` di
semua SVC untuk cegah hang kernel sigmoid).

**`engine/evaluation.py`** — `score_model()` melaporkan: **`auc_cv`** (cross_val_score per-fold-avg,
metrik keputusan pra-final), `auc_train`, `auc_test`, **`gap_train_cv`**, `gap_train_test`, `auc_pr`,
`accuracy`, `precision`, `recall`, `f1`, `f1_tuned`, dan `confusion_matrix` (TN/FP/FN/TP).

**`pipeline.py`:** (a) `baseline()` cuma `baseline-default`; (b) `_row()` bawa SEMUA kolom termasuk
`auc_cv`/`gap_cv`; (c) fungsi baru **`aco_default_eval()`** (subset ACO + SVM default); (d)
`run_seed()` mengembalikan **3 metode**: baseline-default → ACO-default → ACO-tuned.

## Split & evaluasi

- Split **70/30 stratified**, sama seperti `clean-rdkit` (`train_test_split`, per seed).
- Semua tuning (Optuna), pemilihan threshold F1, **dan evaluasi TIAP model (auc_cv)** wajib pakai
  `cross_val_score` / `cross_val_predict` (5-fold StratifiedKFold). `auc_test` hanya evaluasi final.

## Struktur folder (kondisi saat ini)

```
experiment 7-v1 (renew fp-only)/
├── plan.md                          # file ini
├── data/
│   ├── raw/nr-aromatase.smiles      # salinan lokal data mentah (MD5 identik sumber project)
│   ├── clean_molecules.csv          # 5570 molekul (output notebook 01)
│   └── processed/
│       ├── features/                # X.npy, y.npy, ids.npy -- 5569 x 1024 (output notebook 02)
│       └── split/                   # train_idx, test_idx, vt_mask (274 fitur, VT=0,022) -- notebook 04
├── engine/
│   ├── __init__.py, aco.py, features.py, tuning.py   # copy persis dari clean-rdkit
│   └── pipeline.py, evaluation.py   # dimodif: auc_cv, aco_default_eval, run_seed 3-metode
├── notebooks/                       # 01-08; tiap tabel kolom LENGKAP + confusion; semua ada HTML
│   ├── 03_vt_calibration.ipynb      # VT=0,022 terpilih (274 fitur) by CV-AUC, JANGAN dihapus
│   ├── 04_baseline.ipynb            # baseline-default + confusion; simpan split/VT (WINNING_VT=0,022)
│   ├── 05_feature_selection_aco.ipynb   # ACO select + ACO-default (SVM default) + confusion
│   ├── 06_hyperparameter_tuning.ipynb   # ACO-tuned + comparison 3-metode + confusion
│   ├── 07_evaluation.ipynb          # confusion 3-metode + ROC/PR + konvergensi tuning
│   └── 08_multiseed.ipynb           # 10 seed [42..51], 3 metode, summary mean+std tiap metrik
├── results/                         # SEMUA csv kolom lengkap (incl TN/FP/FN/TP)
│   └── vt_calibration, baseline, aco_config, aco_subsets, aco_history, aco_default,
│         aco_tuned, comparison_final, multiseed_raw, multiseed_summary
├── figures/                         # vt_calibration, aco_convergence, confusion_matrix_{baseline,
│         aco_default, aco_tuned}, confusion_matrices (3-metode), roc_pr_curves, tuning_convergence,
│         multiseed_bar/boxplot/comparison (dari data 10-seed)
├── models/                          # svm_<kernel>.joblib (ACO-tuned, seed 42)
└── RINGKASAN.md                     # setelah semua hasil ada
```

Catatan: notebook 05-08 semuanya SUDAH ditulis dan **sudah lolos smoke-test** (parameter
diperkecil sementara, dijalankan, dicek tidak ada error, lalu dikembalikan ke config produksi
dan output-nya dikosongkan lagi). Jadi kode-nya sudah terverifikasi jalan, tinggal dieksekusi
penuh di Windows.

`multiseed_bar.png` / `multiseed_boxplot.png` / `comparison_auc.png` (seperti di `clean-rdkit`)
**belum dibuat** -- baru masuk akal dibuat setelah data 10-seed asli ada (notebook 08 selesai),
jadi ditambahkan belakangan sebagai bagian dari penulisan `RINGKASAN.md`, bukan blocker sekarang.

Plot distribusi kelas (persebaran) sengaja **tidak dibuat** — tidak krusial, angka 4,54% aktif
sudah cukup disebut sebagai teks di laporan.

## Cara jalanin di Windows

Precondition: `.venv` Windows sudah ada paket yang sama (rdkit, scikit-learn, optuna, joblib,
pandas, numpy, matplotlib, jupyter/nbconvert) -- kalau belum, `pip install -r requirements.txt`
dulu dari root project (atau install manual paket-paket itu).

**Langkah 0 -- jalankan ulang notebook 01-04 dulu, jangan cuma percaya file hasil `git pull`.**
Data (`.npy`, split, dsb) memang ikut ter-commit dari Mac, tapi supaya tidak tergantung ke
proses transfer git untuk file biner, notebook 01-04 (cepat, hitungan menit, dan sudah terbukti
deterministik -- hasilnya identik persis tiap kali dijalankan ulang, sudah dicek berkali-kali di
Mac termasuk dicocokkan ke `clean-rdkit`/E6-v1) **dijalankan ulang di Windows juga** sebelum
lanjut ke notebook yang berat:

```bash
cd "experiment trial/experiment 7-v1 (renew fp-only)/notebooks"

jupyter nbconvert --to notebook --execute --inplace 01_preprocessing.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_assemble.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_vt_calibration.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_baseline.ipynb
```

Setelah itu cek outputnya cocok sama yang di Mac: 5570 molekul (notebook 01), 5569 molekul
setelah ekstraksi fingerprint (notebook 02), VT=0,022 tetap menang di kalibrasi (notebook 03),
274 fitur dan split 3898/1671 di baseline (notebook 04). Kalau ada yang beda, berhenti dan cek
dulu sebelum lanjut -- jangan lanjut ke notebook 05 kalau angka-angka ini tidak cocok.

**Baru lanjut ke 4 notebook yang berat, berurutan** (05 harus selesai dulu sebelum yang lain --
06 & 07 butuh `results/aco_subsets.json` **dan** `results/aco_config.json` dari 05; 07 juga
butuh `models/*.joblib` dari 06; 08 **juga butuh `results/aco_config.json` dari 05**, jadi 08
tidak bisa dijalankan sendirian tanpa 05 duluan meskipun secara isi dia tidak bergantung ke 06/07):

```bash
jupyter nbconvert --to notebook --execute --inplace 05_feature_selection_aco.ipynb
jupyter nbconvert --to notebook --execute --inplace 06_hyperparameter_tuning.ipynb
jupyter nbconvert --to notebook --execute --inplace 07_evaluation.ipynb
jupyter nbconvert --to notebook --execute --inplace 08_multiseed.ipynb
```

Estimasi waktu (berdasarkan pola `clean-rdkit`): 05+06+07 (seed 42, config penuh) kira-kira
30-60 menit; 08 (multiseed, 10 seed penuh) yang paling lama, **bisa beberapa jam** (~2000-2800
detik per seed x 10 seed di `clean-rdkit`, kemungkinan mirip di sini). Boleh dijalankan satu-satu
lewat Chrome Remote Desktop tanpa harus standby di depan layar -- `--inplace` otomatis menyimpan
progress ke file notebook-nya begitu selesai.

**Alternatif** (kalau mau lihat progress live, bukan cuma tunggu selesai): buka tiap notebook di
Jupyter/VSCode langsung dan "Run All", urutannya sama (01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08).

**Kalau ada error di tengah jalan:** notebook-notebook ini saling bergantung urutannya (lihat di
atas). Jangan lanjut ke notebook berikutnya kalau yang sebelumnya error -- cek dulu error-nya,
baru ulangi dari notebook yang gagal (tidak perlu ulang dari 01 kalau 01-04 sudah sukses dan
angkanya sudah dicek cocok, artefak dari notebook sebelumnya yang sudah sukses tetap tersimpan).

**Soal git:** repo ini pakai remote GitHub, branch `MacTA` (tracking `origin/MacTA`). Commit dari
Mac di-push ke situ, di Windows tinggal `git pull` di branch yang sama. Risiko konflik rendah --
folder eksperimen ini baru sama sekali, satu-satunya file shared yang berubah cuma
`requirements.txt` (nambah `optuna`, `joblib`), yang kecil dan gampang di-resolve manual kalau
kebetulan ada perubahan lokal lain di Windows.

## Status

- [x] Folder, struktur, `plan.md`, `engine/` (copy + evaluasi metrik)
- [x] **REVISI 2026-08-19 (Windows):** perbaikan aturan CV Pak Isman + progresi 3 metode:
  - `score_model` + `_row` + `pipeline.aco_default_eval` + `run_seed` 3-metode (auc_cv, gap_cv)
  - **VT dipilih ulang by CV-AUC → berubah 0,026 → 0,022 (274 fitur)**; propagasi ke nb04/05/08
  - Semua tabel kolom LENGKAP + confusion matrix (baseline/ACO-default/ACO-tuned); multiseed +std lengkap
  - Audit statik LOLOS; smoke-test engine OK
- [ ] Notebook 01-08 dijalankan PENUH di Windows (fresh)
- [ ] `figures/multiseed_bar/boxplot/comparison_auc` dari data 10-seed
- [ ] `RINGKASAN.md` ditulis setelah semua hasil ada

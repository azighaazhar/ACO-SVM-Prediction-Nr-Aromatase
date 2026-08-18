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
   4 kernel (rbf, poly, linear, sigmoid), **1 seed (42) saja**, catat AUC + accuracy + precision
   + recall + F1 + confusion matrix (TN/FP/FN/TP).
3. Bandingkan: pilih VT yang (a) fiturnya masuk rentang 200-300, dan (b) AUC/performa baseline
   tidak anjlok dibanding kandidat lain.
4. Simpan hasil perbandingan ke `results/vt_calibration.csv` + `figures/vt_calibration.png`.
   **Notebook ini JANGAN dihapus setelah VT dipilih** — ini bukti/dokumentasi ke pembimbing,
   pelajaran dari `clean-rdkit` yang sempat gak bisa menunjukkan bukti kalibrasi VT-nya karena
   dulu dicoba interaktif dan tidak disimpan.
5. VT pemenang di-hardcode di `notebooks/04_baseline.ipynb` (`WINNING_VT = ...`), dan dari situ
   dipakai konsisten ke SEMUA tahap berikutnya (ACO, tuning, 10 seed multiseed) — TIDAK ada dua
   jalur VT yang jalan sampai akhir. 2 VT itu cuma hidup di tahap kalibrasi (murah, cepat,
   baseline-only, 1 seed); begitu menang satu, ACO dan multiseed cuma jalan sekali.

**SUDAH DIKERJAKAN — hasil kalibrasi:** kandidat yang diuji VT=0,022 (274 fitur) vs VT=0,026
(213 fitur). **Pemenang: VT=0,026** — unggul AUC di 3/4 kernel (rbf, poly, linear), fitur lebih
ringkas. Sigmoid sendirian lebih baik di VT=0,022, tapi tetap ikut VT=0,026 (satu skema untuk
semua kernel, lihat alasan lengkap + angka di kesimpulan `03_vt_calibration.ipynb`). VT=0,026
sudah di-hardcode di `04_baseline.ipynb`.

## Baseline

- **Hanya `baseline-default`** (parameter default, TANPA tuning). **`baseline-tuned` DIHAPUS**
  dari eksperimen ini (arahan Pak Isman) — narasi yang diinginkan: baseline-default (titik
  paling bawah) → ACO-tuned (hasil akhir), progresif, bukan perbandingan terkontrol
  tuned-vs-tuned.
- Baseline-default WAJIB melaporkan: AUC, AUC-PR, accuracy, precision, recall, F1, confusion
  matrix (TN/FP/FN/TP) — bukan cuma AUC/AUC-PR/F1 seperti di `clean-rdkit`.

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

**`engine/evaluation.py` DITAMBAHIN** (belum ada di `clean-rdkit` juga — nambahnya sekali buat
dua eksperimen sekaligus, tapi implementasi & filenya independen per folder): tambahkan
`accuracy_score`, `precision_score`, `recall_score`, `confusion_matrix` (TN/FP/FN/TP) ke fungsi
`score_model()`, selain metrik yang sudah ada (auc_train, auc_test, gap, auc_pr, f1, f1_tuned).

`pipeline.py` disesuaikan: hapus langkah `baseline-tuned` dari fungsi `baseline()` (cuma
default-nya saja yang dihitung & disimpan).

## Split & evaluasi

- Split **70/30 stratified**, sama seperti `clean-rdkit` (`train_test_split`, per seed).
- Semua tuning (Optuna) dan pemilihan threshold F1 **wajib pakai `cross_val_score` /
  `cross_val_predict`** (5-fold StratifiedKFold) — ini sudah otomatis dari `engine/tuning.py`
  dan `engine/evaluation.py` yang di-reuse, tidak perlu kerjaan tambahan.

## Struktur folder (kondisi saat ini)

```
experiment 7-v1 (renew fp-only)/
├── plan.md                          # file ini
├── data/
│   ├── raw/nr-aromatase.smiles      # salinan lokal data mentah (MD5 identik sumber project)
│   ├── clean_molecules.csv          # 5570 molekul (output notebook 01)
│   └── processed/
│       ├── features/                # X.npy, y.npy, ids.npy -- 5569 x 1024 (output notebook 02)
│       └── split/                   # train_idx, test_idx, vt_mask -- seed 42 (output notebook 04)
├── engine/
│   ├── __init__.py, aco.py, features.py, tuning.py   # copy persis dari clean-rdkit
│   └── pipeline.py, evaluation.py   # dimodifikasi: baseline-tuned dihapus, metrik baru
├── notebooks/
│   ├── 01_preprocessing.ipynb       # SELESAI -- RDKit standardize + dedup, 5570 molekul
│   ├── 02_assemble.ipynb            # SELESAI -- Morgan FP 1024-bit, 5569 molekul
│   ├── 03_vt_calibration.ipynb      # SELESAI -- VT=0,026 terpilih (213 fitur), JANGAN dihapus
│   ├── 04_baseline.ipynb            # SELESAI -- baseline-default resmi, split+VT tersimpan
│   ├── 05_feature_selection_aco.ipynb   # SIAP JALAN -- belum dieksekusi penuh (config asli)
│   ├── 06_hyperparameter_tuning.ipynb   # SIAP JALAN -- belum dieksekusi penuh
│   ├── 07_evaluation.ipynb          # SIAP JALAN -- belum dieksekusi penuh
│   └── 08_multiseed.ipynb           # SIAP JALAN -- belum dieksekusi penuh (10 seed [42..51])
├── results/
│   ├── vt_calibration.csv, baseline.csv     # ADA (dari 03, 04)
│   └── aco_config.json, aco_subsets.json, aco_history.json, aco_tuned.csv,
│         comparison_final.csv, multiseed_raw.csv, multiseed_summary.csv   # dibuat pas 05-08 jalan
├── figures/
│   ├── vt_calibration.png           # ADA (dari 03)
│   └── aco_convergence.png, confusion_matrices.png, roc_pr_curves.png,
│         tuning_convergence_seed42.png   # dibuat pas 05-07 jalan
├── models/                          # svm_<kernel>.joblib, dibuat pas 06 jalan
└── RINGKASAN.md                     # BELUM ditulis -- setelah semua hasil ada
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
setelah ekstraksi fingerprint (notebook 02), VT=0,026 tetap menang di kalibrasi (notebook 03),
213 fitur dan split 3898/1671 di baseline (notebook 04). Kalau ada yang beda, berhenti dan cek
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

- [x] Folder & struktur dibuat
- [x] `plan.md` ditulis
- [x] `engine/` di-copy + `evaluation.py` ditambah metrik baru + smoke-tested
- [x] Notebook 01-04 ditulis & dijalankan (Mac) -- 5570/5569 molekul, VT=0,026 terpilih
- [x] Notebook 05-08 ditulis & di-smoke-test (Mac) -- siap dieksekusi penuh
- [ ] Notebook 05-08 dijalankan PENUH di Windows (lihat "Cara jalanin di Windows" di atas)
- [ ] `figures/multiseed_bar.png`, `multiseed_boxplot.png`, `comparison_auc.png` dibuat dari data 10-seed asli
- [ ] `RINGKASAN.md` ditulis setelah semua hasil ada

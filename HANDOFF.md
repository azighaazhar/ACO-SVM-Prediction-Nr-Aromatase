# HANDOFF — Catatan untuk Menjalankan di Windows

Dokumen ini merangkum kondisi project ACO-SVM saat serah terima dari sesi
pengembangan (di macOS, tanpa library terinstall) untuk dilanjutkan & dijalankan
di Windows (ASUS TUF F15, 16GB RAM). **Seluruh kode di bawah ini belum pernah
di-run/di-test** — hanya divalidasi syntax (`.py`) dan struktur JSON (`.ipynb`).
Verifikasi pertama dilakukan di Windows.

---

## 1. Status: Apa yang Sudah Dibuat

| File | Isi | Tahap Proposal | Test-run? |
|------|-----|----------------|-----------|
| `.gitignore`, `README.md`, `requirements.txt` | Scaffolding | — | n/a |
| `notebooks/01_preprocessing.ipynb` | SMILES → Morgan FP, split | 3.1 | ❌ belum |
| `notebooks/02_baseline_svm.ipynb` | Variance Threshold + baseline SVM | 3.2, 3.3 | ❌ belum |
| `aco.py` | Modul inti algoritma ACO | 3.2 | ❌ belum (syntax OK) |
| `notebooks/03_feature_selection_aco.ipynb` | Jalankan ACO S-1..S-4 | 3.2 | ❌ belum |
| `notebooks/04_hyperparameter_tuning.ipynb` | Grid Search per kernel | 3.4 | ❌ belum |
| `notebooks/05_evaluation.ipynb` | Evaluasi + perbandingan | 3.5 | ❌ belum |

---

## 2. Cara Menjalankan (urutan wajib)

```bash
# 1. Setup environment
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

# 2. Jalankan notebook BERURUTAN:
#    01 -> 02 -> 03 (quick test dulu!) -> 03 (full) -> 04 -> 05
jupyter notebook
```

**Alur data antar notebook** (jangan lompat urutan):
- `01` menghasilkan `Data/processed/{X,y,train_idx,test_idx,sample_ids}.npy`
- `02` butuh output `01` → menghasilkan `results/baseline.csv`
- `03` butuh output `01` → menghasilkan `Data/processed/aco/{S-x}_features.npy`
- `04` butuh output `03` (FULL RUN) → menghasilkan `results/models/{S-x}_best.joblib`
- `05` butuh output `02`, `03`, `04` → menghasilkan evaluasi final

---

## 3. LANGKAH KRITIS — Benchmark ACO Sebelum Full Run

Notebook `03` adalah tahap **paling berat** (semut × 100 iterasi × 5-fold CV × 4 skenario).
Di dalamnya ada toggle:

```python
QUICK_TEST = True   # WAJIB jalankan ini dulu (hanya 3 iterasi)
```

1. Run `03` dengan `QUICK_TEST = True` → notebook otomatis cetak **estimasi waktu run penuh**.
2. Lihat estimasinya. Kalau wajar (mis. < 1-2 jam), set `QUICK_TEST = False` lalu run ulang.
3. Kalau terlalu lama, opsi mempercepat (ubah di cell Konfigurasi notebook 03):
   - Naikkan `N_JOBS` (TUF 16GB kuat sampai 6-8; mulai 4).
   - Turunkan `SUBSET_FRAC` (mis. 0.05) → subset lebih kecil, SVM lebih cepat.
   - **Jangan** turunkan `CV_FOLDS` di bawah 5 tanpa sepakat (proposal pakai 5-fold).

---

## 4. Yang PERLU DIVERIFIKASI / Potensi Masalah

1. **Jumlah fitur lolos Variance Threshold (PENTING).**
   Morgan FP sparse; `Vt=0.2` menyisakan fitur sangat sedikit (hanya bit dengan
   proporsi '1' di rentang 0.276–0.724). Cek output cell VT di notebook `02`/`03`.
   Jika `Vt=0.2` menyisakan terlalu sedikit fitur (mis. < 20), diskusikan dengan
   pembimbing — **jangan ubah diam-diam**, ini sesuai proposal.

2. **API RDKit.** Kode pakai `rdFingerprintGenerator.GetMorganGenerator(...)`
   (API modern, rdkit >= 2023.09). Jika versi rdkit berbeda dan error, itu titik
   pertama yang perlu dicek.

3. **Waktu ACO.** Estimasi belum pernah diukur di hardware nyata. Benchmark dulu (bagian 3).

4. **`n_jobs` vs RAM.** Jika muncul MemoryError / swap saat notebook 03/04,
   turunkan `N_JOBS`.

---

## 5. Keputusan Desain yang Tidak Eksplisit di Proposal

Poin-poin ini **dipilih saat implementasi** (proposal tidak merincinya). Siapkan
jawaban ini bila ditanya penguji:

| Aspek | Keputusan | Alasan |
|-------|-----------|--------|
| Kernel evaluator di dalam ACO | SVC RBF (default) | Netral antar kernel, tidak membiaskan subset ke arah linear |
| Fitness ACO | Rata-rata F1 dari 5-fold stratified CV | F1 robust terhadap imbalance; 5-fold sesuai proposal |
| Heuristik η | Mutual information fitur→label (dihitung sekali) | Relevansi fitur ke target; proposal tak merinci rumus η |
| Update feromon | Elitist (hanya semut terbaik iterasi deposit) | Sesuai teks Persamaan 3 proposal |
| Ukuran subset per semut | 10% fitur hasil VT (`subset_frac=0.1`) | Sejalan tujuan reduksi dimensi; dapat diubah |
| Baseline | 2 baseline (per nilai Vt) | Perbandingan adil: ruang fitur awal sama dengan skenario ACO |
| Preprocessing | Tanpa salt-stripping / scaling | Setia pada proposal (tidak disebut); Morgan FP biner |

---

## 6. Ringkasan Dataset (hasil inspeksi file mentah)

- `Data/nr-aromatase.smiles`: 7.226 baris, tab-separated, tanpa header.
- Kolom: `SMILES` | `Sample_ID` | `label` (0/1).
- Distribusi label: **6866 negatif (0) vs 360 positif (1)** → hanya ~4,98% aktif
  (sangat imbalance → dasar penggunaan `class_weight='balanced'` + F1-score).
- Tidak ada label kosong pada file ini (tetap di-handle di notebook 01,
  termasuk SMILES yang gagal di-parse RDKit).

---

## 7. Reproducibility

- Semua `random_state = 42` (split, CV, ACO).
- Path pakai `pathlib` → jalan di Windows & macOS tanpa ubah kode.
- `Data/processed/` dan `results/models/` di-gitignore (regenerable). Untuk
  memindahkan hasil antar laptop, jalankan ulang notebook atau salin folder tsb manual.

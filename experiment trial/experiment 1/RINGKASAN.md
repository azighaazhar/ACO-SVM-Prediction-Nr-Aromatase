# Eksperimen 1 — ACO-SVM Sesuai Proposal (Baseline Pertama)

**Tanggal run:** 8 Juli 2026
**Tujuan:** Menjalankan pipeline **persis sesuai proposal** (Bab 3) untuk melihat performa
awal dan menguji hipotesis *"ACO sebagai seleksi fitur meningkatkan performa SVM dibanding
SVM tanpa seleksi fitur"*. Ini eksperimen **titik nol** — seluruh eksperimen berikutnya
(E2–E5) adalah perbaikan dari sini.

> **Catatan arsip:** file hasil E1 sempat tertimpa oleh Eksperimen 2 (menulis ke folder
> `results/` yang sama). Isi folder ini dipulihkan dari catatan angka & log asli:
> `comparison_f1.png` = **asli**; CSV = **rekonstruksi dari angka asli**;
> `confusion_matrices.png` & `aco_convergence.png` = **di-regenerate dari data asli**
> (konvergensi diparse penuh 100 iterasi dari log run). Angka identik dengan run asli.

---

## Pipeline Lengkap (notebook 01 → 05)

### nb01 — Preprocessing & Representasi Fitur
- **Dataset:** Tox21 NR-Aromatase (NCATS–NIH), 7.226 senyawa (SMILES, Sample_ID, label).
- **Cleaning:** 2 SMILES gagal di-parse RDKit dibuang → **7.224 senyawa valid**. Label kosong: 0.
- **Representasi fitur:** **Morgan Fingerprint radius 2, 2.048-bit** (RDKit `rdFingerprintGenerator`).
- **Distribusi kelas:** **4,98% aktif/toksik** (360 dari 7.224) — imbalance parah.
- **Split:** stratified 80/20 → **latih 5.779 / uji 1.445** (uji berisi 72 senyawa toksik).

### nb02 — Variance Threshold + Baseline SVM
- **Variance Threshold** (di-fit pada data latih), diuji dua nilai sesuai proposal:
  - Vt = 0,1 → **29 fitur** lolos (dari 2.048)
  - Vt = 0,2 → **10 fitur** lolos
- **Baseline SVM:** 4 kernel (linear, poly, rbf, sigmoid), parameter **default** (C=1,0,
  γ=scale), `class_weight='balanced'`, per nilai Vt. Baseline terbaik tiap Vt:

  | Vt | Kernel terbaik | Accuracy | Precision | Recall | F1 |
  |----|----------------|----------|-----------|--------|-----|
  | 0,1 | rbf | 0,875 | 0,210 | 0,542 | **0,302** |
  | 0,2 | rbf | 0,667 | 0,095 | 0,667 | **0,166** |

### nb03 — Seleksi Fitur ACO
- **Parameter ACO (Tabel 3 proposal):** 100 iterasi, α=1, β=2, ρ=0,5, τ₀=1,0, Q=1,0.
  Dua konfigurasi jumlah semut: **ACO-1 = 20 semut**, **ACO-2 = 30 semut**.
- **Evaluator:** SVC RBF (default). **Fitness: F1-score** (rata-rata 5-fold stratified CV).
- **Ukuran subset:** `subset_frac = 0,1` → **3 fitur** (Vt=0,1) / **1 fitur** (Vt=0,2).
- **Heuristik η:** mutual information fitur→label. **Update feromon:** elitist.
- **4 skenario:** S-1 (Vt0,1;20), S-2 (Vt0,2;20), S-3 (Vt0,1;30), S-4 (Vt0,2;30).

  | Skenario | Vt | Semut | Fitur VT | Subset | Best CV F1 | Waktu |
  |----------|-----|-------|----------|--------|-----------|-------|
  | S-1 | 0,1 | 20 | 29 | 3 | 0,187 | ~34 mnt |
  | S-2 | 0,2 | 20 | 10 | 1 | 0,135 | ~31 mnt |
  | S-3 | 0,1 | 30 | 29 | 3 | 0,186 | ~47 mnt |
  | S-4 | 0,2 | 30 | 10 | 1 | 0,135 | ~43 mnt |

### nb04 — Hyperparameter Tuning (Grid Search)
- **Grid Search** 5-fold stratified CV, **scoring: F1**, per kernel (ruang parameter Tabel 5),
  di atas subset fitur hasil ACO.
- Parameter terbaik terpilih per skenario:
  - S-1 / S-3: **poly** `{C:1, degree:3, gamma:0.1}` (CV F1 0,180)
  - S-2 / S-4: **linear** `{C:0.1}` (CV F1 0,134)

### nb05 — Evaluasi (data uji)
- Metrik: accuracy, precision, recall, F1 + confusion matrix. **Belum ada AUC / threshold tuning**
  (keduanya ditambahkan mulai E2/E3).

---

## Hasil Utama
**Hipotesis TIDAK terbukti — ACO-SVM kalah dari baseline di keempat skenario.**

| Skenario | Fitur | Baseline F1 | ACO-SVM F1 | ΔF1 | Confusion (TN/FP/FN/TP) |
|----------|-------|-------------|------------|-----|-------------------------|
| S-1 / S-3 | 3 | 0,302 (rbf) | 0,161 (poly) | **−0,142** | 1239 / 134 / 54 / 18 |
| S-2 / S-4 | 1 | 0,166 (rbf) | 0,129 (linear) | **−0,037** | 520 / 853 / 8 / 64 |

- Skenario ACO-SVM > baseline = **0 dari 4**; rata-rata ΔF1 = **−0,089**.

## Temuan Kunci
1. **VT terlalu agresif.** Vt 0,1/0,2 menyisakan 29/10 fitur, lalu ACO memangkas lagi jadi
   1–3 fitur → informasi diskriminatif hilang. Baseline pakai seluruh fitur VT sehingga unggul.
2. **S-2/S-4 (subset 1 fitur) degenerate:** recall tinggi (0,889) tapi **853 false positive**,
   akurasi anjlok ke 0,404 — model praktis menebak hampir semua positif.
3. **Jumlah semut tidak berpengaruh** (S-1 ≈ S-3, S-2 ≈ S-4) — konsisten di semua eksperimen.

## Catatan / Limitasi
- Fitness ACO **dan** scoring GridSearch masih **F1-score** (metrik terikat satu ambang) —
  ini titik yang diubah ke **AUC-ROC** di E2 karena lebih robust untuk data imbalance.
- Akar masalah (VT terlalu sempit) diperbaiki di **E2** (Vt 0,01/0,015 → 512/320 fitur).

## Kesimpulan
Eksperimen valid tetapi hasil negatif. Menjadi **dasar perbaikan Eksperimen 2** (perlebar VT +
pindah objektif ke AUC-ROC).

## Isi Folder
| File | Asal | Keterangan |
|------|------|-----------|
| `baseline.csv` | rekonstruksi | Baseline SVM 4 kernel × 2 Vt |
| `aco_summary.csv` | rekonstruksi | Ringkasan ACO per skenario (best F1 CV, waktu) |
| `gridsearch_best.csv` | rekonstruksi | Kernel & param terbaik per skenario |
| `gridsearch_per_kernel.csv` | rekonstruksi | F1 CV semua kernel per skenario |
| `final_evaluation.csv` | rekonstruksi | Metrik data uji + confusion matrix |
| `comparison_baseline_vs_acosvm.csv` | rekonstruksi | Perbandingan F1 baseline vs ACO-SVM |
| `comparison_f1.png` | **asli** | Grafik batang F1 baseline vs ACO-SVM |
| `confusion_matrices.png` | regenerate | Confusion matrix 4 skenario |
| `aco_convergence.png` | regenerate | Kurva konvergensi ACO (100 iterasi) |

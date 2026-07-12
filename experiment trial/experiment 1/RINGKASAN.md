# Eksperimen 1 — ACO-SVM Sesuai Proposal (Baseline Pertama)

**Tanggal run:** 8 Juli 2026
**Tujuan:** Menjalankan pipeline persis sesuai proposal untuk melihat performa awal
dan menguji hipotesis "ACO sebagai seleksi fitur meningkatkan performa SVM".

> Catatan arsip: file hasil E1 sempat tertimpa oleh Eksperimen 2 (menulis ke folder
> `results/` yang sama). Isi folder ini dipulihkan dari catatan angka & log asli:
> `comparison_f1.png` = **asli**; CSV = **rekonstruksi dari angka asli**;
> `confusion_matrices.png` & `aco_convergence.png` = **di-regenerate dari data asli**
> (konvergensi diparse penuh 100 iterasi dari log run). Angka identik dengan run asli.

## Konfigurasi
| Aspek | Nilai |
|-------|-------|
| Representasi | Morgan Fingerprint radius 2, 2048-bit |
| Variance Threshold | **Vt = 0,1 dan 0,2** (sesuai proposal) |
| Fitur lolos VT | Vt=0,1 → **29**; Vt=0,2 → **10** (dari 2048) |
| ACO | 20 semut (ACO-1) & 30 semut (ACO-2), 100 iterasi, α=1, β=2, ρ=0,5, τ₀=1, Q=1 |
| Ukuran subset ACO | `subset_frac=0,1` → **3 fitur (Vt=0,1)** / **1 fitur (Vt=0,2)** |
| **Fitness ACO** | **F1-score** (rata-rata 5-fold stratified CV) |
| **Scoring GridSearch** | **F1-score** |
| Kernel | 4 (linear, poly, rbf, sigmoid), `class_weight=balanced` |
| Metrik evaluasi | accuracy, precision, recall, F1 |

Skenario: S-1 (Vt0,1;20), S-2 (Vt0,2;20), S-3 (Vt0,1;30), S-4 (Vt0,2;30).

## Hasil Utama
**Hipotesis TIDAK terbukti — ACO-SVM kalah dari baseline di keempat skenario.**

| Skenario | Baseline F1 | ACO-SVM F1 | ΔF1 |
|----------|-------------|------------|-----|
| S-1 / S-3 | 0,302 (rbf) | 0,161 (poly) | −0,142 |
| S-2 / S-4 | 0,166 (rbf) | 0,129 (linear) | −0,037 |

- Skenario ACO-SVM > baseline = **0 dari 4**; rata-rata ΔF1 = **−0,089**.
- **Penyebab:** VT terlalu agresif (sisa 29/10 fitur) lalu ACO memangkas jadi 1–3
  fitur → informasi diskriminatif hilang; baseline pakai seluruh fitur VT.
- **Jumlah semut tidak berpengaruh** (S-1 ≈ S-3, S-2 ≈ S-4).
- S-2/S-4 (subset 1 fitur) degenerate: recall tinggi tapi 853 false positive, akurasi 0,40.

## Kesimpulan
Baseline eksperimen valid tapi hasil negatif. Menjadi dasar perbaikan di Eksperimen 2
(perlebar VT + pindah objektif ke AUC-ROC).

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

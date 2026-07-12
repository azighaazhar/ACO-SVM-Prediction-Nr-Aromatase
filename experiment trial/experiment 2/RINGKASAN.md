# Eksperimen 2 — VT Diperlebar + Objektif AUC-ROC

**Tanggal run:** 12 Juli 2026
**Tujuan:** Memperbaiki Eksperimen 1 dengan memperlebar ruang fitur dan memakai
AUC-ROC sebagai objektif optimasi (atas arahan pembimbing).

> Semua file di folder ini adalah **hasil asli** run Eksperimen 2 (disalin dari `results/`).

## Perubahan dari Eksperimen 1
| Aspek | Eksperimen 1 | **Eksperimen 2** |
|-------|--------------|------------------|
| Variance Threshold | Vt 0,1 / 0,2 | **Vt 0,01 / 0,015** |
| Fitur lolos VT | 29 / 10 | **512 / 320** |
| Ukuran subset ACO | 3 / 1 fitur | **51 / 32 fitur** (subset_frac 0,1) |
| Fitness ACO | F1-score | **AUC-ROC** |
| Scoring GridSearch | F1-score | **AUC-ROC** |
| Metrik evaluasi | acc, prec, rec, F1 | **+ AUC-ROC** (semua tetap) |
| Struktur skenario | 2 Vt × 2 semut | Vt{0,01;0,015} × semut{20;30} |

Skenario: S-1 (Vt0,01;20), S-2 (Vt0,015;20), S-3 (Vt0,01;30), S-4 (Vt0,015;30).
Parameter inti ACO (α, β, ρ, iterasi=100) tetap sesuai proposal.

## Hasil Utama
### Kabar bagus: performa absolut melompat, kompetitif dengan literatur
| Skenario | Vt | Fitur | **AUC uji** | CV AUC | Gap (overfit) | F1 |
|----------|-----|-------|-------------|--------|---------------|-----|
| S-1 | 0,01 | 51 | **0,782** | 0,821 | 0,039 | 0,212 |
| S-2 | 0,015 | 32 | 0,771 | 0,804 | 0,034 | 0,242 |
| S-3 | 0,01 | 51 | 0,768 | 0,821 | 0,053 | 0,204 |
| S-4 | 0,015 | 32 | 0,725 | 0,808 | 0,083 | 0,216 |

- AUC uji ACO-SVM **0,73–0,78 → di atas literatur** (Dan et al. 0,6856).
- **Overfit ringan** (gap CV-uji 0,03–0,08) → Vt=0,01 tidak overfit.
- Baseline baru: **AUC 0,84 / F1 0,52** (jauh di atas E1 yang F1 maks 0,30).

### Kabar yang disikapi: ACO-SVM masih < baseline
| Skenario | Baseline AUC | ACO-SVM AUC | Δ AUC |
|----------|--------------|-------------|-------|
| S-1 | 0,836 | 0,782 | −0,054 |
| S-2 | 0,822 | 0,771 | −0,051 |
| S-3 | 0,836 | 0,768 | −0,068 |
| S-4 | 0,822 | 0,725 | −0,097 |

- Hipotesis "ACO > baseline" **belum terbukti** (0 dari 4 menang).
- **Penyebab:** di Morgan FP hampir semua 512 fitur menyumbang; memotong ke 51 fitur
  membuang sedikit info → baseline (pakai semua fitur) sulit dikalahkan lewat seleksi.
- **F1 rendah karena ambang keputusan** (recall tinggi ~0,61, precision rendah ~0,13
  di ambang 0,5); AUC/ranking-nya justru bagus. Bisa diperbaiki dengan threshold tuning.
- **Jumlah semut tetap tidak berpengaruh** (S-1 0,782 ≥ S-3 0,768).

### Temuan tambahan (train vs test): ACO-SVM lebih tahan overfitting
| Model | AUC train | AUC test | Gap |
|-------|-----------|----------|-----|
| Baseline (rbf, 512 fitur) | **0,997** | 0,836 | **0,161** |
| ACO-SVM S-1 (rbf, 51 fitur) | 0,882 | 0,782 | **0,100** |

- Baseline mencapai AUC uji lebih tinggi **tapi dengan overfit berat** (AUC train
  ~0,997 → hampir menghafal data latih; gap 0,16–0,20).
- ACO-SVM overfit **lebih ringan** (gap ~0,10) berkat fitur jauh lebih sedikit (51 vs 512).
- **Nilai jual seleksi fitur ACO:** model lebih generalis/robust (gap train-uji lebih
  kecil) dengan 10% fitur, meski AUC uji absolutnya sedikit lebih rendah.
- Lihat kolom `auc_train`, `cv_auc`, `auc_test`, `gap_train_test`, `gap_cv_test` di
  `final_evaluation.csv` (ACO-SVM) dan `auc_train`/`auc_test`/`gap_train_test` di
  `baseline.csv`.

## Kesimpulan
Perbaikan VT + AUC menaikkan performa absolut secara drastis (kompetitif literatur),
tapi ACO-SVM masih di bawah baseline all-features. Nilai jual: ACO-SVM mencapai AUC
~0,78 dengan **hanya 10% fitur** (51 vs 512).

## Rencana Lanjutan (kandidat Eksperimen 3)
1. Perbesar subset ACO (`subset_frac` 0,2–0,3) → mendekati/menyamai baseline.
2. Threshold tuning → memperbaiki F1.
3. Tambah baseline "SVM tuned di semua fitur" → pisahkan kontribusi seleksi vs tuning.
4. (cadangan) BACO.

## Isi Folder (semua asli hasil run)
| File | Keterangan |
|------|-----------|
| `baseline.csv` | Baseline SVM 4 kernel × 2 Vt (+ kolom AUC-ROC) |
| `aco_summary.csv` | Ringkasan ACO per skenario (best AUC CV, waktu) |
| `gridsearch_best.csv` | Kernel & param terbaik per skenario |
| `gridsearch_per_kernel.csv` | AUC CV semua kernel per skenario |
| `final_evaluation.csv` | Metrik uji + AUC + cv_auc + gap overfit + confusion |
| `comparison_baseline_vs_acosvm.csv` | Perbandingan AUC & F1 baseline vs ACO-SVM |
| `comparison_auc.png` | Grafik batang AUC baseline vs ACO-SVM |
| `confusion_matrices.png` | Confusion matrix 4 skenario |
| `aco_convergence.png` | Kurva konvergensi ACO (AUC, 100 iterasi) |

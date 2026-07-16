# Eksperimen 2 — VT Diperlebar + Objektif AUC-ROC

**Tanggal run:** 12 Juli 2026
**Tujuan:** Memperbaiki Eksperimen 1 yang gagal (fitur terlalu sedikit) dengan **memperlebar
ruang fitur** (Vt lebih kecil) dan **memindahkan objektif optimasi ke AUC-ROC** (atas arahan
pembimbing, karena F1 terikat satu ambang dan kurang cocok untuk data imbalance).

> Semua file di folder ini adalah **hasil asli** run Eksperimen 2 (disalin dari `results/`).

---

## Pipeline Lengkap (notebook 01 → 05)

### nb01 — Preprocessing & Representasi Fitur *(sama seperti E1, tidak berubah)*
- **Dataset:** Tox21 NR-Aromatase, 7.226 senyawa → 2 SMILES invalid dibuang → **7.224 valid**.
- **Representasi fitur:** **Morgan Fingerprint radius 2, 2.048-bit** (RDKit).
- **Distribusi kelas:** **4,98% aktif** (360/7.224) — imbalance parah.
- **Split:** stratified 80/20 → latih 5.779 / uji 1.445 (72 senyawa toksik di data uji).

### nb02 — Variance Threshold + Baseline SVM
- **Variance Threshold** diperkecil dari E1: **Vt = 0,01 → 512 fitur**; **Vt = 0,015 → 320 fitur**
  (E1 hanya menyisakan 29/10 fitur — inilah akar kegagalan E1).
- **Baseline SVM:** 4 kernel default (C=1, γ=scale), `class_weight='balanced'`, **kini + AUC-ROC
  train/test**. Baseline terbaik tiap Vt:

  | Vt | Kernel | AUC train | **AUC test** | Gap | F1 |
  |----|--------|-----------|--------------|-----|-----|
  | 0,01 | rbf | 0,997 | **0,836** | 0,161 | 0,520 |
  | 0,015 | rbf | 0,996 | **0,822** | 0,174 | 0,496 |

  → Baseline AUC uji tinggi **tapi overfit berat** (AUC train ~0,997).

### nb03 — Seleksi Fitur ACO
- **Parameter ACO:** 100 iterasi, α=1, β=2, ρ=0,5, τ₀=1, Q=1 (sesuai proposal). Semut: 20 & 30.
- **Ukuran subset:** `subset_frac = 0,1` → **51 fitur** (Vt=0,01) / **32 fitur** (Vt=0,015).
- **Evaluator:** SVC RBF. **Fitness: AUC-ROC** (rata-rata 5-fold stratified CV) — *diubah dari F1*.
- **4 skenario:** S-1 (Vt0,01;20), S-2 (Vt0,015;20), S-3 (Vt0,01;30), S-4 (Vt0,015;30). Waktu ~2j54m.

### nb04 — Hyperparameter Tuning (Grid Search)
- Grid Search 5-fold CV, **scoring: AUC-ROC** (*diubah dari F1*), per kernel. Parameter terbaik:
  - S-1 / S-3: **rbf** `{C:0.1, gamma:1}`
  - S-2: **poly** `{C:1, degree:3, gamma:0.1}` · S-4: **poly** `{C:1, degree:2, gamma:0.1}`

### nb05 — Evaluasi (data uji)
- Metrik: accuracy, precision, recall, F1, **+ AUC-ROC** dan gap train/cv/test. Belum ada threshold tuning.

---

## Yang Berubah dari Eksperimen 1
Vt 0,1/0,2 → **0,01/0,015** (fitur 29/10 → **512/320**); subset 3/1 → **51/32**; fitness & scoring
F1 → **AUC-ROC**; metrik evaluasi **+ AUC-ROC**. Parameter inti ACO tetap.

## Hasil Utama

### Performa absolut melompat — kompetitif dengan literatur
| Skenario | Vt | Kernel | Fitur | **AUC uji** | CV AUC | Gap CV-uji | F1 |
|----------|-----|--------|-------|-------------|--------|-----------|-----|
| S-1 | 0,01 | rbf | 51 | **0,782** | 0,821 | 0,039 | 0,212 |
| S-2 | 0,015 | poly | 32 | 0,771 | 0,804 | 0,034 | 0,242 |
| S-3 | 0,01 | rbf | 51 | 0,768 | 0,821 | 0,053 | 0,204 |
| S-4 | 0,015 | poly | 32 | 0,725 | 0,808 | 0,083 | 0,216 |

→ AUC uji **0,73–0,78, di atas literatur** (Dan et al. 0,686).

### ACO-SVM masih < baseline (AUC uji)
| Skenario | Baseline AUC | ACO-SVM AUC | Δ AUC |
|----------|--------------|-------------|-------|
| S-1 | 0,836 | 0,782 | −0,054 |
| S-2 | 0,822 | 0,771 | −0,051 |
| S-3 | 0,836 | 0,768 | −0,068 |
| S-4 | 0,822 | 0,725 | −0,097 |

**0 dari 4** skenario menang. Hipotesis belum terbukti.

### Temuan penting (train vs test): ACO-SVM lebih tahan overfitting
| Model | AUC train | AUC test | Gap |
|-------|-----------|----------|-----|
| Baseline (rbf, 512 fitur) | **0,997** | 0,836 | **0,161** |
| ACO-SVM S-1 (rbf, 51 fitur) | 0,882 | 0,782 | **0,100** |

Baseline unggul AUC uji **tapi dengan menghafal data latih** (train ~0,997). ACO-SVM overfit
lebih ringan (gap ~0,10) dengan **hanya 10% fitur** (51 vs 512).

## Temuan Kunci
1. **Akar masalah E1 terbukti benar** (VT terlalu agresif): perlebar fitur → AUC melonjak.
2. **ACO-SVM < baseline pada AUC uji** karena di Morgan FP hampir semua 512 fitur menyumbang;
   memangkas ke 51 membuang sedikit info → baseline all-features sulit dikalahkan lewat seleksi.
3. **F1 rendah karena ambang keputusan** (recall ~0,61, precision ~0,13 di ambang 0,5), bukan
   model jelek — AUC/ranking bagus → akan diperbaiki dengan threshold tuning (E3).
4. **Jumlah semut tidak berpengaruh** (S-1 0,782 ≥ S-3 0,768).

## Catatan / Limitasi
- Belum ada threshold tuning → F1 belum dioptimasi (ditambahkan di E3).
- Belum ada baseline yang di-tuning sebagai pembanding adil (ditambahkan di E4).

## Kesimpulan
Perbaikan VT + AUC menaikkan performa absolut secara drastis (kompetitif literatur), tapi
ACO-SVM masih di bawah baseline all-features. Nilai jual: AUC ~0,78 dengan **10% fitur** &
lebih robust. Dasar perbaikan E3 (perbesar subset + threshold tuning).

## Isi Folder (semua asli hasil run)
| File | Keterangan |
|------|-----------|
| `baseline.csv` | Baseline SVM 4 kernel × 2 Vt (+ AUC-ROC train/test) |
| `aco_summary.csv` | Ringkasan ACO per skenario (best AUC CV, waktu) |
| `gridsearch_best.csv` · `gridsearch_per_kernel.csv` | Param terbaik & AUC CV per kernel |
| `final_evaluation.csv` | Metrik uji + AUC + cv_auc + gap overfit + confusion |
| `comparison_baseline_vs_acosvm.csv` | Perbandingan AUC & F1 baseline vs ACO-SVM |
| `comparison_auc.png` · `confusion_matrices.png` · `aco_convergence.png` | Grafik hasil |

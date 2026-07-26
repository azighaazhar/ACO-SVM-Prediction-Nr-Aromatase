# PROGRESS — Eksekusi & Catatan TA ACO-SVM

Living document: progres eksekusi, hasil tiap eksperimen, keputusan desain,
kekurangan + penyebab, arahan pembimbing, dan langkah berikutnya.

**Terakhir diperbarui:** 25 Juli 2026 (setelah Eksperimen 6-v1 — data bersih + hybrid FP+descriptors)
**Environment:** Windows 11, Python 3.12.4 (venv `.venv`), VSCode + `ipykernel 6.31.0`.
Full run headless via `nbconvert` (`N_JOBS=6`). Library: numpy, pandas, scikit-learn,
rdkit, matplotlib, seaborn.

> **TL;DR**
> - **Eksperimen 1** (sesuai proposal, Vt 0,1/0,2 + fitness F1): hipotesis GAGAL —
>   ACO-SVM kalah baseline (rata-rata ΔF1 −0,089). Sebab: ruang fitur terlalu sempit
>   (29/10 fitur) lalu dipangkas jadi 1–3 fitur.
> - **Eksperimen 2** (Vt 0,01/0,015 + objektif AUC-ROC, atas arahan pembimbing):
>   performa absolut **melompat & kompetitif literatur** (ACO-SVM AUC uji 0,73–0,78 vs
>   literatur 0,686). Tapi ACO-SVM **masih < baseline** pada AUC uji (ΔAUC −0,05..−0,10).
>   **Namun** analisis train-vs-test menunjukkan **ACO-SVM jauh lebih tahan overfitting**
>   (gap train-uji ~0,10 vs baseline ~0,16) — ini nilai jual seleksi fitur.
> - **Eksperimen 3** (subset diperbesar 0,10→0,25 = 128/80 fitur + threshold tuning):
>   **TEROBOSAN — hipotesis TERBUKTI di S-2** (ACO-SVM AUC 0,826 > baseline 0,822).
>   S-3 nyaris seri (−0,008); gap hampir tertutup di semua skenario; overfit tetap lebih
>   rendah dari baseline; threshold tuning menaikkan F1 (S-2/S-4 ~0,33→0,41).
> - **Eksperimen 4** (pembanding adil + sensitivitas ACO): baseline yang di-TUNING ternyata
>   lebih kuat (AUC 0,85) → ACO-SVM di bawahnya tipis (−0,02..−0,045), TAPI menang vs baseline
>   default (proposal) & jauh lebih hemat fitur/robust. Sensitivitas: **pop 40 & β=3 menaikkan**
>   ACO-SVM (test AUC 0,811→0,823) — hipotesis pop-besar terbukti di lompatan 20→40.
> - **Eksperimen 5** (gabung parameter terbaik: pop 40 + β=3 + subset 0,3) = **HASIL TERBAIK**.
>   Model terbaik **S-2: AUC uji 0,836** (96 fitur) → menang vs baseline default (+0,014), nyaris
>   menyamai baseline tuned (−0,011, dalam noise), dan **MENANG di AUC-PR** (0,465 vs 0,293) +
>   overfit rendah. Naik dari E3 (S-1 0,809→0,824, S-2 0,826→0,836).
> - **Eksperimen 6-v1** (DATA DIBERSIHKAN — kebocoran 29,8%→0 — + representasi **HYBRID**
>   FP+descriptors + Bayesian tuning): **HASIL TERBAIK & TERJUJUR.** ACO-SVM **mengalahkan
>   baseline TUNED di kedua skenario (2/2)**; S-1 **AUC 0,866** (menang vs SEMUA baseline) +
>   AUC-PR 0,340 (vs tuned 0,265) + overfit nol (gap CV-uji −0,006), pakai 213 fitur.
>   Membalik cerita E4/E5 (dulu ACO-SVM < baseline tuned). CATATAN: uji kecil (51 aktif) →
>   selisih dalam noise; angka TAK sebanding langsung ke E1–E5 (dataset beda karena dibersihkan).
> - **Eksperimen 6 ablation REPRESENTASI** (data bersih, AUC-ROC, config identik): **Hybrid (v1)
>   0,866 > Descriptor-only (v2) 0,835 > FP-only (v3) 0,811.** Temuan: descriptor SENDIRI > FP
>   SENDIRI (fisikokimia > substruktur untuk aromatase); hybrid gabungan = terbaik. ACO-SVM paling
>   menonjol di hybrid (menang vs baseline tuned 2/2); di FP-only S-2 menang; di desc-only ACO < baseline.
> - Arsip lengkap tiap eksperimen ada di folder `experiment trial/`.
> - Usulan perbaikan lanjutan ada di **HANDOFF.md**.

---

## 1. Status Pipeline — SEMUA SELESAI (3 eksperimen)

| Notebook | Tahap | Status |
|----------|-------|--------|
| `01_preprocessing.ipynb` | 3.1 Dataset | ✅ (dipakai ulang, tidak berubah) |
| `02_baseline_svm.ipynb` | 3.2 VT + 3.3 Baseline | ✅ (kini + AUC train/test) |
| `03_feature_selection_aco.ipynb` | 3.2 ACO S-1..S-4 | ✅ (full 100 iterasi) |
| `04_hyperparameter_tuning.ipynb` | 3.4 Grid Search | ✅ (scoring AUC) |
| `05_evaluation.ipynb` | 3.5 Evaluasi | ✅ (+ AUC train/cv/test) |

---

## 2. Dataset (tetap, dari notebook 01)
- 7.226 senyawa → 2 SMILES invalid dibuang → **7.224 valid**. Label kosong: 0.
- **4,98% aktif** (360 dari 7.224) — imbalance parah.
- Morgan FP radius 2, 2.048 bit. Split stratified 80/20: latih 5.779 / uji 1.445.

---

## 3. Eksperimen 1 — Sesuai Proposal (8 Juli 2026)
Vt 0,1/0,2 (29/10 fitur), fitness & scoring **F1**, subset_frac 0,1 (subset 3/1 fitur).

**Hasil:** ACO-SVM < baseline di 4 skenario. Rata-rata ΔF1 = **−0,089** (0/4 menang).
Penyebab: VT terlalu agresif + subset terlalu kecil → informasi hilang. Jumlah semut
(20 vs 30) tidak berpengaruh. Detail & file: `experiment trial/experiment 1/`.

---

## 4. Eksperimen 2 — VT Diperlebar + AUC-ROC (12 Juli 2026)
Perubahan: Vt **0,01/0,015** (512/320 fitur), fitness ACO & scoring GridSearch **AUC-ROC**,
tambah metrik AUC-ROC, struktur skenario Vt{0,01;0,015} × semut{20;30}. Parameter inti
ACO (α=1, β=2, ρ=0,5, iterasi=100) tetap sesuai proposal. Waktu run ACO ± 2j 54m.

### 4a. Baseline (default C=1, gamma=scale, class_weight=balanced) — train vs test
| Vt | Kernel | AUC train | AUC test | Gap | F1 test |
|----|--------|-----------|----------|-----|---------|
| 0,01 | **rbf** | 0,997 | **0,836** | 0,161 | 0,520 |
| 0,01 | poly | 0,996 | 0,797 | 0,200 | 0,537 |
| 0,01 | linear | 0,973 | 0,784 | 0,189 | 0,355 |
| 0,015 | rbf | 0,996 | 0,822 | 0,174 | 0,496 |

→ Baseline AUC uji tinggi **tapi overfit berat** (train ~0,997).

### 4b. ACO-SVM final (hasil Grid Search) — train vs test
| Skenario | Vt | Kernel | Fitur | AUC train | CV AUC | **AUC test** | Gap(tt) | F1 |
|----------|-----|--------|-------|-----------|--------|--------------|---------|-----|
| S-1 | 0,01 | rbf | 51 | 0,882 | 0,821 | **0,782** | 0,100 | 0,212 |
| S-2 | 0,015 | poly | 32 | 0,850 | 0,804 | 0,771 | 0,079 | 0,242 |
| S-3 | 0,01 | rbf | 51 | 0,894 | 0,821 | 0,768 | 0,126 | 0,204 |
| S-4 | 0,015 | poly | 32 | 0,833 | 0,808 | 0,725 | 0,108 | 0,216 |

### 4c. Perbandingan ACO-SVM vs baseline (AUC uji)
| Skenario | Baseline AUC | ACO-SVM AUC | ΔAUC |
|----------|--------------|-------------|------|
| S-1 | 0,836 | 0,782 | −0,054 |
| S-2 | 0,822 | 0,771 | −0,051 |
| S-3 | 0,836 | 0,768 | −0,068 |
| S-4 | 0,822 | 0,725 | −0,097 |

**0 dari 4** skenario ACO-SVM > baseline (AUC uji). Terbaik: S-1 (rbf, AUC 0,782).

---

## 4B. Eksperimen 3 — Subset Diperbesar + Threshold Tuning (12 Juli 2026)
Perubahan dari E2: `subset_frac` **0,10 → 0,25** (128/80 fitur), tambah **threshold tuning**
di nb05, N_JOBS=8. Skenario & Vt sama. Baseline sama (Vt tidak berubah). Waktu ACO ± 4j35m.

### 4B-a. AUC uji — gap hampir tertutup, S-2 MENGUNGGULI baseline
| Skenario | Vt | Semut | Fitur | Baseline AUC | ACO-SVM AUC | Δ |
|----------|-----|-------|-------|--------------|-------------|-----|
| S-1 | 0,01 | 20 | 128 | 0,836 | 0,809 | −0,027 |
| S-2 | 0,015 | 20 | 80 | 0,822 | **0,826** | **+0,004** ✅ |
| S-3 | 0,01 | 30 | 128 | 0,836 | 0,828 | −0,008 |
| S-4 | 0,015 | 30 | 80 | 0,822 | 0,804 | −0,018 |

**Hipotesis "ACO-SVM ≥ baseline" TERBUKTI di S-2** (dan S-3 nyaris seri). Semua terbaik rbf.

### 4B-b. Overfit tetap lebih rendah dari baseline
ACO-SVM gap train-uji 0,08–0,15 vs baseline 0,16–0,20 (train baseline ~0,997). ACO-SVM
mengungguli/menyamai baseline dengan fitur lebih sedikit **dan** lebih generalis.

### 4B-c. Threshold tuning menaikkan F1
| Skenario | F1 (ambang 0) | F1 tuned |
|----------|---------------|----------|
| S-1 | 0,264 | 0,281 |
| S-2 | 0,324 | **0,408** |
| S-3 | 0,280 | 0,291 |
| S-4 | 0,336 | **0,408** |

### 4B-d. Pengaruh jumlah semut — konfirmasi ke-3
CV: 20 semut selalu ≥ 30 (konsisten E1–E3). Test: campur (Vt0,01 menang 30, Vt0,015 menang
20). → **Tidak ada pengaruh signifikan/konsisten dari jumlah semut; 20 semut sudah cukup.**
(Bukan "30 lebih buruk" — selisih dalam rentang noise.)

Detail & file: `experiment trial/experiment 3/`.

---

## 5. Analisis / Temuan Kunci

1. **Performa absolut melompat** (E1 F1≈0,16 → E2 AUC uji 0,73–0,78, di atas literatur).
   Membuktikan akar masalah E1 (VT terlalu agresif) benar.
2. **ACO-SVM masih < baseline pada AUC uji** — karena di Morgan FP hampir semua 512
   fitur menyumbang; memangkas ke 51 fitur membuang sedikit info. Baseline all-features
   sulit dikalahkan lewat seleksi subset (fenomena umum).
3. **TEMUAN PENTING — ACO-SVM lebih tahan overfitting.** Gap train-uji ACO-SVM ~0,10
   vs baseline ~0,16–0,20. Baseline "menang" AUC uji tapi dengan menghafal data latih
   (train ~0,997). **Seleksi fitur ACO menghasilkan model lebih robust/generalis dengan
   10% fitur** — argumen kuat untuk sidang.
4. **F1 rendah karena ambang keputusan**, bukan model jelek: ACO-SVM recall tinggi
   (~0,61) precision rendah (~0,13) di ambang 0,5. AUC/ranking bagus. → threshold tuning.
5. **Jumlah semut tetap tidak berpengaruh** (S-1 ≥ S-3, S-2 ≈ S-4).

---

## 6. Arahan Pembimbing (Bu Angel, 9 Juli 2026)
Disetujui / diarahkan:
- **VT terlalu besar → perkecil** hingga ~400-an fitur. (dipakai: Vt 0,01→512, 0,015→320)
- **Tetap pakai cross-validation.** (5-fold stratified — sudah)
- **Tambah AUC-ROC.** (sudah; scoring GridSearch & fitness ACO kini AUC)
- **Parameter ACO boleh fleksibel** (populasi, iterasi, dll) — tidak harus persis proposal.
- **Tuning boleh selain GridSearch** (RandomizedSearch / Bayesian).
- Boleh coba **metode lain** (GWO/PSO/BACO); judul boleh diganti nanti karena **belum ada
  SK** dan proposal tidak diulang (sudah lulus). "Kumpulkan banyak percobaan, nanti yang
  terbaik dipakai & judul disesuaikan."
- Struktur file bebas; **beda metode → notebook/colab terpisah**.

Keputusan penulis: **tetap ACO** dulu; BACO/metode lain hanya cadangan bila mentok.

---

## 7. Keputusan Desain (Bekal Sidang)
| Aspek | Keputusan | Catatan |
|-------|-----------|---------|
| Kernel evaluator ACO | SVC RBF | netral antar kernel |
| Fitness ACO | **AUC-ROC** 5-fold stratified CV | threshold-independent, robust imbalance |
| Heuristik η | Mutual information fitur→label | relevansi ke target |
| Update feromon | Elitist | sesuai Persamaan 3 |
| Ukuran subset | subset_frac 0,25 (128/80 fitur) di E3 | E1=0,1(3/1); E2=0,1(51/32); E3=0,25 |
| Scoring GridSearch | **AUC-ROC** | konsisten dgn fitness |
| Baseline | default param, 2 nilai Vt | + AUC train/test |
| Metrik evaluasi | acc, prec, recall, F1, **AUC-ROC** | + train/cv/test |

Reproducibility: seluruh `random_state = 42`.

---

## 8. Langkah Berikutnya (kandidat Eksperimen 4)
Sudah dikerjakan di E3: ✅ perbesar subset (0,25), ✅ threshold tuning.
- [ ] Coba `subset_frac` lebih besar lagi (0,3–0,4) → apakah lebih banyak skenario
      melewati baseline (sekarang baru S-2)?
- [ ] Terapkan threshold tuning **juga ke baseline** → perbandingan F1 setara.
- [ ] Tambah baseline "SVM tuned di semua fitur" (HANDOFF §3) → atribusi adil
      (seleksi vs tuning vs overfitting).
- [ ] (opsional) RandomizedSearch/Bayesian; (cadangan) BACO.
- [ ] Commit tiap eksperimen; arsipkan ke `experiment trial/`.

## 9. Arsip Eksperimen
Folder `experiment trial/` berisi `experiment 1/`, `experiment 2/`, dan `experiment 3/`,
masing-masing CSV + PNG hasil + `RINGKASAN.md`. Dirancang untuk dikeluarkan sebagai logbook.

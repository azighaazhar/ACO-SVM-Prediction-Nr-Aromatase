# PROGRESS — Eksekusi & Catatan TA ACO-SVM

Dokumen berjalan untuk mencatat progres eksekusi, hasil tiap tahap, keputusan
desain, kekurangan + penyebabnya, dan hal yang perlu ditanyakan ke pembimbing.

**Terakhir diperbarui:** 8 Juli 2026 (setelah full run 03–05 selesai)
**Environment:** Windows 11, Python 3.12.4 (venv `.venv`), dijalankan via VSCode +
`ipykernel 6.31.0`. Full run 03→04→05 dieksekusi headless via `nbconvert`
(`N_JOBS=6`). Library inti: numpy, pandas, scikit-learn, rdkit, matplotlib, seaborn.

> **TL;DR hasil:** Pipeline berjalan penuh tanpa bug. **Hipotesis TIDAK terbukti** —
> ACO-SVM kalah dari baseline SVM di **keempat** skenario (0/4 menang, rata-rata
> ΔF1 = −0,089). Penyebab utama: ruang fitur pasca–Variance Threshold sangat sempit
> (10–29 dari 2.048) lalu ACO dipaksa mengambil subset 10% (jadi hanya 1–3 fitur),
> sehingga membuang informasi diskriminatif; baseline memakai seluruh fitur VT.
> Usulan perbaikan ada di **HANDOFF.md**.

---

## 1. Status Pipeline — SELESAI SEMUA

| Notebook | Tahap | Status | Output |
|----------|-------|--------|--------|
| `01_preprocessing.ipynb` | 3.1 Dataset | ✅ | `Data/processed/{X,y,train_idx,test_idx,sample_ids}.npy` |
| `02_baseline_svm.ipynb` | 3.2 VT + 3.3 Baseline | ✅ | `results/baseline.csv` |
| `03_feature_selection_aco.ipynb` | 3.2 ACO (S-1..S-4, full 100 iter) | ✅ | `Data/processed/aco/{S-x}_features.npy`, `results/aco_summary.csv`, `results/aco_convergence.png` |
| `04_hyperparameter_tuning.ipynb` | 3.4 Grid Search | ✅ | `results/gridsearch_{per_kernel,best}.csv`, `results/models/{S-x}_best.joblib` |
| `05_evaluation.ipynb` | 3.5 Evaluasi | ✅ | `results/final_evaluation.csv`, `results/comparison_baseline_vs_acosvm.csv`, `results/*.png` |

Waktu full run ACO (nb 03, N_JOBS=6): S-1 33,5 mnt · S-2 30,6 mnt · S-3 46,9 mnt ·
S-4 42,5 mnt → total ± 2 jam 33 mnt. Grid Search (nb 04) ± 4 mnt. Evaluasi (nb 05) detik.

---

## 2. Ringkasan Hasil per Tahap

### Notebook 01 — Preprocessing
- 7.226 senyawa mentah → 2 SMILES invalid (error valensi Cl) dibuang → **7.224 valid**.
- Distribusi: 6.866 negatif / 360 positif = **4,98% aktif** (imbalance parah).
- Morgan FP radius 2, 2.048 bit → X (7224, 2048).
- Stratified split 80/20: latih 5.779 (288 aktif) / uji 1.445 (72 aktif).

### Notebook 02 — Variance Threshold + Baseline SVM
- Fitur lolos VT: **Vt=0.1 → 29** ; **Vt=0.2 → 10** (dari 2.048).
- Baseline SVM (default C=1.0, gamma=scale, class_weight=balanced) — F1 data uji:

  | Vt | rbf | poly | linear | sigmoid | Terbaik |
  |----|-----|------|--------|---------|---------|
  | 0.1 | **0,302** | 0,280 | 0,162 | 0,094 | rbf 0,302 |
  | 0.2 | **0,166** | 0,162 | 0,129 | 0,100 | rbf 0,166 |

### Notebook 03 — Seleksi Fitur ACO (full, 100 iterasi)
| Skenario | Vt | Semut | Fitur VT | Subset/semut | F1 CV terbaik | Waktu |
|----------|----|-------|----------|--------------|---------------|-------|
| S-1 | 0.1 | 20 | 29 | 3 | 0,1866 | 33,5 mnt |
| S-2 | 0.2 | 20 | 10 | 1 | 0,1346 | 30,6 mnt |
| S-3 | 0.1 | 30 | 29 | 3 | 0,1865 | 46,9 mnt |
| S-4 | 0.2 | 30 | 10 | 1 | 0,1347 | 42,5 mnt |

**Temuan:** S-1 ≈ S-3 (0,1866 ≈ 0,1865) dan S-2 ≈ S-4 (0,1346 ≈ 0,1347). Menaikkan
jumlah semut 20→30 (ACO-1→ACO-2) **tidak mengubah hasil** karena ruang pencarian
terlalu kecil (pilih 3 dari 29, atau 1 dari 10) — sudah tereksplorasi habis oleh
20 semut. Kurva konvergensi (`results/aco_convergence.png`) naik sedikit lalu datar.

### Notebook 04 — Grid Search (5-fold CV, scoring F1)
| Skenario | Kernel terbaik | Parameter | F1 CV | #Fitur |
|----------|----------------|-----------|-------|--------|
| S-1 | poly | C=1, degree=3, gamma=0.1 | 0,1797 | 3 |
| S-2 | linear | C=0.1 | 0,1345 | 1 |
| S-3 | poly | C=1, degree=3, gamma=0.1 | 0,1797 | 3 |
| S-4 | linear | C=0.1 | 0,1345 | 1 |

### Notebook 05 — Evaluasi Data Uji & Perbandingan
| Skenario | Kernel | #Fitur | Acc | Prec | Recall | **F1** | TP | FP | FN | TN |
|----------|--------|--------|-----|------|--------|--------|----|----|----|----|
| S-1 | poly | 3 | 0,870 | 0,118 | 0,250 | **0,161** | 18 | 134 | 54 | 1239 |
| S-2 | linear | 1 | 0,404 | 0,070 | 0,889 | **0,129** | 64 | 853 | 8 | 520 |
| S-3 | poly | 3 | 0,870 | 0,118 | 0,250 | **0,161** | 18 | 134 | 54 | 1239 |
| S-4 | linear | 1 | 0,404 | 0,070 | 0,889 | **0,129** | 64 | 853 | 8 | 520 |

**Perbandingan vs baseline (F1 data uji):**
| Skenario | Baseline (kernel) | ACO-SVM (kernel) | ΔF1 |
|----------|-------------------|------------------|-----|
| S-1 | 0,302 (rbf) | 0,161 (poly) | **−0,142** |
| S-2 | 0,166 (rbf) | 0,129 (linear) | **−0,037** |
| S-3 | 0,302 (rbf) | 0,161 (poly) | **−0,142** |
| S-4 | 0,166 (rbf) | 0,129 (linear) | **−0,037** |

**Uji hipotesis:** Skenario ACO-SVM > baseline = **0 dari 4**. Rata-rata ΔF1 =
**−0,0893**. Skenario terbaik: S-1 (poly, F1 = 0,161) — masih di bawah baseline
terbaik (rbf, F1 = 0,302).

---

## 3. Kekurangan Hasil & Penyebabnya (PENTING untuk dibahas)

### 3.1 [UTAMA] Hipotesis tidak terbukti: ACO-SVM < baseline di semua skenario
**Fakta:** ACO-SVM lebih rendah dari baseline pada keempat skenario.

**Penyebab (analisis):**
1. **Ruang fitur pasca-VT sudah sangat sempit.** Morgan FP biner bersifat sparse;
   varians bit biner maks 0,25. Akibatnya Vt=0.1 hanya meloloskan 29 fitur dan
   Vt=0.2 hanya 10 fitur (dari 2.048).
2. **ACO memangkas lagi jadi sangat sedikit.** Dengan `subset_frac=0.1`, tiap semut
   mengambil `round(0.1 × jumlah_fitur)` = **3 fitur (Vt=0.1)** atau **1 fitur (Vt=0.2)**.
3. **Perbandingan jadi tidak setara secara desain.** Baseline memakai **seluruh**
   fitur VT (29 atau 10), sedangkan ACO-SVM hanya memakai 3 atau 1. Reduksi dimensi
   yang terlalu agresif ini membuang informasi diskriminatif → wajar F1 turun.
4. **Kasus Vt=0.2 (S-2, S-4) degenerate.** Model 1-fitur (linear) memprediksi hampir
   semua sampel positif (recall 0,889 tapi FP=853, akurasi 0,40) — model tidak berguna.

**Kesimpulan:** Ini **bukan bug**, melainkan hasil (negatif) yang valid dan bisa
dijelaskan. Dengan parametrisasi saat ini, ACO berperan sebagai *pereduksi dimensi
yang terlalu ketat*, bukan *penyeleksi fitur yang menguntungkan*. → Usulan perbaikan
di **HANDOFF.md**.

### 3.2 Jumlah semut (ACO-1 vs ACO-2) tidak berpengaruh
S-1≈S-3 dan S-2≈S-4. Karena ruang pencarian sangat kecil, 20 semut sudah cukup
mengeksplorasi seluruh kemungkinan; menambah ke 30 tidak memberi manfaat. Variabel
pembeda utama antar skenario di proposal (jumlah semut) jadi tidak diskriminatif
pada kondisi data ini.

---

## 4. Alasan Tetap Memakai Parameter Ini (Kesetiaan pada Proposal)

Meski hasilnya negatif, eksekusi ini **sengaja dijalankan apa adanya sesuai proposal**
agar sah sebagai baseline eksperimen dan jujur dilaporkan. Rincian:

| Parameter | Nilai dipakai | Sumber | Status |
|-----------|---------------|--------|--------|
| Variance Threshold | Vt = 0,1 dan 0,2 | **Eksplisit di proposal (Tabel 4)** | Tidak diubah — deviasi butuh izin pembimbing |
| Jumlah semut | ACO-1=20, ACO-2=30 | **Eksplisit (Tabel 3 & 4)** | Tidak diubah |
| Iterasi maks | 100 | **Eksplisit (Tabel 3)** | Tidak diubah |
| α=1, β=2, ρ=0,5, τ₀=1, Q=1 | sesuai Tabel 3 | **Eksplisit** | Tidak diubah |
| Grid Search (C, γ, degree) | sesuai Tabel 5 | **Eksplisit** | Tidak diubah |
| Scoring = F1, 5-fold stratified CV | — | **Eksplisit (3.4)** | Tidak diubah |
| 4 kernel baseline default | linear/poly/rbf/sigmoid | **Eksplisit (3.3)** | Tidak diubah |
| `subset_frac` = 0,1 (ukuran subset ACO) | 10% | **TIDAK diatur proposal** → pilihan implementasi | **Kandidat utama untuk direvisi** (lihat HANDOFF) |
| Evaluator ACO = SVC RBF | default | tidak diatur proposal | pilihan implementasi |
| Heuristik η = mutual information | — | tidak diatur proposal | pilihan implementasi |

Poin penting untuk sidang: **nilai Vt dan jumlah semut mengikuti proposal**, jadi
hasil negatif ini adalah temuan yang sah atas rancangan proposal — bukan akibat
salah setting. Satu-satunya parameter di luar proposal yang paling memengaruhi hasil
adalah `subset_frac` (ukuran subset), yang memang bebas ditentukan implementasi dan
menjadi titik perbaikan utama.

---

## 5. Keputusan Desain (Bekal Jawaban Sidang)

| Aspek | Keputusan | Alasan |
|-------|-----------|--------|
| Kernel evaluator ACO | SVC RBF (default) | Netral antar kernel |
| Fitness ACO | Rata-rata F1 dari 5-fold stratified CV | F1 robust terhadap imbalance |
| Heuristik η | Mutual information fitur→label | Relevansi fitur ke target |
| Update feromon | Elitist (semut terbaik iterasi) | Sesuai Persamaan 3 proposal |
| Ukuran subset per semut | 10% fitur VT (`subset_frac=0.1`) | Reduksi dimensi — **lihat §3.1 & HANDOFF** |
| Baseline | 2 baseline (per nilai Vt) | Ruang fitur awal sama dengan skenario ACO |
| Preprocessing | Tanpa salt-stripping / scaling | Setia proposal; Morgan FP biner |

Reproducibility: seluruh `random_state = 42`.

---

## 6. Hal yang Perlu Ditanyakan / Diputuskan Bersama Pembimbing

1. **Ukuran subset ACO (`subset_frac`).** Tidak diatur proposal. Boleh dinaikkan /
   diganti mekanisme agar ACO tidak membuang terlalu banyak fitur? (lihat HANDOFF §1)
2. **Nilai Vt.** Eksplisit di proposal tapi menghasilkan ruang fitur sangat sempit
   (10–29). Apakah boleh menambah nilai Vt lebih kecil (mis. 0,01/0,05) — ini deviasi
   proposal, butuh persetujuan? (lihat HANDOFF §2)
3. **Formulasi ACO.** Ganti ke ACO biner (BACO, seperti referensi utama Dan et al.
   [19]) yang membiarkan jumlah fitur ditentukan optimasi? (lihat HANDOFF §3)
4. **Metrik pembanding.** Tambahkan AUC-ROC agar sebanding dengan literatur
   (Dan et al. AUC 0,6856)? (lihat HANDOFF §5)

---

## 7. Langkah Berikutnya (menunggu keputusan)

- [ ] Analisis hasil (dokumen ini) + baca usulan di HANDOFF.md.
- [ ] Diskusi dengan pembimbing atas 4 poin di §6.
- [ ] Jika disetujui: terapkan perbaikan terpilih (kemungkinan besar mulai dari
      `subset_frac`), jalankan ulang 03→05, bandingkan lagi.
- [ ] Commit hasil (notebook + `results/`) — **belum dilakukan**, menunggu review.

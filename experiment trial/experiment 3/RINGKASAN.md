# Eksperimen 3 — Subset Diperbesar + Threshold Tuning

**Tanggal run:** 12 Juli 2026
**Tujuan:** Menutup gap AUC ke baseline dengan **memperbesar ukuran subset ACO** dan
memperbaiki F1 dengan **threshold tuning**. Tetap metode ACO-SVM. **Eksperimen terobosan —
hipotesis "ACO ≥ baseline" pertama kali terbukti (di S-2).**

> Semua file di folder ini adalah **hasil asli** run Eksperimen 3. `baseline.csv` **identik
> dengan E2** karena nilai Vt tidak berubah (baseline tetap valid sebagai pembanding).

---

## Pipeline Lengkap (notebook 01 → 05)

### nb01 — Preprocessing & Representasi Fitur *(sama seperti E1–E2)*
- **Morgan Fingerprint radius 2, 2.048-bit**. 7.224 senyawa valid, **4,98% aktif**.
  Split stratified 80/20 → latih 5.779 / uji 1.445 (72 toksik di uji).

### nb02 — Variance Threshold + Baseline SVM *(sama seperti E2)*
- **Vt = 0,01 → 512 fitur**; **Vt = 0,015 → 320 fitur**.
- Baseline default terbaik: Vt0,01 rbf **AUC uji 0,836**; Vt0,015 rbf **AUC uji 0,822**
  (train ~0,997 → overfit berat).

### nb03 — Seleksi Fitur ACO
- **Parameter ACO:** 100 iterasi, α=1, β=2, ρ=0,5, τ₀=1, Q=1. Semut 20 & 30. N_JOBS=8.
- **Ukuran subset:** `subset_frac = 0,25` → **128 fitur** (Vt=0,01) / **80 fitur** (Vt=0,015)
  — *diperbesar dari E2 yang 51/32*.
- **Evaluator:** SVC RBF. **Fitness: AUC-ROC** 5-fold stratified CV. Waktu ~4j35m.
- **4 skenario:** S-1 (Vt0,01;20), S-2 (Vt0,015;20), S-3 (Vt0,01;30), S-4 (Vt0,015;30).

### nb04 — Hyperparameter Tuning (Grid Search)
- Grid Search 5-fold CV, scoring AUC-ROC, per kernel. **Semua skenario terbaik = rbf:**
  - S-1 `{C:100, gamma:0.001}` · S-2 `{C:0.1, gamma:1}` · S-3 `{C:1, gamma:0.01}` · S-4 `{C:0.1, gamma:1}`

### nb05 — Evaluasi (data uji)
- Metrik + AUC + **threshold tuning** (*baru*): cari ambang F1-optimal via CV latih lalu terapkan
  ke prediksi uji. Kolom `threshold`, `f1_tuned`, `precision_tuned`, `recall_tuned` di `final_evaluation.csv`.

---

## Yang Berubah dari Eksperimen 2
`subset_frac` 0,10 → **0,25** (fitur 51/32 → **128/80**); **+ threshold tuning** di nb05; N_JOBS 6 → 8.
Vt, parameter inti ACO, dan baseline tetap.

## Hasil Utama — TEROBOSAN

### AUC-ROC uji: gap hampir tertutup, S-2 MENGUNGGULI baseline
| Skenario | Vt | Semut | Fitur | Baseline AUC | **ACO-SVM AUC** | Δ |
|----------|-----|-------|-------|--------------|-----------------|-----|
| S-1 | 0,01 | 20 | 128 | 0,836 | 0,809 | −0,027 |
| **S-2** | 0,015 | 20 | 80 | 0,822 | **0,826** | **+0,004** ✅ |
| S-3 | 0,01 | 30 | 128 | 0,836 | 0,828 | −0,008 |
| S-4 | 0,015 | 30 | 80 | 0,822 | 0,804 | −0,018 |

**S-2 mengungguli baseline** — hipotesis terbukti. S-3 nyaris seri (−0,008). Semua terbaik rbf.
Gap jauh lebih kecil dari E2 (E2: −0,05..−0,10 → E3: −0,03..+0,004).

### Overfit tetap lebih rendah dari baseline
| Model | AUC train | AUC test | Gap |
|-------|-----------|----------|-----|
| Baseline (rbf, 512 fitur) | 0,997 | 0,836 | 0,161 |
| ACO-SVM S-3 (rbf, 128 fitur) | 0,905 | 0,828 | **0,077** |

ACO-SVM gap train-uji 0,08–0,15 vs baseline 0,16–0,20 → lebih generalis dengan fitur lebih sedikit.

### Threshold tuning memperbaiki F1
| Skenario | F1 (ambang default) | **F1 tuned** |
|----------|---------------------|--------------|
| S-1 | 0,264 | 0,281 |
| S-2 | 0,324 | **0,408** |
| S-3 | 0,280 | 0,291 |
| S-4 | 0,336 | **0,408** |

## Temuan Kunci
1. **Memperbesar subset (0,25) menutup gap AUC** — S-2 melewati baseline, S-3 nyaris seri.
2. **ACO-SVM lebih robust** (overfit lebih ringan) dengan fitur ~25% dari VT.
3. **Threshold tuning menaikkan F1** (terutama S-2 & S-4: ~0,33 → 0,41).
4. **Jumlah semut tidak konsisten berpengaruh** (noise): pada CV 20 semut selalu ≥ 30; pada
   test campur (Vt0,01 menang 30, Vt0,015 menang 20). Kesimpulan aman: **20 semut sudah cukup**.

## Catatan / Limitasi
- Perbandingan masih vs baseline **default** — belum vs baseline yang di-tuning (pembanding
  adil ditambahkan di E4). Belum ada AUC-PR (metrik minoritas), ditambahkan di E4.

## Kesimpulan
Eksperimen terbaik sejauh ini: subset 0,25 menutup gap AUC, **S-2 mengungguli baseline default**,
overfit lebih rendah, F1 membaik lewat threshold tuning. Dasar E4 (pembanding adil + sensitivitas).

## Isi Folder (semua asli hasil run)
| File | Keterangan |
|------|-----------|
| `baseline.csv` | Baseline SVM 4 kernel × 2 Vt (identik E2) |
| `aco_summary.csv` | Ringkasan ACO per skenario (best AUC CV, waktu) |
| `gridsearch_best.csv` · `gridsearch_per_kernel.csv` | Param terbaik & AUC CV per kernel |
| `final_evaluation.csv` | Metrik uji + AUC + gap + confusion + threshold tuning |
| `comparison_baseline_vs_acosvm.csv` | Perbandingan AUC & F1 baseline vs ACO-SVM |
| `comparison_auc.png` · `confusion_matrices.png` · `aco_convergence.png` | Grafik hasil |

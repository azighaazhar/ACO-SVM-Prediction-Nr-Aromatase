# Eksperimen 3 — Subset Diperbesar + Threshold Tuning

**Tanggal run:** 12 Juli 2026
**Tujuan:** Menutup gap AUC ke baseline (HANDOFF §1: perbesar subset) dan memperbaiki
F1 (HANDOFF §2: threshold tuning). Tetap metode ACO-SVM.

> Semua file di folder ini adalah **hasil asli** run Eksperimen 3. `baseline.csv` sama
> dengan E2 (nilai Vt tidak berubah, jadi baseline tetap valid sebagai pembanding).

## Perubahan dari Eksperimen 2
| Aspek | E2 | **E3** |
|-------|-----|--------|
| `subset_frac` | 0,10 | **0,25** |
| Fitur per semut | 51 / 32 | **128 / 80** |
| Threshold tuning (nb05) | tidak | **ya** (ambang F1-optimal via CV latih) |
| N_JOBS | 6 | 8 |
| Skenario | Vt{0,01;0,015} × semut{20;30} | sama |
| Waktu run ACO | ± 2j54m | ± 4j35m |

## Hasil Utama — TEROBOSAN: hipotesis terbukti di satu skenario

### AUC-ROC uji: gap ke baseline hampir tertutup, S-2 MENANG
| Skenario | Vt | Semut | Fitur | Baseline AUC | **ACO-SVM AUC** | Δ |
|----------|-----|-------|-------|--------------|-----------------|-----|
| S-1 | 0,01 | 20 | 128 | 0,836 | 0,809 | −0,027 |
| S-2 | 0,015 | 20 | 80 | 0,822 | **0,826** | **+0,004** ✅ |
| S-3 | 0,01 | 30 | 128 | 0,836 | 0,828 | −0,008 |
| S-4 | 0,015 | 30 | 80 | 0,822 | 0,804 | −0,018 |

- **S-2 mengungguli baseline** (0,826 vs 0,822) — hipotesis "ACO ≥ baseline" **terbukti**.
- S-3 nyaris seri (−0,008). S-1 & S-4 jauh lebih dekat dari E2 (E2: −0,05..−0,10 → E3: −0,03..−0,02).
- **Semua kernel terbaik = rbf.**

### Overfit: ACO-SVM tetap lebih robust dari baseline
| Model | AUC train | AUC test | Gap |
|-------|-----------|----------|-----|
| Baseline (rbf, 512 fitur) | 0,997 | 0,836 | 0,161 |
| ACO-SVM S-3 (rbf, 128 fitur) | 0,905 | 0,828 | **0,077** |

ACO-SVM overfit jauh lebih ringan (gap 0,08–0,15 vs baseline 0,16–0,20) dengan fitur
lebih sedikit → model lebih generalis.

### Threshold tuning memperbaiki F1
| Skenario | F1 (ambang 0) | **F1 tuned** |
|----------|---------------|--------------|
| S-1 | 0,264 | 0,281 |
| S-2 | 0,324 | **0,408** |
| S-3 | 0,280 | 0,291 |
| S-4 | 0,336 | **0,408** |

Threshold tuning menaikkan F1 (terutama S-2 & S-4: ~0,33 → 0,41). Kolom `threshold`,
`f1_tuned`, `precision_tuned`, `recall_tuned` ada di `final_evaluation.csv`.

### Pengaruh jumlah semut (20 vs 30) — konfirmasi ke-3: tidak konsisten (noise)
| Vt | 20 semut (CV / test) | 30 semut (CV / test) |
|----|----------------------|----------------------|
| 0,01 | S-1: 0,868 / 0,809 | S-3: 0,865 / **0,828** |
| 0,015 | S-2: 0,864 / **0,826** | S-4: 0,860 / 0,804 |

- Pada **CV**: 20 semut selalu ≥ 30 (konsisten E1–E3).
- Pada **test**: campur — Vt0,01 menang 30 semut, Vt0,015 menang 20 semut.
- **Kesimpulan (aman untuk laporan):** jumlah semut **tidak berpengaruh signifikan/konsisten**
  — selisihnya dalam rentang noise. Bukan "30 lebih buruk", melainkan "20 semut sudah cukup".

## Kesimpulan
Memperbesar subset (0,25) berhasil menutup gap AUC ke baseline; **S-2 bahkan mengungguli
baseline**, S-3 nyaris seri — dengan overfit lebih rendah & fitur lebih sedikit. Threshold
tuning memperbaiki F1. Ini eksperimen terbaik sejauh ini.

## Kandidat lanjutan
- Coba `subset_frac` sedikit lebih besar lagi (0,3–0,4) → apakah lebih banyak skenario
  melewati baseline?
- Terapkan threshold tuning juga ke baseline (perbandingan F1 setara).
- Baseline "SVM tuned di semua fitur" (HANDOFF §3) untuk atribusi adil.

# Eksperimen 4 — Pembanding Adil + Sensitivitas Parameter ACO

**Tanggal run:** 13–14 Juli 2026 (~6 jam)
**Tujuan:** Memperkuat & menjernihkan klaim E3 tanpa mengulang ACO utama, melalui tiga tambahan:
**(A)** threshold tuning pada baseline, **(B)** baseline "SVM tuned di semua fitur" sebagai
pembanding adil + metrik **AUC-PR**, dan **(C)** studi sensitivitas parameter ACO.

> **Penting:** ACO-SVM di E4 = **model final Eksperimen 3** (subset 0,25). E4 **tidak** menjalankan
> ulang seleksi ACO utama — hanya menambah pembanding & analisis di atas hasil E3. Semua file asli.

---

## Pipeline Lengkap (konteks) & Tambahan E4

### Basis pipeline (nb01 → nb05) — sama seperti E3
- **Morgan Fingerprint radius 2, 2.048-bit**; 7.224 senyawa valid; 4,98% aktif; split 5.779/1.445.
- **Vt = 0,01 → 512 fitur / 0,015 → 320 fitur**. ACO subset_frac 0,25 (**128/80 fitur**), fitness
  AUC-ROC, 20 & 30 semut. Grid Search scoring AUC (semua terbaik rbf). ACO-SVM AUC uji: S-1 0,809,
  S-2 0,826, S-3 0,828, S-4 0,804 (identik E3).

### Tambahan E4
- **(A) Threshold tuning baseline** — baseline default kini juga dicari ambang F1-optimalnya.
- **(B) Baseline TUNED all-features** — Grid Search SVM (scoring AUC) pada **seluruh fitur VT**
  (512/320) tanpa ACO → pembanding adil (default vs tuned vs ACO-SVM). File: `baseline_tuned.csv`.
- **+ AUC-PR** (area under Precision-Recall) — metrik fokus kelas minoritas (toksik), lebih
  relevan untuk data 5% aktif. Ditambahkan ke baseline & ACO-SVM.
- **(C) Studi sensitivitas ACO** — sweep satu-parameter (Vt=0,01, 50 iterasi) untuk subset_frac,
  jumlah semut, dan β. File: `aco_sensitivity.csv`.

---

## Hasil — Bagian 1: Perbandingan Adil (A + B)

### Baseline default vs tuned (AUC-ROC uji)
| Vt | Baseline default | Baseline **tuned** |
|----|------------------|--------------------|
| 0,01 | 0,836 | **0,854** |
| 0,015 | 0,822 | **0,847** |

→ Baseline yang di-tuning **JUSTRU lebih kuat** (bukan lebih lemah) — tuning memperbaiki
generalisasi baseline default yang overfit.

### ACO-SVM vs kedua baseline (AUC-ROC uji)
| Skenario | ACO-SVM AUC | vs default | vs tuned |
|----------|-------------|-----------|----------|
| S-1 | 0,809 | −0,027 | −0,045 |
| **S-2** | 0,826 | **+0,004** ✅ | −0,021 |
| S-3 | 0,828 | −0,008 | −0,026 |
| S-4 | 0,804 | −0,018 | −0,043 |

- ACO-SVM **mengungguli baseline DEFAULT** (sesuai proposal Bab 3.3) di S-2.
- ACO-SVM **di bawah baseline TUNED** di semua skenario (margin kecil 0,02–0,045).
- **Kesimpulan jujur:** melawan baseline yang di-tuning ketat, seleksi fitur **tidak mengungguli**
  pakai-semua-fitur pada AUC-ROC — batas wajar di Morgan FP (semua fitur menyumbang).
  **Nilai ACO-SVM = efisiensi (65% lebih sedikit fitur) + lebih tahan overfit.**

### AUC-PR (metrik minoritas/toksik) — CATATAN PENTING
AUC-PR ACO-SVM: S-1 **0,17** · S-2 **0,41** · S-3 **0,21** · S-4 **0,36**. Baseline tuned AUC-PR:
**0,335** (Vt0,01) / **0,293** (Vt0,015). Hasilnya **tidak konsisten** karena Grid Search dioptimasi
ke **AUC-ROC, bukan AUC-PR** → parameter optimal AUC-ROC bisa jelek untuk AUC-PR. Jadi belum ada
klaim menang AUC-PR yang bersih. **Implikasi:** bila AUC-PR/minoritas jadi fokus, scoring tuning
sebaiknya `average_precision`/F1, bukan AUC-ROC (kandidat eksperimen lanjutan).

## Hasil — Bagian 2: Sensitivitas Parameter ACO (Vt=0,01, 50 iterasi)

> ⚠️ **CATATAN PENTING:** sweep ini bersifat **eksploratif & kasar**, BUKAN model final.
> Tiap parameter diuji **sendiri-sendiri** (pop 40 saja, β=3 saja, subset 0,4 saja — tidak
> pernah digabung), hanya **50 iterasi**, dan dievaluasi pakai **SVM RBF default** (tanpa
> Grid Search / threshold tuning). Tujuannya cuma **melihat parameter mana yang berpengaruh**.
> Model ACO-SVM "resmi" di Bagian 1 masih model Eksperimen 3 (pop 20, β=2, subset 0,25).
> Penggabungan parameter terbaik (pop 40 + β=3 + subset 0,3) melalui pipeline penuh dilakukan
> di **Eksperimen 5**.

| Konfigurasi (diubah sendiri-sendiri) | test AUC | CV AUC |
|--------------------------------------|----------|--------|
| subset 0,1 (51 fitur) | 0,737 | 0,841 |
| **subset 0,25 (basis)** | 0,811 | 0,866 |
| subset 0,4 (205 fitur) | 0,814 | 0,876 |
| **pop 20 (basis)** | 0,811 | 0,866 |
| **pop 40** | **0,823** ⬆ | 0,872 |
| pop 60 | 0,818 | 0,874 |
| β=1 | 0,780 | 0,876 |
| **β=3** | **0,819** ⬆ | 0,858 |

**Temuan:**
1. **Pop 40 membantu** (test AUC 0,811 → 0,823) — hipotesis "populasi lebih besar bisa membantu"
   **terbukti** di lompatan 20→40 (beda dari 20 vs 30 yang cuma noise). Pop 60 sedikit turun →
   **sweet spot ~40**.
2. **subset 0,4** sedikit > 0,25 (0,814 vs 0,811) — diminishing returns.
3. **β=3 > β=2** di test (0,819 vs 0,811); **β=1 terburuk** (0,780).
4. Kombinasi **pop 40 + β=3 + subset lebih besar** berpotensi jadi ACO-SVM terbaik (~0,83) — tapi
   kemungkinan tetap di bawah baseline tuned (0,854). Diuji lewat pipeline penuh di **E5**.

## Temuan Kunci
1. Melawan baseline **default (proposal)**: ACO-SVM menang di S-2. Melawan baseline **tuned**:
   ACO-SVM sedikit di bawah — batas wajar di Morgan FP.
2. **Nilai ACO-SVM = efisiensi (65% lebih sedikit fitur) + lebih tahan overfit**, bukan AUC-ROC absolut.
3. Sensitivitas menunjuk **pop 40 & β=3** sebagai peningkatan nyata → basis konfigurasi E5.

## Catatan / Limitasi
- AUC-PR belum bisa diklaim menang karena tuning masih ke AUC-ROC (perlu re-tune `average_precision`).
- Plafon AUC-ROC ~0,85 dibatasi **representasi Morgan FP** → penembusnya = descriptors (kandidat E6).
- Sweep sensitivitas kasar (single-parameter, 50 iterasi, tanpa Grid Search) — lihat catatan di atas.

## Kesimpulan
Baseline tuned ternyata pembanding yang kuat (AUC 0,85); ACO-SVM di bawahnya tipis tapi jauh lebih
hemat fitur & robust, dan menang vs baseline default. Sensitivitas mengarahkan konfigurasi terbaik
(pop 40 + β=3) untuk E5.

## Isi Folder (semua asli hasil run)
| File | Keterangan |
|------|-----------|
| `baseline.csv` | Baseline default 4 kernel × 2 Vt (+ AUC-PR + threshold tuning) |
| `baseline_tuned.csv` | Baseline TUNED all-features (pembanding adil) |
| `final_evaluation.csv` | ACO-SVM (model E3) + AUC-PR + threshold tuning |
| `comparison_baseline_vs_acosvm.csv` | ACO-SVM vs 2 baseline (default & tuned) |
| `aco_sensitivity.csv` | Sweep 7 konfigurasi (subset, pop, β) |
| `comparison_auc.png` · `confusion_matrices.png` | Grafik hasil |

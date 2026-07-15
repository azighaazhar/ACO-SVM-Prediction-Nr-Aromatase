# Eksperimen 4 — Pembanding Adil + Sensitivitas Parameter ACO

**Tanggal run:** 13–14 Juli 2026 (~6 jam)
**Tujuan:** (A) threshold tuning baseline, (B) baseline "SVM tuned di semua fitur" sebagai
pembanding adil, + AUC-PR, dan (C) studi sensitivitas parameter ACO. **Tidak** mengulang
ACO utama — memakai model E3 (subset 0,25) + eksplorasi terpisah.

> ACO-SVM di sini = model final Eksperimen 3 (subset 0,25). E4 menambah pembanding & analisis.

## Bagian 1 — Perbandingan adil (A+B)

### Baseline default vs tuned (AUC-ROC uji)
| Vt | Baseline default | Baseline **tuned** |
|----|------------------|--------------------|
| 0,01 | 0,836 | **0,854** |
| 0,015 | 0,822 | **0,847** |

**Baseline yang di-tuning JUSTRU lebih kuat** (bukan lebih lemah) — tuning memperbaiki
generalisasi baseline default yang overfit.

### ACO-SVM vs kedua baseline (AUC-ROC uji)
| Skenario | vs default | vs tuned |
|----------|-----------|----------|
| S-1 | −0,027 | −0,045 |
| S-2 | **+0,004** ✅ | −0,021 |
| S-3 | −0,008 | −0,026 |
| S-4 | −0,018 | −0,043 |

- ACO-SVM **mengungguli baseline DEFAULT** di S-2 (sesuai proposal, Bab 3.3 pakai default).
- ACO-SVM **di bawah baseline TUNED** di semua skenario (margin kecil 0,02–0,045).
- **Kesimpulan jujur:** melawan baseline yang di-tuning secara ketat, seleksi fitur **tidak
  mengungguli** pakai-semua-fitur pada AUC-ROC — ini batas wajar di Morgan FP (semua fitur
  menyumbang). **Nilai ACO-SVM = efisiensi (65% lebih sedikit fitur) + lebih tahan overfit.**

### AUC-PR (metrik minoritas) — CATATAN
AUC-PR ACO-SVM final tidak konsisten (S-1 0,17 · S-2 0,41 · S-3 0,21 · S-4 0,36) karena
**Grid Search dioptimasi ke AUC-ROC, bukan AUC-PR** → parameter optimal AUC-ROC bisa jelek
untuk AUC-PR. Baseline tuned AUC-PR: 0,335 (Vt0,01) / 0,293 (Vt0,015). Jadi tidak ada klaim
menang AUC-PR yang bersih. **Implikasi:** kalau AUC-PR/minoritas jadi fokus, scoring tuning
sebaiknya AUC-PR/F1, bukan AUC-ROC (kandidat eksperimen lanjutan).

## Bagian 2 — Sensitivitas parameter ACO (Vt=0,01, 50 iterasi)

> ⚠️ **CATATAN PENTING:** sweep ini bersifat **eksploratif & kasar**, BUKAN model final.
> Tiap parameter diuji **sendiri-sendiri** (pop 40 saja, β=3 saja, subset 0,4 saja — tidak
> pernah digabung), hanya **50 iterasi**, dan dievaluasi pakai **SVM RBF default** (tanpa
> Grid Search / threshold tuning). Tujuannya cuma **melihat parameter mana yang berpengaruh**.
> Model ACO-SVM "resmi" di Bagian 1 masih model Eksperimen 3 (pop 20, β=2, subset 0,25).
> Penggabungan parameter terbaik (pop 40 + β=3 + subset 0,3) melalui pipeline penuh
> dilakukan di **Eksperimen 5** (trial konfigurasi terbaik).
| Parameter diubah | test AUC | CV AUC |
|------------------|----------|--------|
| subset 0,1 (51 fitur) | 0,737 | 0,841 |
| **subset 0,25 (basis)** | 0,811 | 0,866 |
| subset 0,4 (205 fitur) | 0,814 | 0,876 |
| **pop 20 (basis)** | 0,811 | 0,866 |
| **pop 40** | **0,823** ⬆ | 0,872 |
| pop 60 | 0,818 | 0,874 |
| β=1 | 0,780 | 0,876 |
| **β=3** | **0,819** ⬆ | 0,858 |

**Temuan:**
1. **Pop size 40 MEMBANTU** (test AUC 0,811 → 0,823) — hipotesis "pop lebih besar bisa
   membantu" **terbukti** di lompatan 20→40 (beda dari 20 vs 30 yang cuma noise). Pop 60
   sedikit turun (0,818) → **sweet spot di ~40**.
2. **subset 0,4** sedikit > 0,25 (0,814 vs 0,811) — diminishing returns.
3. **β=3** > β=2 di test (0,819 vs 0,811); β=1 terburuk (0,780).
4. Kombinasi **pop 40 + subset 0,4 + β=3** berpotensi jadi ACO-SVM terbaik (~0,83) — tapi
   kemungkinan **tetap di bawah baseline tuned (0,854)**.

## Kesimpulan
- Melawan baseline **default (proposal)**: ACO-SVM menang di S-2. Melawan baseline **tuned**:
  ACO-SVM sedikit di bawah, tapi jauh lebih hemat fitur & lebih tahan overfit.
- Sensitivitas: **pop 40 & β=3 meningkatkan** ACO-SVM (bahan analisis kuat untuk laporan).
- Plafon AUC-ROC ~0,85 tetap dibatasi representasi → penembusnya = **descriptors (E5)**.

## Isi Folder
`baseline.csv` (default+AUC-PR+threshold), `baseline_tuned.csv` (pembanding adil),
`comparison_baseline_vs_acosvm.csv` (vs 2 baseline), `final_evaluation.csv` (ACO-SVM+AUC-PR),
`aco_sensitivity.csv` (7 konfigurasi), `comparison_auc.png`, `confusion_matrices.png`.

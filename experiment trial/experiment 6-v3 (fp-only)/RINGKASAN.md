# Eksperimen 6-v3 — Fingerprint-only (Ablation Representasi)

**Tanggal run:** 25 Juli 2026
**Tujuan:** Ablation representasi — uji **Morgan FP SAJA** (tanpa descriptors) di **data bersih**,
konfigurasi **identik E6-v1** (ACO pop40/β3/subset0,3/patience20, Bayesian 60 trial, AUC-ROC).
Ini versi **bersih** dari E5 (E5 dulu FP-only tapi datanya bocor 30%) → kini sebanding ke v1/v2.

> Isi folder self-contained: `notebook_presentasi.ipynb` + `.html`, model `.joblib`, kode, CSV, PNG.

## Representasi
- **Morgan FP (2048 bit) → Variance Threshold** (Vt 0,01 → 510 fitur; Vt 0,015 → 334). **Tanpa descriptors.**
- ACO menyeleksi subset (subset_frac 0,3). 2 skenario (Vt 0,01 & 0,015).

## Hasil
| Skenario | Vt | Fitur | cv_auc | **AUC uji** | AUC-PR | F1 |
|----------|-----|-------|--------|-------------|--------|-----|
| S-1 | 0,01 | 153 | 0,818 | **0,811** | 0,233 | 0,239 |
| S-2 | 0,015 | 100 | 0,794 | 0,809 | 0,202 | 0,206 |

**Perbandingan (AUC uji):**
| Skenario | Baseline default | Baseline tuned | ACO-SVM | vs default | vs tuned |
|----------|------------------|----------------|---------|-----------|----------|
| S-1 | 0,795 | 0,829 | 0,811 | +0,016 | −0,018 |
| S-2 | 0,792 | 0,795 | 0,809 | **+0,017** | **+0,014** ✅ |

→ **S-2 mengalahkan kedua baseline.** ACO-SVM konsisten > baseline default; vs tuned campur.

## Posisi dalam Ablation (vs v1 & v2)
| Representasi | AUC uji (terbaik) |
|--------------|-------------------|
| v1 Hybrid (FP+desc) | **0,866** |
| v2 Descriptor-only | 0,835 |
| **v3 FP-only** | **0,811** |

**Temuan:** FP-only = representasi **terlemah** (0,811). Fingerprint saja kalah dari descriptor saja
(0,835) dan dari hybrid (0,866). Ini memperkuat: **descriptors menambah informasi nyata** di atas
Morgan FP. Catatan: 0,811 di sini **jujur** (data bersih); E5 (FP-only kotor) = 0,836 tapi bocor 30%.

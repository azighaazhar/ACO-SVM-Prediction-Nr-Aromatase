# Eksperimen 6-v2 — Descriptor-only (Ablation Representasi)

**Tanggal run:** 25 Juli 2026
**Tujuan:** Ablation representasi — uji **descriptor SAJA** (tanpa Morgan FP), konfigurasi
**identik E6-v1** (data bersih, ACO pop40/β3/subset0,3/patience20, Bayesian 60 trial, objektif
AUC-ROC). HANYA representasi yang berbeda dari v1 → perbandingan adil.

> Isi folder self-contained: `notebook_presentasi.ipynb` + `.html`, model `.joblib`, `aco.py` +
> `e6utils.py`, semua CSV + PNG. Dijalankan via `run_ablation.py` (script), hasil sama dgn notebook.

## Representasi
- **200 RDKit descriptors** (kontinu) di-**StandardScaler** (fit di latih). **Tanpa FP, tanpa VT.**
- ACO menyeleksi **60 dari 200** descriptor (subset_frac 0,3). 1 skenario (tak ada dimensi Vt).

## Hasil
| | cv_auc | **AUC uji** | AUC-PR | gap CV-uji | F1 | Fitur |
|---|--------|-------------|--------|-----------|-----|-------|
| ACO-SVM | 0,844 | **0,835** | 0,281 | 0,009 | 0,228 | 60 |

**Perbandingan (AUC uji):** baseline default 0,852 · baseline tuned 0,849 · **ACO-SVM 0,835**.
→ ACO-SVM **di bawah baseline** (−0,017 vs default, −0,014 vs tuned). Seleksi ke 60 fitur
**merugikan** di sini — dari 200 descriptor yang semuanya cukup informatif, memangkas ke 60
kehilangan sinyal (fenomena umum feature selection bila fitur sedikit & semua berguna).

## Posisi dalam Ablation (vs v1 & v3)
| Representasi | AUC uji |
|--------------|---------|
| v1 Hybrid (FP+desc) | **0,866** |
| **v2 Descriptor-only** | **0,835** |
| v3 FP-only | 0,811 |

**Temuan:** descriptor-only (0,835) **lebih baik dari FP-only (0,811)** — sifat fisikokimia lebih
informatif dari pola substruktur untuk NR-aromatase. Tapi **di bawah hybrid** → menggabungkan
FP + descriptor tetap terbaik. Di representasi ini ACO tak mengungguli baseline (beda dgn hybrid).

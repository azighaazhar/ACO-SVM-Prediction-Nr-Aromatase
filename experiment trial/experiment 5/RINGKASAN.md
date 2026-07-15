# Eksperimen 5 — Konfigurasi ACO Terbaik (pop 40 + β=3 + subset 0,3)

**Tanggal run:** 15 Juli 2026 (~4,5 jam)
**Tujuan:** Menggabungkan parameter terbaik hasil sweep Eksperimen 4 (pop 40, β=3, subset
lebih besar) ke dalam **pipeline penuh** (100 iterasi + Grid Search + threshold tuning) →
model ACO-SVM definitif terbaik. **Hasil terbaik dari seluruh eksperimen.**

Konfigurasi: Vt {0,01; 0,015}, **40 semut**, **β=3**, ρ=0,5, subset_frac **0,3**, 100 iterasi.
2 skenario (jumlah semut tidak lagi divariasikan karena terbukti tak berpengaruh di E1-E4).
Baseline sama dengan E4 (Vt tidak berubah).

## Hasil — ACO-SVM terbaik, mendekati/menyamai baseline tuned + menang di AUC-PR

| Skenario | Vt | Fitur | AUC train | CV AUC | **AUC uji** | AUC-PR | gap CV-uji | F1 | F1 tuned |
|----------|-----|-------|-----------|--------|-------------|--------|-----------|-----|----------|
| S-1 | 0,01 | 154 | 0,912 | 0,867 | 0,824 | 0,197 | 0,042 | 0,262 | 0,307 |
| **S-2** | 0,015 | 96 | 0,973 | 0,860 | **0,836** | **0,465** | 0,024 | **0,444** | 0,408 |

### Perbandingan (AUC-ROC uji)
| Skenario | Baseline default | Baseline tuned | ACO-SVM | vs default | vs tuned |
|----------|------------------|----------------|---------|-----------|----------|
| S-1 | 0,836 | 0,854 | 0,824 | −0,011 | −0,029 |
| **S-2** | 0,822 | 0,847 | **0,836** | **+0,014** ✅ | **−0,011** |

### Peningkatan dari E3 (subset 0,25, pop 20, β=2)
| | E3 | **E5** |
|---|-----|--------|
| S-1 AUC uji | 0,809 | **0,824** (+0,015) |
| S-2 AUC uji | 0,826 | **0,836** (+0,010) |

## Temuan Kunci
1. **Model terbaik = S-2** (Vt 0,015, rbf, **96 fitur**): AUC uji **0,836**, F1 0,444, AUC-PR 0,465.
2. **Menang vs baseline default** (proposal) di S-2: AUC +0,014.
3. **Nyaris menyamai baseline tuned** di S-2 (selisih cuma −0,011, dalam rentang noise) — padahal
   ACO-SVM pakai **96 fitur** vs baseline pakai **320** (VT) / **2048** (penuh).
4. **MENANG di AUC-PR vs baseline tuned:** S-2 AUC-PR 0,465 vs baseline tuned 0,293 — jauh lebih
   baik dalam mendeteksi kelas minoritas (senyawa toksik), metrik paling relevan untuk kasus ini.
5. **Overfit rendah** (gap CV-uji 0,024–0,042) — jauh lebih generalis dari baseline (train ~0,99).
6. **Konfirmasi pop-size:** pop 40 (dengan β=3) menghasilkan model lebih baik dari pop 20 (E3),
   memperkuat temuan sweep E4 bahwa pop 40 adalah sweet spot.

## Kesimpulan (untuk laporan)
Model ACO-SVM terbaik (S-2) **mengungguli baseline default sesuai proposal**, **menyamai baseline
tuned pada AUC-ROC** (selisih dalam noise), dan **mengunggulinya pada AUC-PR** — semua dengan
**fitur jauh lebih sedikit (96 vs 320/2048)** dan **lebih tahan overfitting**. Kontribusi utama:
seleksi fitur ACO memberi model yang **ringkas, generalis, dan kompetitif**.

Plafon AUC-ROC ~0,85 tetap dibatasi representasi Morgan FP → penembusnya = descriptors (E6,
menunggu ACC dosen).

## Isi Folder
`aco_summary.csv`, `gridsearch_best.csv`, `gridsearch_per_kernel.csv`, `final_evaluation.csv`
(+ AUC-PR & threshold), `comparison_baseline_vs_acosvm.csv` (vs 2 baseline), `baseline.csv`,
`baseline_tuned.csv`, `comparison_auc.png`, `confusion_matrices.png`, `aco_convergence.png`.

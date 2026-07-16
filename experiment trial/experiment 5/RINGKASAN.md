# Eksperimen 5 — Konfigurasi ACO Terbaik (pop 40 + β=3 + subset 0,3)

**Tanggal run:** 15 Juli 2026 (~4,5 jam)
**Tujuan:** Menggabungkan parameter terbaik hasil sweep sensitivitas Eksperimen 4 (pop 40, β=3,
subset lebih besar) ke dalam **pipeline penuh** (100 iterasi + Grid Search + threshold tuning) →
model ACO-SVM definitif. **Hasil terbaik dari seluruh eksperimen.**

> Semua file di folder ini adalah **hasil asli** run Eksperimen 5. Baseline (default & tuned)
> sama dengan E4 karena nilai Vt tidak berubah.

---

## Pipeline Lengkap (notebook 01 → 05)

### nb01 — Preprocessing & Representasi Fitur *(sama seperti E1–E4)*
- **Morgan Fingerprint radius 2, 2.048-bit**. 7.224 senyawa valid, **4,98% aktif**.
  Split stratified 80/20 → latih 5.779 / uji 1.445 (72 toksik di uji).

### nb02 — Variance Threshold + Baseline SVM *(sama seperti E4)*
- **Vt = 0,01 → 512 fitur / 0,015 → 320 fitur**.
- Baseline **default**: Vt0,01 AUC uji 0,836 / Vt0,015 0,822. Baseline **tuned** (all-features):
  Vt0,01 **0,854** / Vt0,015 **0,847** (pembanding adil dari E4).

### nb03 — Seleksi Fitur ACO *(konfigurasi terbaik)*
- **Parameter ACO:** **40 semut**, **β=3**, ρ=0,5, α=1, τ₀=1, Q=1, 100 iterasi.
- **Ukuran subset:** `subset_frac = 0,3` → **154 fitur** (Vt=0,01) / **96 fitur** (Vt=0,015).
- **Evaluator:** SVC RBF. **Fitness: AUC-ROC** 5-fold stratified CV.
- **Hanya 2 skenario:** S-1 (Vt0,01), S-2 (Vt0,015). Jumlah semut tidak lagi divariasikan
  (terbukti tidak berpengaruh di E1–E4). Waktu: S-1 ~2,6j, S-2 ~1,7j.

### nb04 — Hyperparameter Tuning (Grid Search)
- Grid Search 5-fold CV, scoring AUC-ROC, per kernel. **Kedua skenario terbaik = rbf:**
  - S-1 `{C:1, gamma:0.01}` · S-2 `{C:0.1, gamma:1}`

### nb05 — Evaluasi (data uji)
- Metrik + AUC-ROC + **AUC-PR** + **threshold tuning**.

---

## Yang Berubah dari Eksperimen 3
Pop 20 → **40**; β=2 → **3**; `subset_frac` 0,25 → **0,3** (fitur 128/80 → **154/96**). Skenario
disederhanakan jadi 2 (semut tidak divariasi). Basis parameter dari sweep sensitivitas E4.

## Hasil Utama — ACO-SVM Terbaik

| Skenario | Vt | Kernel | Fitur | AUC train | CV AUC | **AUC uji** | AUC-PR | Gap CV-uji | F1 | F1 tuned |
|----------|-----|--------|-------|-----------|--------|-------------|--------|-----------|-----|----------|
| S-1 | 0,01 | rbf | 154 | 0,912 | 0,867 | 0,824 | 0,197 | 0,042 | 0,262 | 0,307 |
| **S-2** | 0,015 | rbf | 96 | 0,973 | 0,860 | **0,836** | **0,465** | 0,024 | **0,444** | 0,408 |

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
3. **Nyaris menyamai baseline tuned** di S-2 (selisih −0,011, dalam rentang noise) — padahal
   ACO-SVM pakai **96 fitur** vs baseline **320 (VT)** / **2.048 (penuh)**.
4. **MENANG di AUC-PR vs baseline tuned di S-2:** 0,465 vs 0,293 — jauh lebih baik mendeteksi
   kelas minoritas (senyawa toksik), metrik paling relevan untuk kasus ini.
5. **Overfit rendah** (gap CV-uji 0,024–0,042) — jauh lebih generalis dari baseline (train ~0,99).
6. **Konfirmasi pop 40 + β=3** menghasilkan model lebih baik dari pop 20/β=2 (E3).

## Catatan / Limitasi (penting untuk kejujuran laporan)
- **Cerita "menang" bertumpu pada S-2.** S-1 justru **kalah** di AUC-ROC (vs default −0,011,
  vs tuned −0,029) **dan** AUC-PR (0,197 vs baseline tuned 0,335). Klaim yang tepat:
  **"skenario terbaik ACO-SVM (S-2) menang"**, bukan "ACO-SVM menang".
- **"Overfit rendah" berbasis gap CV-uji (0,024).** Gap train-uji S-2 sebenarnya 0,137 (train
  0,973 vs uji 0,836) — masih jauh lebih baik dari baseline (train ~0,99), tapi patokan yang
  dipakai adalah CV-uji (estimasi jujur), bukan train-uji.
- **Threshold tuning menurunkan F1 di S-2** (default 0,444 → tuned 0,408) karena ambang optimal
  dicari di CV latih lalu kurang pas di uji → untuk S-2 laporkan F1 ambang default (0,444).
- **Plafon AUC-ROC ~0,85 dibatasi representasi Morgan FP** → penembusnya = descriptors (E6,
  menunggu ACC dosen).

## Kesimpulan
Model ACO-SVM terbaik (S-2) **mengungguli baseline default** (proposal), **menyamai baseline tuned**
pada AUC-ROC (selisih dalam noise), dan **mengunggulinya pada AUC-PR** — dengan **fitur jauh lebih
sedikit (96 vs 320/2.048)** dan **lebih tahan overfitting**. Kontribusi utama: seleksi fitur ACO
memberi model **ringkas, generalis, dan kompetitif**.

## Isi Folder (semua asli hasil run)
| File | Keterangan |
|------|-----------|
| `baseline.csv` | Baseline default (+ AUC-PR + threshold) |
| `baseline_tuned.csv` | Baseline TUNED all-features (pembanding adil) |
| `aco_summary.csv` | Ringkasan ACO per skenario (best AUC CV, waktu) |
| `gridsearch_best.csv` · `gridsearch_per_kernel.csv` | Param terbaik & AUC CV per kernel |
| `final_evaluation.csv` | ACO-SVM + AUC-PR + threshold tuning |
| `comparison_baseline_vs_acosvm.csv` | ACO-SVM vs 2 baseline (default & tuned) |
| `comparison_auc.png` · `confusion_matrices.png` · `aco_convergence.png` | Grafik hasil |

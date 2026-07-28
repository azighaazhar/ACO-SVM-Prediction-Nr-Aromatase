# Fingerprinter (dirty) v2

Iterasi kedua dari `../Fingerprinter (dirty)/` (v1) — **fully independent**: `data/`
di-copy langsung dari v1 (representasi fitur & data mentah tidak berubah, jadi PaDEL
tidak perlu dijalankan ulang), tapi seluruh `engine/` dan notebook **ditulis ulang
dari nol** (bukan copy-edit) supaya tidak ada sisa logika/asumsi dari v1 yang
kebawa tanpa sadar.

Folder ini berdiri sendiri — bisa di-zip & dipindah tanpa perlu root project atau
folder eksperimen lain.

## Kenapa v2 dibikin (bukan revisi v1)

Audit v1 menemukan beberapa hal yang perlu dibenerin sebelum bisa dipakai buat cari
parameter final:

1. **CV internal masih `StratifiedKFold` biasa**, padahal 14,6% baris di train v1
   sendiri adalah duplikat SMILES persis — resiko skor CV yang jadi acuan fitness
   ACO & Bayesian tuning ikut ke-inflate.
2. **`subset_frac` cuma 1 nilai (0,3)**, warisan dari E5/E6 (ruang fitur beda) —
   belum tau apakah itu optimal buat fingerprint PaDEL murni ini.
3. **Gak ada `auc_train`/`gap_train_test`** di hasil v1 — analisis overfitting harus
   dihitung ulang manual belakangan dari model yang di-refit.
4. **Klaim "menang AUC-PR vs baseline tuned" di v1 ternyata artefak leakage** —
   begitu dipisah antara test yang bocor (ada di train) vs yang genuinely baru,
   baseline tuned yang menang di AUC-ROC **dan** AUC-PR.

## Apa yang beda dari v1

| | v1 | v2 |
|---|---|---|
| CV internal (fitness ACO, Bayesian tuning, threshold) | `StratifiedKFold` | **`GroupKFold`** (grup = SMILES) |
| `subset_frac` | 1 nilai (0,3) | **sweep** (default: 0,15 & 0,3, gampang ditambah) |
| Diagnostik overfitting | tidak ada | **`auc_train` + `gap_train_test`** eksplisit di tiap hasil |
| Breakdown leakage | manual (audit terpisah) | **otomatis** di nb05 (AUC uji: semua / bocor / bersih) |
| `engine/` | — | ditulis ulang dari nol |
| `data/` | dihitung dari PaDEL | **di-copy dari v1** (PaDEL tidak run ulang) |

## Struktur

```
Fingerprinter (dirty) v2/
├── engine/            # aco.py, tuning.py, evaluation.py, features.py, grouping.py — fresh
├── data/               # DI-COPY dari v1 (input_smi, padel_output, processed/features & split)
├── notebooks/          # 01 (verifikasi copy + siapkan groups) .. 05 (evaluasi + sweep)
├── results/            # baseline.csv, aco_summary.csv, bayesian_best.csv, final_evaluation.csv
├── figures/            # aco_convergence.png, comparison_auc.png
└── models/             # {tag}_best.joblib per subset_frac yang di-sweep
```

## Alur

1. **nb01** — verifikasi data hasil copy identik ke v1, siapkan `groups_train.npy`/`groups_test.npy` (SMILES) untuk GroupKFold.
2. **nb02** — baseline default & tuned (VT 0,01, GroupKFold), sekarang dengan `gap_train_test`.
3. **nb03** — ACO **di-sweep** beberapa `subset_frac` (edit `SUBSET_FRACS` di sel konfigurasi). ⚠️ tiap nilai ≈ 2-3 jam (acuan v1), mulai dari daftar pendek dulu.
4. **nb04** — Bayesian tuning (GroupKFold) untuk tiap hasil sweep nb03.
5. **nb05** — tabel + plot perbandingan semua model (baseline + tiap subset_frac), termasuk breakdown AUC bocor vs bersih.

## Setelah dapet parameter terbaik di sini

Jalankan ulang dengan metodologi yang sama (GroupKFold + `subset_frac` yang menang)
di **`Fingerprinter (clean)/`** (data dedup+standardisasi) untuk angka final yang
dilaporkan — hasil di v2 ini masih dari data dirty, jadi tetap bukan pengganti clean.

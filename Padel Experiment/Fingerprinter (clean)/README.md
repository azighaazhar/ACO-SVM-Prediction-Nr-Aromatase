# Fingerprinter (clean)

Percobaan ACO-SVM dengan **PaDEL Fingerprinter (CDK, 1024-bit, search depth 8)** pada
**data BERSIH** (standardisasi + dedup + anti-kebocoran, sama seperti E6).

## Struktur
```
notebooks/   # nb preprocessing (bersih) -> prep .smi + nb proses hasil PaDEL + modeling
data/        # .smi input + CSV fingerprint hasil PaDEL + X/y/split
results/     # CSV hasil (baseline, bayesian_best, final_evaluation)
figures/     # PNG
models/      # .joblib
```

## Alur (PENTING: bersihin DULU, baru PaDEL)
1. **[Python]** SMILES mentah -> standardisasi (salt strip + netralisasi + tautomer) -> dedup
   -> molekul final -> file `.smi` → `data/`
2. **[PaDEL]** `.smi` -> Fingerprinter 1024, depth 8 -> CSV fingerprint → `data/`
3. **[Python]** gabung label (by ID) -> X, y, split -> baseline -> ACO -> tuning -> evaluasi
4. Bandingkan ke E6-v1 (RDKit hybrid, AUC 0,866) + versi dirty

Standardisasi HARUS sebelum PaDEL karena fingerprint dihitung dari struktur molekul.

# Fingerprinter (dirty)

Percobaan ACO-SVM dengan **PaDEL Fingerprinter (CDK, 1024-bit, search depth 8)** pada
**data KOTOR** (SMILES mentah, tanpa standardisasi/dedup) — buat uji coba awal.

## Struktur
```
notebooks/   # nb prep .smi (sebelum PaDEL) + nb proses hasil PaDEL + modeling
data/        # .smi input + CSV fingerprint hasil PaDEL + X/y/split
results/     # CSV hasil (baseline, bayesian_best, final_evaluation)
figures/     # PNG
models/      # .joblib
```

## Alur
1. **[Python/manual]** SMILES mentah -> file `.smi` (SMILES + ID) → `data/`
2. **[PaDEL]** `.smi` -> Fingerprinter 1024, depth 8 -> CSV fingerprint → `data/`
3. **[Python]** gabung label (by ID) -> X, y, split -> baseline -> ACO -> tuning -> evaluasi
4. Bandingkan ke E6-v1 (RDKit hybrid, AUC 0,866)

Catatan: "dirty" = sengaja pakai data kotor sebagai pembanding; versi bersih ada di
`Fingerprinter (clean)/`.

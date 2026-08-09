# Fingerprinter (clean-rdkit) — Ringkasan

Seleksi fitur **ACO-SVM** untuk prediksi toksisitas **NR-Aromatase** (Tox21) pada fingerprint
PaDEL, dengan mesin ACO (fitness sadar-ukuran + local pheromone update, konstruksi variable-size),
diuji pada **4 kernel** (rbf, poly, linear, sigmoid) dan **5 seed** (stabilitas).

---

## 1. Pipeline

`01_preprocessing` → `02_assemble` → `03_baseline` → `04_feature_selection_aco` →
`05_hyperparameter_tuning` → `06_evaluation` → `07_multiseed`. Tiap notebook punya HTML.

- **01–02 (preprocessing):** standardisasi RDKit (`.smi` → `clean_molecules.csv`) lalu rakit
  fingerprint PaDEL → `X/y/ids`. Langkah ini deterministik dan **diverifikasi identik** dengan
  data tervalidasi (assert byte-per-byte; PaDEL tidak dijalankan ulang, dipakai output yang ada).
- **03–06:** satu seed (42) sebagai narasi rinci.
- **07:** ulangi pipeline penuh untuk 5 seed `[42,43,44,45,46]`, agregasi mean ± std.

## 2. Data
PaDEL Fingerprinter (1024-bit, depth 8) di struktur RDKit-terstandarisasi. **5.570 molekul**,
aktif **253 (4,54%)**. Split **70/30 stratified** per seed.

## 3. Reduksi fitur & mesin ACO
- **Variance Threshold = 0,15** (dikalibrasi; di-*fit* pada data latih) → **~245 fitur** dari 1024.
  Sanity-check: baseline tidak anjlok (rbf stabil, poly/linear justru naik dibanding VT=0,01).
- **ACO** (`engine/aco.py`): variable-size (feromon dua-jalur pilih/tolak), fitness
  `0,95·AUC + 0,05·(1 − |S|/N)`, local pheromone update (ξ=0,1). Config: `beta=0,5`,
  `prescreen_k=None`, `n_ants=40`, `n_iter=50`, `patience=15`. Di ruang 245 fitur, pra-saring MI
  **tidak diperlukan** (ACO konvergen langsung — divalidasi di `smoketest/`).
- **Tuning** SVM: Optuna 50 trial, sama untuk baseline & subset ACO (perbandingan tuned-vs-tuned).
- **`max_iter=50000`** pada semua SVM: membatasi solver agar fit kernel **sigmoid** (non-PSD)
  tidak berputar sangat lama pada kombinasi parameter buruk. Kernel PSD konvergen jauh di bawahnya.

## 4. Hasil multi-seed (uji 30%, mean ± std, 5 seed)

| metode | kernel | AUC uji | AUC-PR | gap | n_fitur |
|---|---|---|---|---|---|
| baseline-tuned | rbf | **0,821 ± 0,016** | 0,272 | 0,147 | 245 |
| baseline-tuned | poly | 0,812 ± 0,017 | 0,214 | 0,094 | 245 |
| baseline-tuned | linear | 0,805 ± 0,018 | 0,203 | 0,107 | 245 |
| baseline-tuned | sigmoid | 0,807 ± 0,019 | 0,196 | 0,066 | 245 |
| ACO-tuned | rbf | **0,794 ± 0,015** | 0,217 | 0,183 | **45** |
| ACO-tuned | poly | 0,766 ± 0,039 | 0,170 | 0,138 | **39** |
| ACO-tuned | linear | 0,780 ± 0,030 | 0,153 | **0,047** | **42** |
| ACO-tuned | sigmoid | 0,768 ± 0,023 | 0,140 | 0,085 | **46** |

(baseline-default sbg konteks: rbf 0,819 · poly 0,732 · linear 0,719 · sigmoid 0,587.)

## 5. Bacaan hasil (jujur)

- **Baseline tuned kuat & stabil di semua kernel** (0,805–0,821, std ~0,016–0,019). Setelah
  di-tune, keempat kernel setara — termasuk poly/linear/sigmoid yang default-nya jauh lebih rendah.
- **ACO menghasilkan model sangat ringkas** (~39–46 fitur, **~5–6× lebih sedikit** dari 245) dengan
  **selisih AUC moderat**: rbf −0,027, linear −0,025, sigmoid −0,039, poly −0,046 terhadap
  baseline-tuned kernel yang sama.
- **rbf = ACO terbaik sekaligus paling stabil** (0,794, std 0,015).
- **linear = overfit paling rendah** (gap 0,047 vs baseline 0,107) dengan AUC 0,780 (~42 fitur) —
  kasus di mana seleksi fitur paling menguntungkan (model kecil, mulus, tahan-overfit).
- **poly = ACO paling tidak stabil** (std 0,039; subset yang terpilih berbeda-beda antar seed).
- **Efek jumlah semut:** menaikkan `n_ants/n_iter` dari 25/30 ke **40/50** memberi efek **CAMPURAN**,
  bukan seragam — **poly** (std 0,053→0,039, outlier ekstrem di AUC 0,676 hilang) dan **rbf**
  (0,029→0,015) jadi lebih stabil, tapi **linear** (0,015→0,030) dan **sigmoid** (0,017→0,023)
  justru sedikit lebih bervariasi. Jadi budget pencarian lebih besar menolong kernel yang
  sebelumnya kurang eksplorasi (poly), tapi bukan solusi umum yang menstabilkan semua kernel.
- **sigmoid:** default sangat buruk (0,587); setelah tuning pulih ke ~0,807 dan AUC-nya tidak
  terlalu bervariasi antar-5-seed, **tetapi** kernelnya non-PSD sehingga solvernya rentan
  (butuh `max_iter` dibatasi agar tidak berputar lama) — ketidakstabilan sigmoid muncul lebih
  sebagai masalah **komputasi/solver** daripada sebaran AUC pada rentang 5 seed ini.
- **AUC-PR** (metrik utama utk imbalance 4,5%): baseline-tuned unggul di semua kernel.

**Kesimpulan.** Mesin ACO (parsimoni + local update + variable-size) bekerja dan konvergen; nilai
utamanya adalah **model ~5–6× lebih ringkas** dengan biaya AUC moderat, paling menguntungkan pada
kernel **linear** (ringkas, overfit rendah). Untuk AUC puncak & kestabilan, fingerprint penuh yang
di-tune (rbf) tetap terbaik. Multi-seed mengonfirmasi tren ini konsisten, bukan kebetulan satu split.

## 6. Struktur folder
```
engine/        aco.py, features.py, evaluation.py, tuning.py, pipeline.py
smoketest/     smoke_kalibrasi.ipynb (+ HTML)
notebooks/     01..07 (+ HTML)
data/          input_smi/ · padel_output/ · clean_molecules.csv · processed/{features,split}
results/       baseline, aco_selection, aco_tuned, comparison_final, aco_vs_baseline,
               multiseed_raw, multiseed_summary, aco_config (csv/json)
figures/       aco_convergence, comparison_auc, roc_pr_curves, multiseed_boxplot, multiseed_bar
models/        svm_<kernel>.joblib (seed 42)
```

Versi ACO lama (fixed-size) diarsipkan di `Padel Experiment/_arsip/Fingerprinter (clean-rdkit)_ACO-lama/`.

## 7. Reproduktibilitas
Windows, `.venv`, `seed` eksplisit, `n_jobs=-1`, `max_iter=50000`. Kernel PSD (rbf/poly/linear)
deterministik; sigmoid non-PSD (disertakan sebagai pembanding).

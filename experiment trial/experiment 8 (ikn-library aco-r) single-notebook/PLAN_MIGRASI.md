# Plan Migrasi — Experiment 8 (ikn-library ACO-R) single-notebook

Migrasi seleksi fitur dari **ACO from-scratch (binary ACS)** ke **ikn-library `AntColonyOptimization` (ACO-R, continuous)**,
sesuai arahan Pak Isman (pakai library beliau, algoritma continuous). Basis: salinan dari
`experiment 7-v1 (renew fp-only) single-notebook` — data + pipeline sama, **cuma bagian ACO yang diganti**.

Status per 2026-09-01: **implementasi selesai + audit + smoke LOLOS, notebook siap run** (nunggu aba-aba run).

## REVISI arahan Pak Isman (2026-09-01) — soal budget & multiseed
- **Budget lewat ITERASI**, bukan max_evals: `Task(max_iters=n_iter)`, **n_iter = 50** (50 iterasi x 40 ant).
- **TIDAK pakai multiseed** — cukup satu run (seed 42). Section multiseed + summary mean±std + bar multiseed DIHAPUS.
- **Seed didefinisikan** (seed=42, fixed) biar reproducible (verified: seed sama -> subset sama).
- **best_config** balik ke basis **seed 42** (dari `comparison`), bukan rata-rata multiseed.
- Estimasi run: ~6-7 jam (3 kernel x 50 iterasi x 1 seed) + tuning. Feasible (library ACO-R sequential ~3-4s/eval).

## Polish profesional (2026-09-01)
- **Tuning tetap Optuna** (bukan GridSearch) — GridSearch di docs cuma tutorial glue; Optuna lebih baik buat C/gamma continuous + udah di v1.
- **population_size=40** (bukan default 30) — ruang 274 fitur butuh eksplorasi lebih luas.
- **scoring=roc_auc** (bukan accuracy default docs) — data imbalanced, accuracy menyesatkan.
- **alpha=0.95** (fitness parsimoni).
- Buang komentar/baris basi di `_search_space` (leftover "versi modular" dari v1).
- **Tambah leaderboard Optuna** (`results/tuning_leaderboard.csv` + tabel top-5 per kernel, kolom kernel/rank/C/gamma/degree/cv_auc) -> setara output rank GridSearch Pak Isman. tune_svm balikin study, aco_tune_eval kumpulin studies.
- **Tambah plot convergence Optuna** (Best CV ROC-AUC vs trial, per kernel, NAIK) -> paralel sama convergence ACO (fitness TURUN). Dua convergence: seleksi fitur (fitness-focused) + tuning (score-focused).
- Tuning: **keep Optuna** (Pak Isman cuma arahin ACO ke library, gak nyenggol tuning; Optuna udah dilihat di v1). Opsi ganti ke ACO-R tuning (SVMTuning subclass Problem, log-space C/gamma) = ablation, tunggu konfirmasi Bu Angel/Pak Isman.
- Yang dari library: cuma `Task`, `FeatureSelectionProblem`, `AntColonyOptimization`. aco_default_eval/aco_tune_eval/tune_svm = punya kita.

## BUG FIX (2026-09-02) — kernel model tuned salah
- **Bug:** pas rapihin `_search_space`, baris `trial.suggest_categorical("kernel",[kernel])` dibuang. Ternyata baris itu yang bikin "kernel" masuk `study.best_params`. Tanpa itu, model final `SVC(**dict(study.best_params, class_weight="balanced"))` -> kernel HILANG -> default ke "rbf". Jadi aco_tuned_linear/poly kebangun sebagai RBF (salah). rbf lolos kebetulan.
- **Dampak (run buggy):** comparison ACO-tuned linear/poly + model tersimpan SALAH; best_CV/leaderboard BENER (objective pakai kernel bener); best_config (rbf) kebetulan bener.
- **Fix:** di tune_svm -> `best_params = dict(study.best_params, kernel=kernel)`; model & return pakai best_params. Verified: model.kernel bener + best_value == re-eval (linear/poly/rbf).
- **Audit ulang line-per-line semua cell:** gada bug lain. Perlu FULL RE-RUN (opsi A) buat regenerate hasil yang bener.

## Perbaikan pra-run final (2026-09-02) — hasil review 2 AI
- **#2 Pelaporan (markdown):** catatan auc_cv/best_CV = metrik seleksi (optimistis/selection bias), auc_test = evaluasi final jujur; confusion/f1 = threshold default, f1_tuned = threshold optimal.
- **#3 CSV sync:** `clean_molecules.csv` dipindah simpan ke SETELAH filter FP gagal (5570 -> 5569, sinkron X/y).
- **#4 Inference bundle:** `results/inference_bundle.json` (Morgan config + indeks VT 1024->274 + subset ACO per kernel) buat prediksi SMILES baru.
- **#5 Environment:** `results/environment.json` (versi python/rdkit/sklearn/optuna/ikn-library/dll) buat reproducibility.
- **Keterbatasan (section 9):** selection bias CV internal, VT unsupervised di training penuh, tanpa nested CV (cukup krn test held-out), satu seed = deterministik tapi belum ukur kestabilan (multiseed di luar cakupan).
- Kesimpulan review: NOL test-set leakage, auc_test valid, pipeline AMAN buat eksperimen final. Nested CV opsional (test held-out cukup + mahal). Semua perbaikan gak ngubah metodologi/angka model.

## Iterasi 2 perbaikan (2026-09-02) — dari analisis hasil run pertama
- **Motivasi:** (1) tuning Optuna nyaris gak ngefek (poly malah turun) karena search gamma numerik gak bisa milih "scale" (default), (2) kurva konvergensi ACO masih gerak di iterasi 50 (kurang).
- **FIX A - gamma 2-mode:** `_search_space` kasih `suggest_categorical("gamma_mode", ["scale","numeric"])` -> gamma = "scale" ATAU numerik. Jadi tuning minimal >= default. tune_svm pakai `trial.set_user_attr("svc_params")` + ambil dari best_trial (biar param SVC bener, bukan param trial mentah). Tabel hyperparam + leaderboard di-handle biar terima gamma string "scale".
- **FIX B - iterasi:** `n_iter` 50 -> 100 (biar konvergen). Konsekuensi ACO ~2x (~5+ jam).
- **processed/split saving:** simpan `data/processed/features/{X,y}.npy` + `data/processed/split/{train_idx,test_idx,vt_mask}.npy` (biar konsisten konvensi modular + bisa reuse).
- Smoke: gamma 2-mode verified (rbf pilih scale, poly numeric, best_val==reeval, tabel/leaderboard handle string). Perlu FULL RE-RUN (~5,5 jam) buat hasil baru.

## Keputusan & konfigurasi (fixed)
- **Dataset TETAP punya kita** (preprocessing sendiri: standardisasi + dedup RDKit, 5569 mol, 253 aktif 4,54%).
  Arahan Pak Isman cuma soal ACO, bukan dataset. Loader `load_tox21` library TIDAK dipakai.
- **Algoritma seleksi fitur:** `AntColonyOptimization` (ACO-R, continuous) dari **ikn-library 0.13.0** (versi di-pin, jangan update).
- **Cara feature selection:** `FeatureSelectionProblem` nyediain ruang continuous [0,1] per fitur (`dimension=n_fitur`),
  ACO-R nyari nilai continuous, di-**threshold 0.5** jadi subset (nilai >= 0,5 = fitur kepilih).
- **Fitness parsimoni** = `alpha` di FeatureSelectionProblem. `alpha=0.95` -> identik rumus lama `0,95*ROC-AUC + 0,05*(1-|S|/N)`.
- **Metrik keputusan tetap ROC-AUC cross-validation** (`scoring="roc_auc"`, `cv=StratifiedKFold`). Sesuai aturan Pak Isman
  (library-nya pakai `cross_val_score` literal di dalam FeatureSelectionProblem).
- **Optuna TETAP** buat tuning hyperparameter SVM (jalan setelah seleksi fitur, gak kesentuh).
- Kernel: rbf/poly/linear. `max_iter=-1`. Satu daftar `METRICS` dipakai di semua tabel (kaya v1).
- **Gaya kode: lugu / ngikut docs ikn** — no type hints, no docstring formal, no try/except berlebihan,
  komentar secukupnya, print f-string biasa. Biar keliatan ngikutin dokumentasi, bukan generated.

## Struktur folder
```
experiment 8 (ikn-library aco-r) single-notebook/
├── 08_pipeline.ipynb            # notebook (ACO diganti ikn-library ACO-R)
├── PLAN_MIGRASI.md              # file ini (plan + checklist + audit)
├── data/
│   ├── raw/
│   │   └── nr-aromatase.smiles  # sumber (disalin dari v1)
│   └── clean_molecules.csv      # auto pas run
├── results/                     # auto pas run (CSV + JSON)
└── models/                      # auto pas run (*.joblib)
```

## Yang sudah diverifikasi (source GitHub + tes eksekusi + docs)
- `AntColonyOptimization(population_size=30, archive_size=50, intensification=0.1, evaporation=0.85, seed=None)` — archive-based (Socha & Dorigo 2008), continuous.
- `FeatureSelectionProblem(X, y, estimator=None, cv=5, scoring="accuracy", alpha=0.99, threshold=0.5)` — expose bounds continuous [0,1], fitness pakai `cross_val_score`.
- `selected_features(best_x)` balikin **indeks** fitur (langsung buat `X[:, idx]`).
- Konvergensi: `iters, scores = task.convergence_data()` — Task rekam otomatis, gak perlu loop manual.
- Tes dummy: ACO-R + FeatureSelectionProblem + SVC(balanced) + StratifiedKFold + roc_auc + alpha=0.95 -> JALAN, balikin subset.
- Docs Notes: "continuous algorithms like AntColonyOptimization can also optimize the problem" + anjuran held-out test (kita udah lakuin).

## ACO_CONFIG (rencana param library)
```python
ACO_CONFIG = dict(
    n_ants=40,             # population_size (ant per iterasi)
    max_evals=2000,        # 40 ant x 50 iterasi
    archive_size=50,       # memori solusi terbaik (default library)
    intensification=0.1,   # q, keserakahan (default)
    evaporation=0.85,      # xi, kecepatan konvergen (default)
    alpha=0.95,            # bobot fitness parsimoni (di FeatureSelectionProblem)
    n_folds=5,
)
```

## Checklist per tahap
- [x] **0. Folder** — SELESAI 2026-09-01: copy v1 -> exp 8, notebook `08_pipeline.ipynb` (raw smiles checksum identik v1), output di-clear (30 cell, 0 output), results/models/clean_molecules TIDAK dibawa (auto pas run)
- [x] **1. Setup cell** — SELESAI + smoke OK 2026-09-01: import ikn ditambah; `ACO_CONFIG` -> param library. CATATAN: buang `mutual_info_classif`/`Parallel`/`delayed` DITUNDA ke tahap 2 (dipasangkan sama hapus class yang makainya, biar import gak dicabut selagi masih dipakai)
- [x] **2. Helper cell** — SELESAI + smoke OK 2026-09-01: HAPUS class `AntColonyFeatureSelector` + `_make_evaluator`; `aco_select` baru pakai ACO-R (FeatureSelectionProblem + AntColonyOptimization + `task.convergence_data()`), hist={iters,scores,best_fit}; import `mutual_info_classif`/`Parallel`/`delayed` dibuang; markdown deskripsi diupdate ke ACO-R; tuning/eval/run_seed TETAP utuh
- [x] **3. Tahap 6 (display)** — SELESAI + smoke OK 2026-09-01: display per kernel (n fitur + % reduksi + ROC-AUC CV dihitung via cross_val_score + fitness); tabel config -> param ACO-R (auto-adapt); plot konvergensi -> `iters`/`scores` dari `convergence_data()` (fitness minimized, makin kecil makin bagus). Verifikasi internal: fitness cocok rumus 0,95*(1-auc)+0,05*(|S|/N)
- [x] **4. Sisanya (verifikasi)** — LOLOS 2026-09-01: downstream (baseline, Optuna tune_svm, aco_default/tune_eval, run_seed, eval, multiseed, best_config) TIDAK disentuh + konsisten. Nol sisa key lama (aco_hist auc/fitness/size, ACO_CONFIG lama), nol fungsi/class kehapus, subsets(indeks int) aman di downstream. Cuma 6 cell berubah vs v1. alpha=0.95 di-set di ACO_CONFIG (setup) -> mengalir ke FeatureSelectionProblem(alpha=cfg["alpha"]) di aco_select
- [x] **5. Audit + smoke** — LOLOS 2026-09-01: audit statik menyeluruh (syntax/jembatan/path/import/METRICS/semicolon/fungsi) + smoke integrasi end-to-end (baseline -> aco_select ACO-R -> aco_default -> aco_tune -> comparison 6 baris -> multiseed 12 baris -> best_config) semua nyambung, gada cacat. Smoke dibersihin, notebook tetap fresh
- [ ] **6. Full re-run** (~5-6 jam) -> semua artefak regenerate
- [ ] **7. Audit hasil** — angka masuk akal, reproducibility (seed sama -> subset sama), best_config dari multiseed

## Hal yang perlu diperhatikan pas implement
- **Reproducibility:** mastiin seed di `AntColonyOptimization(seed=...)` + `StratifiedKFold(random_state=seed)` -> subset sama tiap run. Tes dulu.
- **Konvergensi dini (ACO-R):** docs bilang ACO-R kuat di fungsi mulus, bisa konvergen ke satu basin di masalah multimodal. Jaga pakai `archive_size`/`max_evals` cukup.
- **best_config dari multiseed** (bukan seed 42) — konsisten sama perbaikan di v1.
- `run_seed` (multiseed) otomatis pakai `aco_select` baru; pastiin seed diteruskan.

## Konsekuensi
- WAJIB full re-run — subset berubah -> semua downstream (comparison, multiseed, model, best_config) berubah.
- Narasi metodologi paper: ACO-R (continuous, archive-based, Socha & Dorigo 2008) + threshold decode + fitness parsimoni (alpha). Bukan ACS/local-update/MI lagi.
- v1 (from-scratch) TETAP utuh sebagai rekaman/pembanding.

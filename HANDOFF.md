# HANDOFF — Status & Target Berikutnya (E6)

Ringkas: posisi terkini + apa yang harus dikerjakan berikutnya. Konteks & hasil lengkap ada
di **`progress.md`**; arsip tiap eksperimen (dengan pipeline penuh) di **`experiment trial/`**.
Baca dua itu untuk detail.

---

## Posisi Terkini (setelah Eksperimen 6-v1 — MODEL TERBAIK & TERJUJUR)

**E6-v1: data DIBERSIHKAN (kebocoran 29,8%→0) + representasi HYBRID (FP + descriptors) + Bayesian tuning.**
Model terbaik = **S-1** (Vt 0,01, rbf, **213 fitur**): **AUC-ROC uji 0,866**, AUC-PR 0,340, overfit nol.

| AUC-ROC uji (data bersih) | S-1 (Vt0,01) | S-2 (Vt0,015) |
|---|---|---|
| Baseline default | 0,860 | 0,859 |
| Baseline tuned | 0,851 | 0,851 |
| **ACO-SVM (E6-v1)** | **0,866** ✅ | 0,856 |

- ✅ **ACO-SVM > baseline TUNED di KEDUA skenario (2/2)** — membalik cerita E4/E5.
- ✅ S-1 menang vs SEMUA baseline; menang AUC-PR (0,340 vs 0,265); gap CV-uji −0,006 (overfit nol).
- ⚠️ Uji kecil (51 aktif) → selisih +0,005..+0,015 **dalam rentang noise**; perlu multi-seed.
- ⚠️ Angka **TAK sebanding langsung ke E1–E5** (dataset beda karena dibersihkan; E5 dulu bocor 30%).
- Detail & arsip: `experiment trial/experiment 6-v1/` (notebook + HTML + model + kode).

### Ablation Representasi (E6-v1 vs v2 vs v3 — data bersih, AUC-ROC, config identik)
| Representasi | AUC uji | AUC-PR | ACO-SVM vs baseline tuned |
|--------------|---------|--------|---------------------------|
| **v1 Hybrid** (FP+desc) | **0,866** 🥇 | 0,340 | **menang 2/2** |
| v2 Descriptor-only | 0,835 🥈 | 0,281 | kalah (−0,014) |
| v3 FP-only (clean) | 0,811 🥉 | 0,233 | S-2 menang, S-1 kalah |

**Urutan: Hybrid > Descriptor-only > FP-only.** Temuan: descriptor sendiri > FP sendiri
(sifat fisikokimia lebih informatif dari substruktur); hybrid gabungan = terbaik & tempat ACO paling
menonjol. Detail: `experiment trial/experiment 6-v2 (...)` & `6-v3 (...)`.

**Menunggu review user** sebelum lanjut (scoring F1/AUC-PR, atau PaDEL descriptors).

---

## Posisi Sebelumnya (Eksperimen 5 — model terbaik FP-only, data masih kotor)

Model ACO-SVM terbaik = **Eksperimen 5, skenario S-2** (Vt 0,015, kernel rbf, **96 fitur**):
- **AUC-ROC uji 0,836** · **AUC-PR 0,465** · F1 0,444 (ambang default).
- Konfigurasi ACO E5: **40 semut, β=3, subset_frac 0,3**, ρ=0,5, 100 iterasi, fitness AUC-ROC.

Perbandingan (AUC-ROC uji):
| | Vt0,015 | Vt0,01 |
|---|---------|--------|
| Baseline default (proposal) | 0,822 | 0,836 |
| Baseline tuned (all-features) | 0,847 | 0,854 |
| **ACO-SVM (E5)** | **0,836 (S-2)** | 0,824 (S-1) |

**Kesimpulan posisi:**
- ✅ Menang vs baseline **default** (S-2: +0,014).
- ❌ Kalah tipis vs baseline **tuned** pada AUC-ROC (S-2: −0,011; S-1: −0,029).
- ✅ **Menang vs baseline tuned pada AUC-PR** (S-2: 0,465 vs 0,293) — metrik paling relevan
  untuk deteksi kelas toksik minoritas (5% aktif).
- ✅ Lebih hemat fitur (96 vs 320/2.048) & lebih tahan overfit (gap CV-uji 0,024).
- **Plafon AUC-ROC ~0,85 dibatasi representasi Morgan FP**, bukan oleh ACO.

---

## Yang SUDAH Selesai (E1–E5) — JANGAN diulang
- E1: pipeline proposal (Vt 0,1/0,2, fitness F1) → gagal (fitur terlalu sedikit).
- E2: Vt 0,01/0,015 + fitness AUC-ROC → melompat kompetitif, tapi < baseline.
- E3: subset 0,25 + threshold tuning → S-2 lewati baseline default.
- E4: baseline tuned (pembanding adil) + AUC-PR + sweep sensitivitas ACO (pop 40 & β=3 terbaik).
- E5: gabung pop 40 + β=3 + subset 0,3 → **model terbaik** (di atas).
- Temuan mantap: **jumlah semut tidak berpengaruh**; subset besar → diminishing returns &
  mendekati baseline (kehilangan nilai reduksi fitur); plafon dibatasi representasi.

---

## Benchmark Eksternal (hasil riset, di luar proposal — Juli 2026)

Proposal cuma mengutip **Dan et al. 2025** (BACO+SVM, Tox21 NR-Aromatase, AUC = **0,6856**) —
ini **sudah dilewati sejak E2** (AUC ≥ 0,78). Riset tambahan menemukan benchmark lain yang
**jauh lebih berat**, di luar scope proposal:

| Sumber | Metode | AUC NR-Aromatase |
|---|---|---|
| Dan et al. 2025 (di proposal) | BACO + SVM | 0,6856 |
| Tox21 Challenge asli (2015) | DeepTox | 0,834 |
| **Reproducible Leaderboard 2025** (arXiv 2511.14744) | DeepTox (re-eval) | **0,928** |
| — | Random Forest | 0,917 |
| — | XGBoost | 0,912 |
| — | Graph Isomorphism Network | 0,906 |
| — | TabPFN | 0,898 |
| — | Self-Normalizing NN | 0,896 |
| — | Chemprop | 0,873 |
| — | GPT-OSS 120B | 0,829 |

Model terbaik kita (E5 = 0,836; Baseline tuned = 0,847) **di atas** Dan et al. & DeepTox 2015,
tapi **di bawah** hampir semua metode di leaderboard 2025 (RF/XGBoost/GNN — beda keluarga
metode dari SVM, wajar SVM kalah dari ensemble/GNN di data fingerprint). **Belum jelas mana
yang dimaksud Bu Angel sebagai "jurnal utama"** — lihat pertanyaan pending di bawah.

---

## TARGET BERIKUTNYA — Eksperimen 6 (menunggu ACC & jawaban Bu Angel)

**Tujuan:** menembus plafon AUC-ROC ~0,85 yang dibatasi Morgan FP, dengan menambah
**representasi fitur** (hybrid). Rencana final, dijalankan **sequential** (bukan digabung
sekaligus) supaya efek representasi & metrik bisa dianalisis terpisah:

### E6-v1 — Hybrid representation, metrik tetap AUC-ROC (jalan duluan)
1. **Representasi: Hybrid** = Morgan FP (2048-bit) + **RDKit molecular descriptors** (~200
   fitur fisikokimia: MolWeight, LogP, TPSA, cincin aromatik, H-donor/acceptor, dll),
   digabung jadi satu ruang fitur. **Langsung hybrid, TIDAK perlu descriptors-only terpisah**
   dulu — hybrid itu superset, lebih efisien (hemat 1 run ACO penuh), dan kontribusi
   descriptors vs Morgan FP tetap bisa dianalisis dari fitur mana yang dipilih ACO nantinya.
   - **WAJIB teknis:** `StandardScaler` **hanya ke kolom descriptors** (kontinu, skala beda-beda)
     — JANGAN scale kolom Morgan FP (biner 0/1, harus tetap apa adanya). Bersihkan NaN/inf
     dari hasil RDKit descriptor calculator.
   - Boleh tetap satu notebook (bukan notebook terpisah) — cukup modifikasi tahap preprocessing
     untuk hitung+scale+concat descriptors setelah fingerprint. Aturan "notebook terpisah"
     dari pembimbing berlaku untuk beda **algoritma** (ACO vs BACO/GWO/PSO), bukan beda
     representasi fitur dalam satu pipeline ACO-SVM yang sama.
2. **Metrik/objektif: tetap AUC-ROC** (fitness ACO + Grid Search) — SAMA seperti E5, supaya
   E6-v1 bisa dibandingkan apple-to-apple langsung ke E5 (satu-satunya variabel yang berubah
   = representasi fitur).
3. **Parameter ACO: tetap** pop 40, β=3, ρ=0,5, 100 iterasi, subset_frac ~0,25–0,3 (hasil
   optimal dari E4/E5 — jangan sweep ulang pop/subset, sudah diminishing returns).
4. **Tuning SVM: Bayesian optimization (Optuna)** menggantikan Grid Search — lebih efisien
   untuk ruang parameter yang mungkin lebih luas di fitur hybrid. Hanya untuk hyperparameter
   SVM, BUKAN parameter ACO.
5. **PENTING — baseline juga harus hybrid:** bikin **Baseline default (hybrid)** & **Baseline
   tuned (hybrid)** baru (SVM di semua fitur hybrid, tanpa ACO) sebagai pembanding. Baseline
   Morgan-only (E1–E5) TIDAK adil dibandingkan ke ACO-SVM hybrid, karena baseline lama tidak
   pernah punya akses ke descriptors. Baseline hybrid ini murah (cuma Grid Search/Bayesian,
   tidak perlu ACO).
6. Benchmark hasil E6-v1 (AUC-ROC) terhadap: E5, Baseline default (hybrid), Baseline tuned
   (hybrid), dan tabel benchmark eksternal di atas.

### E6-v2 — lanjutan bersyarat, HANYA jika hasil E6-v1 sudah dilihat dulu
Kalau setelah E6-v1 masih relevan untuk dicoba (tergantung hasil v1 + jawaban Bu Angel soal
metrik headline):
1. **Representasi: sama** (hybrid, dari E6-v1) — supaya efek metrik terisolasi dari efek
   representasi.
2. **Metrik/objektif: ganti ke F1 atau AUC-PR** (`average_precision`) di fitness ACO + tuning
   SVM — perlu run ACO ulang dari nol (bukan sekadar ganti scoring Grid Search) karena fitur
   yang dipilih ACO ikut berubah kalau sinyal fitness-nya beda.
3. **Baseline hybrid WAJIB di-re-tune ulang** pakai metrik yang sama (F1/AUC-PR), supaya adil
   — jangan bandingkan ACO-SVM yang dioptimasi metrik baru ke baseline yang masih dioptimasi
   AUC-ROC lama.

### Bonus murah — bisa dikerjakan kapan saja, TIDAK butuh run ACO baru
Re-score subset **Morgan-only E5 yang sudah ada** (154/96 fitur) pakai Grid Search dengan
scoring F1/`average_precision` (bukan `roc_auc`) — cuma butuh Grid Search ulang (menit, bukan
jam), kasih data poin tambahan murah tanpa nunggu ACO. Baseline Morgan-only juga bisa di-re-tune
serupa untuk pembanding.

---

## Menunggu Keputusan/Klarifikasi Bu Angel (sebelum mulai E6)

1. **"Jurnal utama" yang mana persis?** Ada 2 kandidat dengan kesulitan sangat beda (lihat
   tabel benchmark eksternal di atas):
   - Dan et al. 2025 (0,6856) → **sudah dilewati sejak E2**, E6 jadi opsional/penguat saja.
   - Leaderboard Tox21 2025 (RF/XGBoost/GNN, 0,87–0,93) → **belum tercapai**, target sangat berat
     untuk pendekatan berbasis SVM.
2. **F1 untuk apa persis?** Sebagai objektif optimasi (ganti AUC-ROC di fitness ACO + tuning),
   atau cukup dilaporkan sebagai metrik evaluasi tambahan (sudah dilaporkan sejak awal)?
3. **Definisi berhasil vs baseline tuned:** cukup unggul vs baseline **default** (sudah
   tercapai sejak E3/E5), atau harus vs baseline **tuned** juga (belum tercapai di AUC-ROC,
   tercapai di AUC-PR)?

Konfirmasi: **baseline boleh di-re-tune ulang kalau ada perubahan metrik** — sudah disepakati,
lakukan ke semua model yang dibandingkan supaya adil, bukan cuma ke ACO-SVM.

Jangan mulai E6-v2 (ganti metrik) sebelum poin 2 & 3 jelas. E6-v1 (hybrid representation, tetap
AUC-ROC) boleh langsung jalan karena tidak bergantung ke jawaban-jawaban di atas.

---

## Catatan Lingkungan / Cara Run (laptop Windows)
- Jalankan via **VSCode + kernel `.venv`**. **JANGAN** install `jupyter` penuh (kena Long Path
  Windows) — cukup **`ipykernel` (pin < 7)**.
- Full run headless via **`nbconvert`**. Notebook 03 (ACO) ± 3 jam pada i5-10300H, `N_JOBS=6`;
  notebook 02 & 05 cepat (bisa di-run ulang tanpa mengulang 03/04).
- ACO adalah tahap terberat. Untuk E6 (hybrid + Bayesian), benchmark kecil dulu sebelum
  full run. Di MacBook M3 8GB: Grid Search/analisis ringan boleh; run ACO penuh lebih baik di Windows 16GB.
- Semua `random_state = 42`. Simpan tiap eksperimen ke `experiment trial/experiment N/` + `RINGKASAN.md`
  (format self-contained: pipeline nb01→05 + hasil + temuan + limitasi).
- **Dependency baru buat E6:** `optuna` (Bayesian tuning) belum ada di `requirements.txt` —
  tambahkan (`pip install optuna`) saat mulai implementasi. RDKit descriptor generator
  (`rdkit.Chem.Descriptors` / `rdkit.ML.Descriptors.MoleculeDescriptors`) sudah tercakup di
  `rdkit` yang sudah terpasang, tidak perlu paket baru untuk itu.

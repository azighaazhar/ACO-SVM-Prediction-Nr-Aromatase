# Fingerprinter (clean-rdkit)_new aco — Ringkasan

Eksperimen seleksi fitur **ACO-SVM** untuk prediksi toksisitas **NR-Aromatase** (Tox21), memakai
mesin ACO dengan **fitness sadar-ukuran (parsimoni)** + **local pheromone update**, diuji pada
3 variasi kernel evaluator (rbf, poly, linear).

---

## 1. Tujuan

Menguji apakah seleksi fitur ACO dapat menghasilkan model yang **jauh lebih ringkas** (sedikit
fitur) dengan performa yang tetap kompetitif terhadap model yang memakai seluruh fingerprint,
sekaligus menerapkan mekanika ACO yang benar (bukan sekadar peringkat heuristik).

---

## 2. Data & provenance

- Representasi: **PaDEL Fingerprinter** (CDK, 1024-bit, search depth 8).
- Molekul dibersihkan dengan **RDKit** (salt strip → uncharge → tautomer canonical → dedup by
  canonical SMILES), lalu difingerprint di PaDEL dengan standardisasi PaDEL **dimatikan** (biar
  tidak dobel-standardisasi). **5.570 molekul**, aktif **253 (4,54%)**.
- **Seluruh data disalin verbatim** dari eksperimen `Fingerprinter (clean-rdkit)` — `input_smi/`,
  `padel_output/`, `clean_molecules.csv`, dan matriks fitur (`X.npy`, `y.npy`, `ids.npy`,
  `feature_names.txt`) — **diverifikasi identik lewat hash** (md5 cocok persis ke sumber).
  Sengaja **TIDAK diekstrak ulang dari nol** (bukan dijalankan ulang lewat RDKit/PaDEL) — ini
  keputusan sengaja, bukan langkah yang kelewat: eksperimen ini menguji **mesin ACO baru**,
  jadi representasi fitur harus persis sama dengan `clean-rdkit` (ACO lama) supaya satu-satunya
  variabel yang berubah adalah algoritma ACO-nya. Kalau PaDEL dijalankan ulang dari `.smi`, gak
  ada jaminan 100% deterministik (tools Java eksternal) — risiko diam-diam menghasilkan fitur
  sedikit berbeda dan mencemari perbandingan ACO-lama-vs-ACO-baru. Seluruh engine & notebook
  (kode pemrosesan, ACO, tuning, evaluasi) tetap ditulis dari nol khusus eksperimen ini
  (independen) — yang disalin murni datanya, bukan kode/logic-nya.
- **Split 70/30 stratified** (seed 42): satu split tetap agar evaluasi akhir di data uji yang
  belum pernah dilihat model.

---

## 3. Mesin ACO

Ditulis dari nol di `engine/aco.py`. Karakteristik:

| Aspek | ACO fixed-size umum | Mesin di sini |
|---|---|---|
| Konstruksi subset | fixed-size (`subset_frac` ditetapkan) | **variable-size** — tiap fitur diputus ikut/tidak sendiri (feromon dua-jalur select/reject); ukuran subset muncul dari proses |
| Fitness | AUC saja | **sadar-ukuran**: `0,95·AUC + 0,05·(1 − |S|/N)` (parsimoni) |
| Update feromon | global saja | global elitist **+ local update** (ACS, `τ ← (1−ξ)τ + ξ·τ₀`, ξ=0,1) |
| Heuristik | mutual information | mutual information (biner, `discrete_features=True`) |

### Dua keputusan teknis (divalidasi di `smoketest/`)
- **Pra-saring MI top-200** sebelum ACO. Tanpa ini, heuristik MI (`η^β`) mendominasi konstruksi
  sehingga koloni mengunci subset ber-MI tertinggi sejak iterasi-1 dan feromon tak pernah bekerja
  (**kurva konvergensi datar**). Dengan menyaring ke 200 fitur ber-MI tertinggi (MI relatif
  seimbang), **feromon jadi penentu utama** → ACO benar-benar mengeksplorasi & konvergen
  (AUC naik sambil |S| turun), subset tetap ringkas. Pola filter (MI) + wrapper (ACO) yang lazim.
- **CV seed ditetapkan** sepanjang satu run agar fitness antar-iterasi komparabel (kurva
  konvergensi bermakna, bukan noise fold).

### Config final (dari kalibrasi)
`prescreen_k=200, beta=0.5, w_size=0.05, xi=0.1, alpha=1, rho=0.5, q=1, tau0=1, w_auc=0.95,
n_ants=40, n_iter=50, patience=15, n_folds=5, seed=42`.

---

## 4. Kenapa sigmoid tidak dipakai

Kernel sigmoid **tidak positive-semidefinite** untuk sembarang parameter → matriks kernel
indefinit → problem SVM **non-konveks** → solusi tidak unik dan **tidak reproducible** (sensitif
ke solver/lingkungan; terbukti empiris di eksperimen lain: AUC berubah-ubah antar run). Karena
skripsi butuh hasil yang dapat diulang, dipakai **rbf, poly, linear** (ketiganya PSD →
deterministik).

---

## 5. Struktur folder

```
Fingerprinter (clean-rdkit)_new aco/
├─ engine/           # mesin independen: aco.py, features.py, evaluation.py, tuning.py
├─ smoketest/        # smoke test + kalibrasi (bukti perlunya pra-saring MI) + HTML
├─ notebooks/        # nb01..nb05 (+ HTML)
├─ data/processed/   # features/ (fingerprint, hash-verified) + split/ (train/test 70/30)
├─ results/          # csv + json (baseline, seleksi ACO, tuning, perbandingan, config)
├─ figures/          # png (konvergensi, ROC/PR, perbandingan)
├─ models/           # svm_<kernel>.joblib (tuned)
└─ RINGKASAN.md
```

Pipeline: nb01 split → nb02 baseline (default & tuned) → nb03 ACO (3 kernel) → nb04 tuning subset
ACO → nb05 evaluasi.

---

## 6. Hasil

### 6.1 Seleksi ACO (CV di data latih)

| kernel | n_fitur | AUC CV | iter jalan |
|---|---:|---:|---:|
| rbf | 57 | 0,810 | 37 (early stop) |
| poly | 59 | 0,704 | 38 |
| linear | 50 | 0,776 | 37 |

Dari 1022 bit, ACO menyisakan **50–59 fitur (~5%)**, dan kurva konvergensi **tidak datar**: AUC
best-so-far naik sementara ukuran subset mengecil (lihat `figures/nb03_konvergensi.png` & bukti
di `smoketest/`).

### 6.2 Evaluasi akhir di data uji (30%)

| metode | kernel | n_fitur | AUC uji | gap (train−test) | AUC-PR |
|---|---|---:|---:|---:|---:|
| baseline default | rbf | 1022 | 0,828 | 0,170 | 0,260 |
| baseline **tuned** | rbf | 1022 | **0,835** | 0,164 | 0,222 |
| ACO-tuned | rbf | **57** | 0,797 | 0,197 | 0,181 |
| baseline default | poly | 1022 | 0,736 | 0,262 | 0,287 |
| baseline **tuned** | poly | 1022 | **0,828** | 0,105 | 0,281 |
| ACO-tuned | poly | **59** | 0,770 | 0,078 | 0,148 |
| baseline default | linear | 1022 | 0,649 | 0,350 | 0,143 |
| baseline **tuned** | linear | 1022 | 0,777 | 0,206 | 0,215 |
| ACO-tuned | linear | **50** | **0,781** | **0,041** | 0,139 |

### 6.3 ACO vs baseline (perbandingan adil: tuned-vs-tuned)

| kernel | AUC ACO (fitur) | AUC baseline tuned (fitur) | Δ vs tuned | gap ACO vs tuned |
|---|---|---|---:|---|
| rbf | 0,797 (57) | 0,835 (1022) | **−0,038** | 0,197 vs 0,164 |
| poly | 0,770 (59) | 0,828 (1022) | **−0,058** | 0,078 vs 0,105 |
| linear | 0,781 (50) | 0,777 (1022) | **+0,004** | **0,041 vs 0,206** |

### 6.4 Bacaan hasil (jujur)

- **Perbandingan yang adil = tuned-vs-tuned.** Membandingkan ACO-tuned dengan baseline *default*
  itu menyesatkan: tuning menaikkan baseline poly (0,736→0,828) & linear (0,649→0,777) sangat
  jauh. Setelah baseline juga di-tune, gambarannya berubah.
- **Pada AUC puncak, ACO tidak mengungguli baseline penuh:** kalah di rbf (−0,038) & poly
  (−0,058), **imbang di linear (+0,004)**. Jadi seleksi fitur di sini **tidak** menaikkan AUC
  maksimum — fingerprint penuh yang di-tune sudah kuat.
- **Nilai nyata ACO = parsimoni + ketahanan overfit.**
  - **Reduksi fitur ~18–20×** (1022 → 50–59) di semua kernel.
  - **linear:** capai AUC setara baseline penuh (0,781 vs 0,777) hanya dengan **50 fitur** dan
    **overfitting jauh lebih rendah** (gap 0,041 vs 0,206) — ini kasus terbaik ACO.
  - **poly:** overfit turun (gap 0,078 vs 0,105) tapi AUC −0,058.
  - **rbf:** kasus terlemah — AUC turun dan gap sedikit lebih tinggi; rbf memang mudah menghafal
    fingerprint.
- **AUC-PR** (paling relevan utk imbalance 4,5%): baseline tuned unggul di semua kernel. Jadi
  untuk performa mentah → baseline penuh (rbf/poly tuned); untuk model **ringkas & interpretable
  & tahan-overfit** → ACO, khususnya **linear**.

**Kesimpulan:** mesin ACO (parsimoni + local update + variable-size, dengan pra-saring MI) bekerja
sebagaimana mestinya (konvergen, subset ringkas). Kontribusinya bukan menaikkan AUC puncak,
melainkan menghasilkan model **~20× lebih ramping** yang untuk kernel linear **menyamai** baseline
penuh dengan **overfitting jauh lebih kecil**. Untuk rbf/poly, model penuh yang di-tune masih
lebih akurat.

---

## 7. Catatan & langkah lanjutan

- Kernel yang dipakai semuanya PSD (rbf/poly/linear) → **deterministik**: mengulang run dengan
  seed & split yang sama menghasilkan angka identik. Untuk menilai *konsistensi* kernel yang
  sesungguhnya, perlu **repeated split / multi-seed** (beberapa split acak), lalu bandingkan
  rata-rata ± simpangan — bukan mengulang split yang sama.
- rbf masih overfit; opsi mitigasi: ruang tuning yang lebih ter-regularisasi (batasi `C`/`gamma`),
  tekanan parsimoni lebih kuat (`w_size` naik), atau pemilihan model dengan penalti gap.

---

## 8. Reproduktibilitas
- Windows, `.venv`, `n_jobs=-1`, `seed=42`, SVM `max_iter` default (-1). Semua kernel PSD →
  hasil deterministik. Setiap notebook punya HTML.

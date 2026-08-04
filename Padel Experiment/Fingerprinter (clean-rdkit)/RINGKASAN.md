# Fingerprinter (clean-rdkit) — Rencana Revisi (BELUM dieksekusi, lanjut di Windows)

> **Status folder ini:** isi lama (hasil ACO versi lama, AUC 0,839/0,84 di 153/307 fitur) sudah
> **diarsipkan penuh** ke `Padel Experiment/_arsip/Fingerprinter (clean-rdkit)_ACO-lama/` (copy
> identik, termasuk data/notebook/model/RINGKASAN lama — nol yang hilang). Folder LIVE ini akan
> **ditimpa/dibangun ulang** dengan pipeline revisi yang dijelaskan di bawah. Dokumen ini rencana
> kerja (brainstorming di sesi Mac, BELUM ada kode baru yang ditulis) — kalau dibuka di sesi baru
> (Windows), **konfirmasi dulu ke user (Azigha) apakah rencana ini masih berlaku** sebelum mulai
> nulis/edit apapun.

## 0. Kronologi singkat (biar nyambung dari awal)

1. Pak Isman (pembimbing yang review metodologi ACO) minta 2 hal ke `aco.py`: fitness sadar-jumlah-fitur + local pheromone update (detail lengkap ada di `kirim ke pak isman/HANDOFF_ACO_REVISI.md` di root project).
2. Mesin ACO baru itu diimplementasikan & diuji coba pertama kali di folder
   `Padel Experiment/Fingerprinter (clean-rdkit)_new aco/` — hasilnya sudah lengkap (nb01-nb05,
   `engine/aco.py` dst) dan **sudah diaudit** (kode dicek match klaim, hash data diverifikasi,
   smoke test pra-saring MI dibuktikan empiris, angka di RINGKASAN dicross-check ke CSV mentah —
   semua konsisten).
3. Hasil itu sudah dilaporkan ke bimbingan (Bu Angel), dan sudah masuk ke
   `RANGKUMAN/master_comparison.csv` (baris "PaDEL, clean-RDKit ACO-revisi", 3 baris per kernel
   rbf/poly/linear).
4. **Bu Angel kasih 3 arahan tambahan** (ini yang perlu dikerjakan di folder ini):
   - Coba **multi-seed** (biar tau seberapa stabil hasilnya, bukan cuma 1 kali run)
   - Boleh masukin **kernel sigmoid** juga sebagai pembanding (meski dikenal gak stabil — justru
     itu yang mau dibuktikan dengan data, bukan cuma diklaim teori)
   - **VT diperkecil lagi** supaya fitur setelah filter jadi **di bawah 400** (target: 200-an
     besar sampai 300-an besar — bukan angka pasti, rentang) (sekarang VT=0,01
     cuma buang 2 dari 1024 bit)
5. Diputuskan: **folder `Fingerprinter (clean-rdkit)` yang lama ditimpa** dengan pipeline penuh
   (dari standardisasi RDKit sampai evaluasi akhir, versi revisi) — biar dari luar keliatan
   "proper" dari awal (bukan cuma mulai dari fitur yang udah jadi kayak di `_new aco`). Data lama
   sudah aman di folder arsip (lihat catatan status di atas).

## 1. Sumber acuan yang harus dibaca dulu sebelum mulai kerja

- **`Padel Experiment/Fingerprinter (clean-rdkit)_new aco/`** — folder ini JADI ACUAN UTAMA.
  Mesin ACO revisi (`engine/aco.py`, `engine/tuning.py`, `engine/evaluation.py`,
  `engine/features.py`) sudah jadi, sudah teruji, sudah diaudit. **Jangan ditulis ulang dari nol
  lagi** — folder baru ini boleh REUSE/copy engine tsb, tinggal dimodifikasi buat 3 poin di §2.
- **`Padel Experiment/_arsip/Fingerprinter (clean-rdkit)_ACO-lama/`** — arsip lengkap versi lama
  (kalau butuh lihat detail hasil/config lama).
- **`kirim ke pak isman/HANDOFF_ACO_REVISI.md`** (root project) — latar belakang lengkap kenapa
  mesin ACO direvisi (permintaan Pak Isman), termasuk penjelasan matematis fitness & local update.
- **`RANGKUMAN/master_comparison.csv`** — rekap semua eksperimen, termasuk baris
  "clean-RDKit ACO-revisi" (hasil dari `_new aco`, jadi baseline pembanding buat revisi kali ini).

## 2. Tiga hal yang WAJIB dikerjakan (dari Bu Angel)

### 2.1 VT diperkecil ke di bawah 400 fitur (200-300an)

Sekarang `VarianceThreshold(0.01)` di `engine/features.py`/`variance_filter()` cuma buang 2 dari
1024 bit (hampir semua bit PaDEL informatif, beda dari Morgan FP). Target barunya **di bawah 400
fitur — rentang 200-an besar sampai 300-an besar** (bukan angka pasti 400, itu cuma batas atas).
Perlu **dikalibrasi dulu** (jangan tebak angka) — coba beberapa nilai threshold (0,02 / 0,05 / 0,08 /
dst), catat berapa fitur yang lolos di tiap nilai, pilih yang jatuh di rentang itu. Terapkan
threshold yang sama konsisten di semua notebook yang manggil `variance_filter`/`VarianceThreshold`
(baseline & ACO harus pakai VT yang sama, karena `vt_mask.npy` dipakai bareng oleh notebook hilir).

**Peringatan metodologi (dari diskusi sebelumnya, jangan diskip):** proyek ini PERNAH kena masalah
VT kelewat agresif — Eksperimen 1 (RDKit, VT=0,1) gagal parah (F1≈0,16) karena kebanyakan fitur
kepotong sebelum sempat dinilai. VT tinggi berisiko buang substruktur langka-tapi-diagnostik
(relevan karena kelas aktif cuma 4,54% — penanda toksisitas sering langka). Setelah VT baru
diterapkan di sini, **cek dulu baseline gak anjlok drastis** dibanding baseline VT lama (0,01)
sebagai sanity check — kalau anjlok tajam, itu sinyal VT baru kelewat agresif.

**PRINSIP FAIRNESS — WAJIB, tidak bisa dinegosiasikan:** VT threshold yang dipilih itu **SATU
angka yang sama, dipakai baseline DAN ACO tanpa kecuali**. Kalau nanti sanity check ternyata
anjlok parah, **JANGAN** "selamatkan" baseline dengan kasih dia VT yang lebih longgar sendiri
(beda dari yang dipakai ACO) — itu ngerusak fairness perbandingan, sama persis masalahnya kayak
isu Grid-Search-vs-Bayesian yang sudah dibahas & ditolak (lihat §2.4). Kalau sanity check anjlok,
urutan yang benar:
1. Cek dulu bukan bug (misal `vt_mask` salah pasang, atau baseline masih pakai hyperparameter
   default/tuned sisa dari ruang 1022 fitur, belum disesuaikan ke ruang fitur baru).
2. Kalau bukan bug, coba nilai threshold LAIN yang **masih di rentang yang disepakati**
   (200-300an, di bawah 400) — rentang itu ada ruang gerak, bukan 1 angka mati. Cari titik yang
   paling longgar (paling dekat ke batas atas ~300an) yang masih menghasilkan performa wajar.
3. Kalau BAHKAN opsi paling longgar dalam rentang itu tetap anjlok parah — itu **bukan alasan
   keluar dari rentang / kasih VT beda ke baseline**. Itu temuan yang harus dilaporkan JUJUR ke
   Bu Angel apa adanya ("sudah dicoba seluruh rentang yang diminta, opsi paling longgar pun tetap
   turun signifikan dibanding VT=0,01 lama — kemungkinan PaDEL fingerprint bawa sinyal penting
   bahkan di bit varians rendah, beda karakteristik dari Morgan FP"), bukan hasil yang "diakalin".

### 2.2 Tambah kernel sigmoid

Perlu disentuh di 3 tempat:
- `engine/aco.py` — fungsi `_make_evaluator()`: tambah cabang `if kernel=="sigmoid": return
  SVC(kernel="sigmoid", C=1.0, gamma="scale", coef0=0.0, class_weight="balanced")` (sigmoid butuh
  parameter `coef0` yang gak dipakai kernel lain).
- `engine/tuning.py` — `_search_space()`: tambah logika buat sigmoid (butuh `coef0` di ruang
  pencarian Optuna, mirip pola `degree` yang cuma ada buat poly).
- Semua notebook (`KERNELS = [...]`): tambah `"sigmoid"` ke daftar.

Karena sigmoid emang dikenal gak stabil (non-PSD, hasil bisa beda run ke run), **justru bagus
digabung sama multi-seed (§2.3)** — biar ketidakstabilannya kebukti dari sebaran hasil antar
seed (bukan cuma diklaim).

### 2.3 Multi-seed

Jalankan pipeline penuh (split → baseline → ACO → tuning → evaluasi) beberapa kali dengan seed
beda-beda, lalu agregasi.

**Format output yang disarankan — 2 level:**

1. **Mentah** (`results/multiseed_raw.csv`) — 1 baris per (seed × kernel × metode):
   ```
   seed, kernel, metode, n_fitur, auc_train, auc_test, gap, auc_pr, f1, f1_tuned
   ```
2. **Ringkasan** (`results/multiseed_summary.csv`) — hasil `groupby(["kernel","metode"])` dari
   tabel di atas, kolom `_mean` dan `_std` buat tiap metrik. Ini yang dipakai buat narasi laporan
   ("AUC rbf = 0,804 ± 0,012").

**Visualisasi baru yang disarankan:**
- Box plot / strip plot AUC per kernel (4 kernel x 1 kotak, titik-titik individual di atasnya) —
  buat MEMBUKTIKAN ketidakstabilan sigmoid secara visual (kotak lebar/berantakan vs rbf/poly/
  linear yang rapat).
- Bar chart AUC per kernel×metode + error bar (±1 std) — versi upgrade dari
  `nb05_perbandingan.png` yang sudah ada di `_new aco`.
- (opsional) Box plot jumlah fitur per kernel — ACO variable-size, ukuran subset bisa beda tiap
  seed, worth divisualisasikan konsistensinya juga.

**SUDAH DIPUTUSKAN (final, jangan didebat ulang):**
- **Baseline (default & tuned) IKUT di-multi-seed juga**, bukan cuma ACO — supaya perbandingan
  tetap konsisten/apple-to-apple (kalau cuma ACO yang di-multi-seed sementara baseline cuma 1 run,
  itu gak adil).

**Masih perlu diputuskan bareng user sebelum implementasi:**
- Berapa jumlah seed? (usulan sesi Mac: 5 — cukup buat lihat pola, gak terlalu mahal secara waktu)
- Nilai seed spesifik (misal daftar tetap `[42,43,44,45,46]` biar tetap reproducible, bukan
  benar-benar random tiap dijalankan ulang)

### 2.4 Metode tuning — TETAP Bayesian Optuna di baseline DAN ACO-subset (final)

Sempat muncul pertimbangan (dari bimbingan Bu Angel): pakai Grid Search buat baseline-tuned
(bukan Bayesian Optuna), karena Optuna kita ternyata sangat kuat ("bisa saingan transformer") dan
dikhawatirkan baseline yang terlalu kuat "membunuh" narasi kontribusi ACO. **Ini SUDAH DIPUTUSKAN
DITOLAK** — baseline & ACO-subset tetap sama-sama pakai Bayesian Optuna (`tune_svm()`, 60 trial),
budget tuning identik.

**Alasan:** kalau baseline pakai metode tuning yang lebih lemah (Grid Search) sementara ACO-subset
pakai yang lebih kuat (Bayesian), itu ngerusak validitas perbandingan "tuned-vs-tuned" yang jadi
prinsip inti eksperimen ini sejak awal — kalau ACO menang nanti, gak bisa dibedain itu karena
seleksi fiturnya bagus atau cuma karena metode tuning-nya beda kekuatan. Sama prinsipnya kayak
kenapa VT harus sama antara baseline & ACO (§2.1).

Kalau baseline-tuned (Bayesian) ternyata hasilnya sangat kuat, itu **temuan jujur** yang tetap
dilaporkan lengkap di skripsi — cara mengelola narasinya ada di tahap PENULISAN (framing ke arah
parsimoni/ketahanan-overfitting ACO, bukan cuma AUC mentah), bukan dengan melemahkan metodologi
eksperimennya.

## 3. Urutan pengerjaan yang disarankan (biar gak numpuk confounding)

1. **Kalibrasi VT dulu** (§2.1) — murah & cepat, hasilnya jadi prasyarat langkah berikutnya.
2. **Tambah sigmoid ke engine** (§2.2) — independen, bisa dikerjakan sebelum/sesudah #1.
3. **WAJIB: ulang smoke-test kalibrasi ACO** (`prescreen_k`/`beta`/`w_size` — persis pola di
   `_new aco/smoketest/smoke_kalibrasi.ipynb`) di ruang fitur BARU (200-300an, bukan 1022). Config lama
   dikalibrasi buat 1022 fitur, BELUM TENTU masih pas di ruang yang lebih kecil — jangan asumsikan
   otomatis benar, harus dibuktikan ulang empiris (lihat kurva konvergensi gak datar, dst — sama
   metodologi pembuktian yang dipakai sebelumnya).
4. **Uji pipeline 1 seed dulu** (dengan VT baru + sigmoid + config ACO yang sudah divalidasi
   ulang) — pastikan hasilnya masuk akal sebelum diperbanyak jadi multi-seed. Ini titik cek: apa
   baseline gak anjlok drastis (lihat peringatan §2.1), apa ACO masih konvergen wajar di 4 kernel.
5. **Bungkus jadi multi-seed** (§2.3) — paling akhir, setelah versi 1-seed terbukti jalan benar.
6. **Susun struktur folder final** — gabungkan `01_preprocessing`/`02_assemble` (standardisasi
   RDKit + PaDEL, TIDAK PERLU diulang/dijalankan ulang — file & hasilnya sudah ada, cukup
   dipertahankan apa adanya dari folder yang sekarang jadi arsip, ATAU dijalankan ulang kalau mau
   dibuktikan determinismenya — opsional, didiskusikan dulu ke user) + pipeline revisi (split →
   baseline → ACO baru → tuning → evaluasi, dari `_new aco` yang sudah dimodifikasi sesuai §2).

## 4. Estimasi waktu — PENTING buat perencanaan

Baseline: ACO 3 kernel (rbf/poly/linear) di `_new aco` = ~36 menit total (data asli:
rbf 732 detik, poly 482 detik, linear 946 detik — dari `results/aco_selection.csv`).

Dengan sigmoid (jadi 4 kernel) DAN multi-seed (misal 5 seed): estimasi kasar
**36 menit × (4/3) × 5 ≈ 4 jam** cuma buat tahap ACO (belum termasuk tuning Optuna 60 trial ×
4 kernel × 5 seed, yang juga menambah waktu signifikan). **Ini beneran perlu direncanakan** —
kemungkinan besar dijalankan di Windows (bukan Mac, sesuai kebiasaan project ini untuk komputasi
berat — lihat `HANDOFF.md` root), dan mungkin perlu dibiarkan jalan lama/semalaman.

Catatan: VT baru (200-300an fitur, turun dari 1022) kemungkinan bikin tiap evaluasi SVM sedikit lebih
cepat (dimensi lebih kecil), jadi estimasi di atas kemungkinan agak pesimis (real-nya bisa lebih
cepat) — tapi tetap harus dianggap perhitungan jam, bukan menit.

## 5. Checklist ringkas

- [ ] Kalibrasi VT → temukan threshold utk fitur di bawah 400 (rentang 200-300an), **threshold
      SAMA buat baseline & ACO, jangan dibedain** (lihat prinsip fairness §2.1)
- [ ] Sanity check: baseline VT baru gak anjlok drastis vs VT lama (0,01) — kalau anjlok, ikuti
      prosedur di §2.1 (cek bug → coba titik lain dalam rentang → kalau tetap anjlok, laporkan
      jujur ke Bu Angel, JANGAN kasih baseline VT beda)
- [ ] Tuning baseline & ACO-subset TETAP Bayesian Optuna keduanya (final, lihat §2.4 — Grid Search
      buat baseline sudah ditolak)
- [ ] Tambah sigmoid: `engine/aco.py` (`_make_evaluator`), `engine/tuning.py` (`_search_space`),
      semua `KERNELS = [...]` di notebook
- [ ] Ulang smoke-test kalibrasi ACO di ruang fitur baru (jangan reuse config lama mentah-mentah)
- [ ] Uji 1 seed penuh, cek hasil masuk akal
- [ ] Putuskan bareng user: jumlah seed & daftar nilai seed spesifik (baseline ikut multi-seed
      sudah final — lihat §2.3)
- [ ] Implementasi loop multi-seed (ACO **dan** baseline) + agregasi (`multiseed_raw.csv`,
      `multiseed_summary.csv`)
- [ ] Bikin 2-3 visualisasi baru (box plot AUC, bar+error bar, opsional box plot n_fitur)
- [ ] Susun struktur folder final (gabung preprocessing lama + pipeline revisi baru)
- [ ] Tulis ulang `RINGKASAN.md` folder ini dengan narasi hasil final (ganti dokumen rencana ini)
- [ ] Update `RANGKUMAN/master_comparison.csv` dengan hasil final (jangan lupa, ini rutin dilakukan
      di project ini setelah tiap eksperimen kelar)

## 6. Catatan gaya kerja (biar kolaborasi lancar, sama seperti dokumen handoff sebelumnya)

- User (Azigha) suka brainstorm/breakdown dulu sebelum eksekusi — kalau belum eksplisit bilang
  "oke jalankan/edit", jangan langsung nulis kode.
- Suka verifikasi konkret (jalankan, tunjukkan bukti/output nyata) — bukan klaim "sudah beres"
  tanpa bukti.
- Komentar kode: minimalis, cuma yang jelasin WHY non-obvious.
- Sebelum operasi yang berisiko (timpa folder, hapus, dst), archive/backup dulu — ini sudah jadi
  kebiasaan yang dipegang ketat di sesi-sesi sebelumnya.

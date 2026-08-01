# Handoff — Revisi Mesin ACO Berdasarkan Feedback Pak Isman (menuju Experiment 7)

> **Catatan penempatan file:** dokumen ini sengaja ditaruh di folder `kirim ke pak isman/`
> supaya gampang dibuka lagi, TAPI isinya bukan untuk dikirim ke Pak Isman — ini catatan
> kerja internal (dibaca lewat Claude Code di laptop Windows) buat lanjutin diskusi yang
> sudah terjadi di sesi Mac. `aco.py` di folder yang sama itu file terpisah, itu yang
> beneran dikirim ke pembimbing.

## 0. Cara pakai dokumen ini

Dokumen ini rangkuman lengkap dari sesi diskusi (brainstorming, BELUM ada kode yang
diubah) soal revisi algoritma ACO menanggapi feedback pembimbing. Kalau kamu (AI) baca
ini di sesi baru: **jangan langsung eksekusi/nulis kode**. Ini masih tahap breakdown/
rencana yang disepakati user (Azigha) di sesi sebelumnya — konfirmasi dulu ke user apakah
masih relevan/mau lanjut sebelum mulai nulis apapun, terutama kalau ada jeda waktu cukup
lama sejak dokumen ini dibuat.

## 1. Konteks & kronologi (kenapa dokumen ini ada)

1. Pak Isman (pembimbing/penguji yang mereview metodologi ACO) awalnya menyarankan pakai
   library `niapy` untuk implementasi ACO.
2. Dicek — `niapy` ternyata **tidak punya ACO** (adanya PSO, GA, Grey Wolf, dll). Sudah
   dieksplorasi juga alternatif lain (scikit-opt, zoofs/EvoloPy-FS, gcosma/ACO-FS,
   L-ashwin/Advanced-ACO, MEALPY) — semua punya kelemahan untuk kasus ini (bukan ACO
   beneran, metodologi beda dari yang dipakai project ini, atau cuma notebook riset).
3. Pak Isman mengakui salah ("maaf saya lupa kalau di niapy gak ada ACO") dan mengizinkan
   bikin kode ACO sendiri, dibantu AI.
4. Kode `aco.py` (diambil dari arsip **experiment 6-v1**, representasi RDKit hybrid —
   eksperimen terbaik dengan AUC-ROC 0,866, menang semua baseline) dirapikan komentarnya
   (dihapus semua referensi ke "proposal"/istilah internal, dokumentasi disederhanakan
   berkali-kali sampai ringkas) lalu dikirim ke Pak Isman lewat WhatsApp.
5. Sebelum dikirim, dilakukan **audit menyeluruh** ke semua 12 `aco.py` di seluruh
   eksperimen (8 RDKit + 4 PaDEL) untuk pastikan file yang dikirim representatif —
   hasilnya: mesin ACO (rumus, evaporasi, deposit elitist, evaluator SVM RBF, fitness
   ROC-AUC) **identik secara logic** di semua eksperimen kecuali `dirty v2` (PaDEL, yang
   sengaja beda: pakai `GroupKFold` + `max_iter=10000` untuk cegah kebocoran data —
   terdokumentasi, disengaja).
6. Pak Isman membalas dengan 2 feedback konkret (lihat §2) setelah bilang "Ok, nanti
   saya cek".

## 2. Feedback Pak Isman (dari screenshot WhatsApp, dirangkum)

> "Harap fitness function mempertimbangkan juga jumlah fitur"
>
> Contoh rumus yang dia kasih:
> `fitness = 0,95 × accuracy + 0,05 × (1 − |S| / N)`
> (`|S|` = jumlah fitur di subset, `N` = total fitur)
>
> "Pastikan dilakukan local pheromone update"

**Klarifikasi penting dari user (Azigha):** rumus di atas itu **cuma contoh**, bukan
harga mati. Syarat sebenarnya cuma dua: (1) fitness harus mempertimbangkan jumlah fitur,
(2) local pheromone update harus ada. Bobot/metrik persis di dalam rumus bebas ditentukan
sendiri asal dua syarat itu terpenuhi.

## 3. Kenapa dua hal ini nyata masalahnya (bukan formalitas)

### 3.1 Fitness function

Fitness sekarang (`_evaluate_subset` di `aco.py`) **cuma** `return float(scores.mean())`
dari ROC-AUC cross-validation — murni performa, nol pertimbangan jumlah fitur. Subset 50
fitur dan subset 500 fitur dengan AUC sama akan dianggap SAMA BAGUSNYA, padahal untuk
riset seleksi fitur harusnya subset yang lebih kecil dengan performa setara harus dianggap
lebih baik (parsimoni).

**Temuan kunci (WAJIB dipahami sebelum implementasi):** di arsitektur SEKARANG, jumlah
fitur per semut itu **konstan** dalam satu run — `subset_size` dihitung sekali di awal
dari `subset_frac * n_features`, dan SEMUA semut di SEMUA iterasi wajib pilih persis
sejumlah itu. Kalau suku `(1 − |S|/N)` ditempel begitu saja ke fitness tanpa mengubah
apapun lagi, nilainya akan **sama untuk semua semut** dalam run itu — jadi cuma jadi
konstanta yang gak mengubah urutan/ranking semut mana yang menang. **Efeknya nol
terhadap subset mana yang akhirnya dipilih ACO.**

Supaya fitness ini beneran berfungsi, arsitektur pemilihan fitur harus diubah dari
"pilih tepat k fitur" (fixed-size) menjadi **"tiap fitur diputuskan sendiri-sendiri,
ikut atau tidak"** (variable-size / binary inclusion per fitur — pendekatan klasik di
literatur ACO untuk feature selection). Baru dengan itu, subset semut bisa punya ukuran
beda-beda, dan fitness beneran bisa membedakan "subset kecil dengan performa hampir setara
menang lawan subset besar dengan performa sedikit lebih tinggi".

**Soal metrik performa di rumus (accuracy vs AUC):** JANGAN pakai accuracy literal
seperti di contoh Pak Isman. Dataset ini (Tox21 NR-aromatase) **imbalanced parah — cuma
~4,54% senyawa aktif/toksik**. Classifier bodoh yang selalu nebak "tidak toksik" tanpa
mikir sama sekali sudah dapat accuracy **95,46%** — lebih tinggi dari AUC terbaik project
ini (0,86-an)! Ini persis alasan kenapa AUC dipilih sejak awal (dokumentasi desain lama).
**Ganti "accuracy" di rumus Pak Isman dengan AUC** — user sudah setuju ini oke karena
rumus itu memang cuma contoh, bukan harga mati.

Rumus yang disepakati (starting point, BUKAN final — bobotnya perlu dikalibrasi lewat
smoke test):
```
fitness = w_auc × AUC + w_size × (1 − |S| / N)
```
mulai dari `w_auc = 0.95, w_size = 0.05` (atau `0.9/0.1`), lalu divalidasi apakah perilaku
ACO masuk akal (lihat §9).

**Konteks literatur (biar gak dikira permintaan aneh):** fitness gabungan seperti ini
(`α × performa + β × (1 − ukuran_subset)`, α besar/β kecil) itu justru **pendekatan
standar** di literatur wrapper feature selection berbasis metaheuristik (ACO, GA, PSO,
GWO, dll) — bukan cuma di ACO. Fitness murni-performa yang dipakai project ini sekarang
justru yang kurang lazim untuk kelas algoritma ini.

### 3.2 Local pheromone update

Update feromon sekarang (`fit()`, di akhir tiap iterasi) cuma 2 baris:
```python
tau *= (1.0 - self.rho)          # evaporasi global
tau[iter_best_subset] += self.Q  # deposit oleh semut terbaik iterasi (elitist)
```
Ini murni **global update** (gaya Ant System/elitist) — baru terjadi SETELAH semua semut
di satu iterasi selesai jalan. Selama satu iterasi berlangsung, `tau` dibekukan (gak
berubah), jadi ke-40 semut di iterasi itu semua narik keputusan dari peta feromon yang
IDENTIK — bukan karena saling "mengikuti", tapi karena semua menarik dari kantong probabilitas
yang sama, sehingga cenderung menghasilkan kandidat subset yang mirip-mirip satu sama lain
kalau peta feromonnya sudah agak "runcing" dari iterasi-iterasi sebelumnya.

Yang diminta Pak Isman adalah **local update** (ciri khas Ant Colony System/ACS): begitu
SATU semut memilih/memutuskan SATU fitur, feromon fitur itu langsung didekay SAAT ITU JUGA
(sebelum semut berikutnya jalan):
```
tau[i] = (1 - xi) * tau[i] + xi * tau0
```
`xi` = parameter baru (koefisien local decay, biasanya kecil, umum ~0,1 di literatur ACS —
beda dari `rho` yang global). Efeknya: semut berikutnya dalam iterasi yang SAMA melihat
peta yang sudah sedikit berubah, terdorong coba kombinasi lain — hasil akhirnya, tiap
iterasi menghasilkan kandidat subset yang lebih variatif buat dievaluasi, bukan 40
kandidat yang hampir identik.

**Konsekuensi arsitektur:** karena semut berikutnya harus melihat state feromon yang sudah
diubah semut sebelumnya, konstruksi semut **tidak bisa lagi diparalelkan** dalam satu
iterasi (harus sekuensial, satu-satu). Ini gak masalah dari sisi waktu — evaluasi fitness
(bagian mahal, lewat SVM+CV) tetap bisa paralel seperti sekarang, cuma bagian "milih fitur"
doang yang jadi berurutan, dan itu murah secara komputasi.

## 4. Keputusan yang SUDAH disepakati (locked in — jangan didebat ulang tanpa alasan baru)

1. **12 eksperimen lama (8 RDKit + 4 PaDEL) TIDAK diubah/diulang.** Revisi ini cuma
   berlaku untuk eksperimen baru ke depan.
2. **Fitness pakai AUC**, bukan accuracy literal (lihat §3.1 — risiko imbalance).
3. **Subset construction diubah ke variable-size** (binary inclusion per fitur), supaya
   penalti jumlah fitur di fitness beneran berfungsi. Ini konsekuensi tak terhindarkan
   dari syarat #1 Pak Isman — bukan pilihan gaya, tapi keharusan teknis.
4. **Local pheromone update ditambahkan** (ACS-style, lihat §3.2).
5. **Kode ditulis ULANG DARI NOL** — bukan hasil copy-paste dari `aco.py` E6-v1 atau
   manapun. User eksplisit minta ini ditulis seperti mengerjakan project baru.
6. **Eksperimen berikutnya (sebut "Experiment 7")** menjalankan mesin ACO baru ini di
   **data yang sama seperti E6-v1** (RDKit hybrid: Morgan FP + descriptors, VT 0,01,
   N=710 fitur sebelum seleksi) — supaya hasil masih bisa dibandingkan ke AUC 0,866
   sebagai acuan historis.
7. **Dua kondisi split dijalankan DALAM Experiment 7 yang sama**: split seperti E6-v1
   (proporsi lama) vs split 70/30 (permintaan terpisah dari Pak Isman) — ini aman
   digabung karena split cuma parameter partisi data, gak berinteraksi langsung dengan
   perubahan mesin ACO, jadi masih bisa dibedah efeknya secara terpisah.
8. **Struktur folder Experiment 7 mengikuti pola `Padel Experiment/`**: `notebooks/`,
   `engine/` (isi `aco.py` + modul lain), `data/`, `results/`, `figures/`, `models/`,
   plus `README.md` + `RINGKASAN.md` — jauh lebih rapi dibanding folder E6-v1 lama yang
   flat (18 file satu folder).

## 5. Yang DITUNDA (bukan bagian scope Experiment 7)

### 5.1 ACO per kernel (rbf/poly/linear/sigmoid) — jadi "Experiment 8" terpisah

Ide user: jalankan ACO 4 kali dengan evaluator kernel berbeda-beda (bukan cuma RBF),
biar bisa dibandingkan. Sengaja DITUNDA dan dipisah dari Experiment 7 karena:

1. **Membalik keputusan desain yang sudah terdokumentasi sejak awal**: RBF sengaja
   dipilih sebagai evaluator ACO karena "netral, tidak membiaskan subset ke arah
   pemisahan linear" — supaya fitur yang dipilih ACO gak bias ke kernel tertentu, baru
   di tahap tuning akhir (Bayesian/Grid Search) dieksplorasi kernel mana yang terbaik.
   Menjalankan ACO per-kernel itu pertanyaan riset baru yang legitimate, tapi bukan
   sekadar tambahan kecil — ini pertanyaan yang berbeda dari "apakah fitness/local
   update ACO sudah benar".
2. **Risiko confound**: kalau digabung ke Experiment 7 (yang sudah punya 2 variabel:
   mesin ACO baru + split ratio), nambah variabel kernel bikin hasil gak bisa
   diatribusi — kalau angkanya beda dari E6-v1, gak akan jelas itu gara-gara fitness
   baru? local update? split baru? atau kernel evaluator baru?
3. **Compute cost besar**: 4 kernel × kemungkinan beberapa skenario VT/split bisa jadi
   belasan run ACO penuh, masing-masing berjam-jam.
4. Catatan tambahan dari user: kernel **sigmoid** sudah diketahui gak stabil/kadang
   jelek (dikonfirmasi Pak Isman sendiri) — ini juga selaras dengan temuan project
   sendiri: baseline `clean-PaDEL` yang pakai sigmoid ternyata gak deterministik/tidak
   reproducible (lihat §5.2), beda dari semua eksperimen lain yang konsisten rbf.

### 5.2 Kalau nanti penasaran coba track PaDEL — pakai `clean-rdkit`, BUKAN `clean-PaDEL`

RDKit tetap prioritas utama. Tapi kalau sewaktu-waktu user penasaran coba eksperimen
PaDEL, rekomendasinya adalah folder **`Padel Experiment/Fingerprinter (clean-rdkit)/`**,
bukan `Fingerprinter (clean)/`. Alasan (dari `RINGKASAN.md` masing-masing):

| | clean-PaDEL | clean-rdkit |
|---|---|---|
| Standardisasi/dedup molekul | Tool PaDEL bawaan | RDKit (canonical SMILES) |
| Jumlah molekul | 5.318 | 5.570 (**identik E6-v1**) |
| Kernel baseline-tuned | **sigmoid** (gak stabil) | rbf (deterministik) |
| Bisa dibanding apple-to-apple ke E6-v1? | Tidak (himpunan molekul beda) | **Ya** |
| ACO vs baseline | ACO menang (0,819 vs 0,817) | ACO kalah (0,840 vs 0,860), tapi hemat fitur 70-85% |

`clean-rdkit` lebih robust: deterministik penuh (semua rbf, gak kena masalah sigmoid
yang sama yang bikin `dirty v1` awalnya harus dibetulkan ke `dirty v2`), dan himpunan
molekulnya identik E6-v1 sehingga perbandingan benar-benar terkontrol. `clean-PaDEL`
kelihatan hasilnya lebih "flattering" (ACO menang) tapi itu dibangun di atas kernel yang
gak reliable.

## 6. Breakdown teknis: bagian `aco.py` yang berubah vs tetap

Referensi: file `aco.py` di folder ini (`kirim ke pak isman/aco.py`) — itu kondisi
SEKARANG (versi lama, dari E6-v1), belum direvisi. Ini bukan file yang diedit, ini
cuma acuan buat lihat apa yang berubah.

| Bagian | Nasib | Kenapa |
|---|---|---|
| `_default_evaluator()` (SVM RBF setup) | **Tetap sama** | Evaluator SVM-nya tidak berubah |
| Representasi feromon (`tau`, 1 array per fitur) | **Berubah total** | Butuh 2 nilai per fitur (feromon "pilih" & "tidak pilih") karena tiap fitur sekarang punya keputusan sendiri-sendiri, bukan rebutan slot ke-k |
| `_construct_subset()` (cara semut memilih fitur) | **Ditulis ulang total** | Dari "ambil k fitur tanpa pengembalian" menjadi "tiap fitur, lempar undian ikut/tidak berdasar feromon fitur itu". Local pheromone update juga masuk di sini (update feromon tiap kali satu keputusan diambil) |
| `_evaluate_subset()` (fitness) | **Dimodifikasi** | Dari `return AUC` doang menjadi hitung AUC dulu → gabung dengan penalti jumlah fitur → `return fitness_gabungan` (AUC mentah tetap disimpan buat pelaporan) |
| `fit()` (loop utama) | **Berubah signifikan** | Semut dibangun sekuensial (bukan parallel list-comprehension) karena local update butuh state feromon live; update global di akhir iterasi perlu handle 2 track feromon; perlu safeguard kalau ada semut yang "kebetulan" gak pilih fitur sama sekali (minimum 1 fitur / re-sample); `subset_size` tetap dihitung tapi sebagai HASIL (bukan target ditentukan di depan), beda-beda tiap semut |
| `__init__` (parameter) | **Berubah** | `subset_size`/`subset_frac` sudah gak relevan sebagai target tetap; tambah bobot fitness (`w_auc`, `w_size`) + parameter local decay baru `xi` |

Ringkasnya: dari 6 bagian utama, cuma 1 (`_default_evaluator`) yang tidak disentuh.
Ini rombakan mesin baru, bukan patch kecil.

## 7. Ilustrasi numerik (kenapa fitness gabungan penting)

Pakai angka nyata dari E6-v1: total fitur sebelum seleksi N=710. Misal ACO (versi
variable-size) menemukan dua kandidat di suatu iterasi:

- **Subset A**: 50 fitur, AUC = 0,835
- **Subset B**: 500 fitur, AUC = 0,840

**Fitness lama (AUC doang):** B menang mutlak (0,840 > 0,835) — walau makai fitur 10x
lebih banyak cuma demi tambahan 0,005 AUC yang bisa jadi noise CV, bukan sinyal beneran.

**Fitness gabungan** (`0,95×AUC + 0,05×(1−|S|/N)`):
- A: `0,95×0,835 + 0,05×(1−50/710)` = `0,7933 + 0,0466` = **0,8398**
- B: `0,95×0,840 + 0,05×(1−500/710)` = `0,7980 + 0,0148` = **0,8128**

Sekarang **A menang** — subset kecil dengan akurasi hampir setara dianggap lebih baik
daripada subset besar dengan akurasi tipis lebih tinggi. Ini inti dari apa yang diminta
Pak Isman.

## 8. Breakdown langkah kerja Experiment 7 (urutan yang disepakati)

1. **Tulis ulang `aco.py` dari nol** (variable-size construction + local pheromone
   update + fitness gabungan AUC+ukuran) — file baru, bukan turunan E6-v1.
2. **Smoke test kecil** (data dummy, bukan data asli dulu) — pastikan:
   - Tidak infinite loop / error numerik
   - Subset yang dihasilkan masuk akal (gak collapse ke 0 fitur atau ambil semua fitur)
   - Kalibrasi awal bobot fitness (`w_auc`/`w_size`) dan `xi` menghasilkan perilaku wajar
3. **Setup folder baru** untuk Experiment 7, struktur ala `Padel Experiment/` (lihat §4
   poin 8).
4. **Tulis ulang notebook dari nol**: `01_preprocessing` → `02_baseline` →
   `03_feature_selection_aco` (pakai mesin baru) → `04_hyperparameter_tuning` →
   `05_evaluation`. Pakai data RDKit hybrid yang sama seperti E6-v1.
5. **Jalankan 2 kondisi split** dalam eksperimen ini: split seperti E6-v1, dan 70/30.
6. **Full run** (ACO mahal, bisa berjam-jam — sebaiknya di Windows/laptop lebih kuat,
   ikuti catatan lingkungan yang sudah ada di `HANDOFF.md` utama project: pakai
   `.venv` + `ipykernel`, `nbconvert` untuk run headless, `random_state=42` semua).
7. **Bandingkan ke E6-v1** (AUC 0,866, 213 fitur) sebagai acuan historis.
8. **Tulis `RINGKASAN.md`** (format self-contained seperti eksperimen lain: pipeline +
   hasil + temuan + limitasi).

## 9. Pertanyaan terbuka — masih perlu diputuskan SAAT implementasi (belum final)

- **Bobot fitness pasti** (`w_auc`/`w_size`) — mulai dari 0,95/0,05, tapi perlu dicek
  lewat smoke test apakah perilakunya wajar; kalau `w_size` kekecilan efeknya nyaris
  gak kerasa, kalau kegedean bisa korbanin akurasi berlebihan.
- **Nilai `xi`** (local decay) — literatur ACS umum ~0,1, perlu divalidasi untuk kasus
  ini.
- **Safeguard subset kosong** — strategi persis kalau ada semut yang gak pilih fitur
  sama sekali (paksa minimum 1, atau re-sample undian).
- **Representasi 2 track feromon** — array terpisah (`tau_select`, `tau_reject`) atau
  bentuk lain, tinggal soal implementasi.

**Sudah TERJAWAB (dulu jadi pertanyaan terbuka, sekarang gak perlu didebat lagi):**
Sempat muncul dugaan "`n_iterations=100` mungkin kurang karena ruang pencarian
variable-size (2^N) jauh lebih besar dari fixed-size". **Dugaan ini sudah dikoreksi,
JANGAN dipakai sebagai alasan menaikkan iterasi:** (1) fixed-size pun ruang pencarian-nya
sudah astronomis besar (C(710,213)) dan tetap konvergen baik di ≤100 iterasi secara
historis (beberapa run malah early-stop di bawah 100); ACO gak kerja dengan menjelajahi
semua kemungkinan, tapi lewat penguatan probabilistik — ukuran ruang pencarian mentah
bukan indikator langsung kebutuhan iterasi. (2) Paper acuan proposal sendiri (Dan et al.
2025, BACO — lihat §10) cuma pakai **R=10 iterasi** dan mengklaim itu sudah cukup buat
konvergen. Jadi `n_iterations=100` kemungkinan besar **lebih dari cukup**, gak perlu
dinaikkan tanpa bukti empiris dari smoke test yang menunjukkan sebaliknya. Risiko nyata
yang perlu diawasi bukan "kurang iterasi", tapi **konvergen ke titik ekstrem yang gak
masuk akal** (subset collapse ke hampir-semua-fitur atau hampir-kosong-fitur) — itu
soal kalibrasi bobot fitness (`w_auc`/`w_size`), bukan soal jumlah iterasi.

## 10. Referensi state proyek yang relevan

- `RANGKUMAN/master_comparison.md` — rekap semua 12 eksperimen (RDKit Tabel 1, PaDEL
  Tabel 2) dengan angka AUC/baseline/fitur lengkap. E6-v1 adalah headline result
  (AUC 0,866, menang semua baseline).
- `HANDOFF.md` (root) — catatan arahan pembimbing utama (Bu Angel) & keputusan desain
  historis project secara keseluruhan, termasuk catatan lingkungan run (Windows vs Mac).
- `kirim ke pak isman/aco.py` — kode ACO versi LAMA (dari E6-v1) yang sudah dikirim ke
  Pak Isman, jadi acuan "apa yang berubah" di §6.
- Memory (`e6-v1-audit-findings`, kalau masih ada) — beberapa temuan audit E6-v1 lama
  yang belum ditindaklanjuti (subset ACO E6-v1 kemungkinan hilang, dll) — tidak
  berkaitan langsung dengan Experiment 7, tapi relevan kalau ada yang mau reproduksi
  ulang E6-v1 untuk verifikasi angka 0,866.
- **Dan, Ruan, Zhu, Yu (2025)** — "Predicting the Toxicity of Drug Molecules with
  Selecting Effective Descriptors Using a Binary Ant Colony Optimization (BACO) Feature
  Selection Approach", *Molecules* 30(7):1548, DOI 10.3390/molecules30071548. Ini paper
  "Dan et al. 2025" yang dikutip di proposal (benchmark AUC 0,6856 di NR-Aromatase, sudah
  dilewati sejak E2). Detail parameter BACO mereka (dicek langsung dari full text lewat
  web search, bukan dari memori/tebakan):
  - **R (iterasi) = 10, S (jumlah semut) = 50** — jauh lebih sedikit dari `n_iterations=100`
    kita, dan mereka klaim ini "*guaranteed to converge*". Jadi 100 iterasi kita kemungkinan
    besar lebih dari cukup (lihat §9).
  - `ρ` (evaporasi) = 0,2. `α`/`β`/`γ` mereka = **bobot 3 metrik fitness** (F-measure,
    G-mean, MCC, masing-masing 1/3) — **BUKAN** konsep yang sama dengan `alpha`/`beta` di
    kode kita (eksponen feromon/heuristik) — jangan ketuker kalau baca ulang paper ini.
  - Fitness mereka = `(1/3)×F-measure + (1/3)×G-mean + (1/3)×MCC`, TANPA penalti jumlah
    fitur sama sekali. Artinya permintaan Pak Isman soal fitness sadar-ukuran itu
    penyempurnaan di ATAS paper acuan ini, bukan sekadar mengikuti apa yang sudah mereka
    lakukan.
  - Hasil mereka di NR-Aromatase: AUC 0,6856 dengan cuma **20 fitur** terpilih.

## 11. Catatan gaya kerja (biar kolaborasi lancar)

- User (Azigha) suka **brainstorm dulu sebelum eksekusi** — kalau diskusi belum
  eksplisit bilang "oke, jalankan/edit", jangan langsung nulis kode.
- Suka verifikasi konkret (bukan klaim doang) — kalau ada perubahan kode, tunjukkan
  bukti (smoke test jalan, angka masuk akal, dsb), bukan cuma bilang "sudah beres".
- Komentar kode: minimalis, cuma yang jelasin WHY yang non-obvious (bukan WHAT yang
  sudah jelas dari kode/nama variabel) — sudah beberapa kali diminta pangkas komentar
  yang cuma mengulang apa yang kelihatan dari kode.
- Prefer dijelaskan dengan angka/contoh konkret dibanding penjelasan abstrak/teoretis
  doang.

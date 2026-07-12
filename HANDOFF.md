# HANDOFF — Usulan Perbaikan (Solusi)

Berisi **hanya usulan perbaikan**. Konteks lengkap & hasil ada di **`progress.md`**;
arsip hasil tiap eksperimen ada di **`experiment trial/`**. Baca itu dulu.

**Posisi saat ini (setelah Eksperimen 2):**
- ACO-SVM sudah **kompetitif dengan literatur** (AUC uji 0,73–0,78 vs Dan et al. 0,686).
- Tapi **masih < baseline** pada AUC uji (ΔAUC −0,05..−0,10) di 4 skenario.
- **Namun ACO-SVM lebih tahan overfitting** (gap train-uji ~0,10 vs baseline ~0,16–0,20).
- Pembimbing memberi keleluasaan: parameter ACO fleksibel, Vt boleh disesuaikan, boleh
  ganti metode tuning, boleh AUC, bahkan boleh metode lain (judul bisa menyesuaikan).

Target perbaikan: **ACO-SVM ≥ baseline pada AUC uji**, sambil mempertahankan keunggulan
robustness & efisiensi fitur. Usulan diurutkan dari paling berdampak & mudah.

---

## 1. [PRIORITAS 1] Perbesar ukuran subset ACO
**Status:** `subset_frac` bebas (bukan proposal). **Termudah, tercepat.**

**Alasan:** subset 51/32 fitur (dari 512/320) masih memangkas cukup banyak; menambah
fitur berpeluang menutup gap AUC ~0,05 ke baseline (yang pakai semua fitur).

**Usulan:** naikkan `SUBSET_FRAC` di notebook 03, mis. `0,2`–`0,3` (Vt=0,01 → 100–150
fitur). Cari titik di mana AUC uji menyamai baseline tapi overfitting tetap lebih rendah.

**Effort:** kecil (1 baris + run ulang 03→05). **Ekspektasi:** ACO-SVM AUC uji naik
mendekati/menyamai 0,82–0,84, dengan gap train-uji tetap < baseline.

---

## 2. [PRIORITAS 1] Threshold tuning (perbaiki F1)
**Alasan:** F1 ACO-SVM rendah (~0,21) hanya karena ambang default 0,5 (recall ~0,61,
precision ~0,13). AUC/ranking-nya bagus. Menyetel ambang optimal memperbaiki F1 drastis.

**Usulan:** di notebook 05, cari ambang terbaik dari kurva precision-recall pada data
latih/CV (mis. maksimalkan F1), lalu terapkan ke prediksi data uji. Laporkan F1 pada
ambang teroptimasi berdampingan dengan F1 ambang 0,5.

**Effort:** kecil. **Ekspektasi:** F1 uji naik signifikan (bisa mendekati/lewati baseline).

---

## 3. [PRIORITAS 2] Tambah baseline "SVM tuned di semua fitur"
**Alasan:** perbandingan sekarang belum sepenuhnya adil — baseline pakai param **default**,
ACO-SVM sudah **di-tuning**. Perlu tahu: keunggulan baseline datang dari *fitur lengkap*
atau dari *overfitting*? Baseline yang di-tuning + regularisasi (C kecil) mungkin AUC
uji-nya turun (karena default sangat overfit), sehingga ACO-SVM bisa menyamai/mengungguli.

**Usulan:** tambah satu pembanding: GridSearch SVM (scoring AUC) pada **seluruh fitur VT**
(tanpa ACO), lapor AUC train/test-nya. Perbandingan jadi: `SVM-tuned(semua fitur)` vs
`ACO-SVM(subset)`.

**Effort:** sedang (tambah sel di notebook 04/05). **Nilai:** memperkuat/menjernihkan klaim.

---

## 4. [PRIORITAS 2] Angkat framing "robustness & efisiensi" sebagai kontribusi
**Alasan:** temuan train-vs-test menunjukkan ACO-SVM overfit jauh lebih ringan (gap ~0,10
vs ~0,16–0,20) dengan **10% fitur**. Ini kontribusi nyata meski AUC uji absolut sedikit
lebih rendah.

**Usulan:** laporkan secara eksplisit: (a) gap train-uji per model, (b) jumlah fitur,
(c) AUC uji. Narasi: "ACO-SVM mencapai AUC kompetitif dengan model jauh lebih ringkas &
generalis." **Effort:** kecil (analisis/penulisan, data sudah ada di `final_evaluation.csv`).

---

## 5. [PRIORITAS 3] Eksplorasi parameter/tuning (disetujui pembimbing)
- **Parameter ACO fleksibel:** variasikan iterasi, β, ρ, ukuran subset → kumpulkan
  banyak percobaan, pilih terbaik (arahan pembimbing).
- **Tuning selain GridSearch:** RandomizedSearchCV / Bayesian (Optuna) → lebih cepat,
  ruang parameter lebih luas.
- Jumlah semut terbukti tidak berpengaruh → tidak prioritas.

**Effort:** kecil–sedang. **Catatan:** lakukan setelah §1–§2 supaya baseline pembanding
sudah kuat.

---

## 6. [CADANGAN] Metode alternatif (bila §1–§4 belum cukup)
Pembimbing mengizinkan (judul bisa disesuaikan, belum ada SK). Bila ACO tetap tak bisa
≥ baseline:
- **BACO** (ACO biner, seperti referensi utama Dan et al.): jumlah fitur ditentukan
  optimasi, bukan dipatok. Berpeluang menyamai baseline sambil tetap menyeleksi.
- **GWO / PSO** sebagai pembanding metaheuristik.
- **Wajib notebook terpisah** per metode (arahan pembimbing: "colab A ACO, colab B BACO").

Keputusan penulis saat ini: **tetap ACO**; ini cadangan terakhir.

---

## Rekomendasi urutan
1. **§1 + §2 + §3** sebagai **Eksperimen 3** (perbesar subset + threshold tuning +
   baseline tuned) — paling mungkin membuat ACO-SVM ≥ baseline sekaligus F1 membaik.
2. Angkat framing **§4** apa pun hasilnya (sudah jadi nilai tambah).
3. **§5** untuk memperbanyak percobaan (arahan pembimbing).
4. **§6** hanya bila mentok.

> Catatan lingkungan: jalankan via VSCode + kernel `.venv`; **jangan** install `jupyter`
> penuh (kena Long Path Windows) — cukup `ipykernel` (**pin < 7**). Full run headless via
> `nbconvert` (± 3 jam untuk notebook 03 pada i5-10300H, N_JOBS=6). Notebook 02 & 05
> cepat (bisa di-run ulang tanpa mengulang 03/04).

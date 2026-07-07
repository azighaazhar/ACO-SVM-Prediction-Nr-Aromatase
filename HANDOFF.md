# HANDOFF — Usulan Perbaikan (Solusi)

Dokumen ini berisi **hanya solusi / usulan perbaikan** atas hasil eksperimen
pertama. Konteks lengkap (apa yang dikerjakan, hasil, penyebab kekurangan) ada di
**`progress.md`**. Baca `progress.md` dulu, lalu gunakan dokumen ini untuk memilih
langkah perbaikan bersama pembimbing.

**Inti masalah yang mau diperbaiki:** ACO-SVM kalah dari baseline di keempat
skenario (rata-rata ΔF1 = −0,089). Akar penyebabnya: setelah Variance Threshold
ruang fitur sudah sangat sempit (Vt=0.1→29, Vt=0.2→10 fitur dari 2.048), lalu ACO
`subset_frac=0.1` memangkasnya lagi jadi hanya **3 fitur (Vt=0.1)** atau **1 fitur
(Vt=0.2)**, sementara baseline memakai seluruh fitur VT. Perbaikan difokuskan agar
ACO benar-benar menyeleksi subset yang bermakna, bukan membuang informasi.

Usulan diurutkan dari **paling berdampak & paling mudah** ke yang lebih besar.

---

## 1. [PRIORITAS 1] Perbesar / ubah cara penentuan ukuran subset ACO
**Status proposal:** `subset_frac` **tidak diatur di proposal** → boleh diubah tanpa
deviasi (murni pilihan implementasi). Ini perbaikan paling menjanjikan & tercepat.

**Masalah:** subset 10% = 1–3 fitur, membuang mayoritas fitur diskriminatif.

**Usulan (pilih salah satu, diskusikan dengan pembimbing):**
- **(a)** Naikkan `subset_frac` jauh lebih besar, mis. `0.5`–`0.8` (Vt=0.1 → 15–23
  fitur; Vt=0.2 → 5–8 fitur). ACO tetap menyeleksi, tapi ruang fiturnya bermakna.
- **(b)** Set `subset_size` tetap yang lebih besar (mis. 15 untuk Vt=0.1) alih-alih
  fraksi, agar konsisten antar skenario.
- **(c)** Terbaik secara metodologis: ubah ACO agar **jumlah fitur ditentukan
  optimasi** (lihat §3, formulasi biner).

**Cara implementasi (opsi a/b):** notebook `03`, cell Konfigurasi:
```python
SUBSET_FRAC = 0.6      # opsi (a); atau gunakan subset_size tetap:
# lalu di pemanggilan ACOFeatureSelector tambahkan subset_size=15  (opsi b, override frac)
```
`aco.py` sudah mendukung argumen `subset_size` (mengoverride `subset_frac`).

**Dampak diharapkan:** ACO-SVM berpeluang menyaingi/melewati baseline karena tidak
lagi kehilangan fitur penting. **Effort: kecil** (ubah 1–2 baris, run ulang 03→05).

---

## 2. [PRIORITAS 2] Perlebar ruang fitur sebelum ACO (nilai Variance Threshold)
**Status proposal:** Vt=0,1 & 0,2 **eksplisit di proposal** → mengubahnya adalah
**deviasi, butuh persetujuan pembimbing.**

**Masalah:** Vt=0,2 hanya meloloskan 10 fitur — terlalu sempit untuk seleksi fitur
yang berarti, dan membuat skenario Vt=0,2 (S-2/S-4) degenerate (subset 1 fitur).

**Usulan:** tambahkan / ganti nilai Vt yang lebih kecil agar lebih banyak fitur
tersedia bagi ACO, mis. `Vt ∈ {0.01, 0.05}`. Sebagai gambaran, untuk fitur biner
varians = p(1−p): Vt=0,05 meloloskan bit dengan proporsi '1' di rentang ~0,05–0,95
(jauh lebih banyak fitur daripada Vt=0,1/0,2).

**Cara implementasi:** notebook `02` & `03`, ubah `VT_VALUES` / definisi `SCENARIOS`.
Jalankan cell VT dulu untuk melihat berapa fitur lolos sebelum lanjut ACO.

**Dampak diharapkan:** ruang pencarian ACO jauh lebih kaya; kombinasi dengan §1
memberi ACO kesempatan nyata mengungguli baseline. **Effort: sedang** (perlu izin
pembimbing + run ulang). **Catat sebagai revisi proposal bila disetujui.**

---

## 3. [PRIORITAS 2] Ganti ke formulasi ACO biner (BACO) — paling sesuai referensi utama
**Status proposal:** Proposal mengacu **Dan et al. [19] (BACO)** sebagai referensi
utama pada dataset yang sama. BACO adalah ACO **biner**: tiap semut memutuskan
ada/tidaknya setiap fitur, sehingga **jumlah fitur terpilih ditentukan optimasi**,
bukan dipatok 10%. Ini justru lebih setia pada semangat referensi proposal.

**Masalah pada implementasi sekarang:** `aco.py` memakai subset berukuran tetap
(`subset_size`), sehingga tidak pernah bisa memilih "banyak fitur" walau itu optimal.

**Usulan:** implementasikan varian BACO di `aco.py`:
- Setiap fitur punya feromon "pilih/tidak"; solusi semut = mask biner sepanjang
  jumlah fitur VT.
- Fitness tetap F1 5-fold CV (sesuai proposal).
- Feromon & heuristik (mutual information) tetap dipertahankan.

**Dampak diharapkan:** ACO bisa mempertahankan fitur sebanyak yang menguntungkan →
pembanding yang adil terhadap baseline. **Effort: sedang–besar** (perlu menulis
metode baru di `aco.py`; struktur notebook 03–05 tidak berubah). Saya bisa bantu
buatkan modulnya bila disetujui.

---

## 4. [PRIORITAS 3] Tambah pembanding baseline yang lebih lengkap
**Tujuan:** memisahkan kontribusi Variance Threshold vs kontribusi ACO.

**Usulan:** tambahkan baseline SVM yang dilatih pada **seluruh 2.048 fitur** (tanpa
VT) dan/atau pada seluruh fitur VT tanpa ACO. Dengan begitu perbandingan menjadi:
`SVM(2048)` vs `SVM(VT)` vs `ACO-SVM(VT)`, sehingga terlihat di mana sebenarnya
performa naik/turun. **Effort: kecil** (tambah beberapa baris di notebook 02/05).

---

## 5. [PRIORITAS 3] Laporkan metrik AUC-ROC
**Tujuan:** agar sebanding dengan literatur (Dan et al. melaporkan **AUC 0,6856**,
bukan F1). F1 pada dataset imbalance ini sangat sensitif terhadap ambang keputusan.

**Usulan:** tambahkan `roc_auc_score` (pakai `decision_function`/`predict_proba`)
di notebook `05`, dilaporkan berdampingan dengan accuracy/precision/recall/F1.
SVC perlu `probability=True` atau gunakan `decision_function`. **Effort: kecil.**

---

## 6. [OPSIONAL] Penyetelan sekunder
- **Ambang keputusan (threshold).** Model Vt=0,2 memprediksi hampir semua positif.
  Menyetel ambang (bukan default 0,5) via kurva precision-recall bisa memperbaiki F1.
- **Evaluator ACO.** Saat ini RBF; bisa dieksplorasi evaluator lain, tapi dampaknya
  kecil dibanding §1–§3.
- **Parameter ACO (β, ρ).** Sekunder; tidak akan menolong selama ukuran subset masih
  1–3 fitur. Perbaiki §1 dulu.

---

## Rekomendasi urutan tindakan (saran)
1. **Cepat & tanpa deviasi:** terapkan **§1 (perbesar subset)** + **§4** + **§5**,
   run ulang 03→05, lihat apakah ACO-SVM sudah menyaingi baseline.
2. Bila masih kurang / ingin lebih kuat secara metodologis: bawa **§2** dan/atau
   **§3** ke pembimbing (keduanya menyentuh/menyesuaikan rancangan proposal).
3. Setelah hasil memuaskan & disetujui pembimbing → commit final.

> Catatan teknis lingkungan (agar run berikutnya lancar): jalankan notebook via
> **VSCode + kernel `.venv`**; **jangan** install paket `jupyter` penuh (kena batas
> Long Path Windows) — cukup `ipykernel` (**pin < 7**, versi 7.x bikin VSCode stuck
> "connecting to kernel"). Full run headless bisa via `nbconvert` seperti eksperimen
> pertama (± 2,5 jam untuk notebook 03 pada i5-10300H, N_JOBS=6).

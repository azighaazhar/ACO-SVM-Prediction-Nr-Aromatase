# HANDOFF — Status & Target Berikutnya (E6)

Ringkas: posisi terkini + apa yang harus dikerjakan berikutnya. Konteks & hasil lengkap ada
di **`progress.md`**; arsip tiap eksperimen (dengan pipeline penuh) di **`experiment trial/`**.
Baca dua itu untuk detail.

---

## Posisi Saat Ini (setelah Eksperimen 5 — model terbaik)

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

## TARGET BERIKUTNYA — Eksperimen 6 (menunggu ACC Bu Angel)

**Tujuan:** menembus plafon AUC-ROC ~0,85 yang dibatasi Morgan FP, dengan mengganti/menambah
**representasi fitur**. Tiga komponen yang saling nyambung:

1. **Representasi — molecular descriptors (RDKit ~200 deskriptor fisikokimia).**
   - **WAJIB:** `StandardScaler` (deskriptor kontinu, skala beda) + bersihkan NaN/inf.
   - Mulai dari **descriptors-only vs Morgan-FP-only** (perbandingan head-to-head, **notebook
     terpisah** sesuai arahan pembimbing) → kalau menjanjikan, baru **hybrid** (gabungan).
   - ACO malah lebih relevan di descriptors (banyak fitur redundan/berkorelasi).

2. **Tuning — Bayesian optimization (Optuna) menggantikan Grid Search** untuk hyperparameter
   SVM. Lebih efisien untuk ruang parameter lebih luas. **Hanya untuk SVM**, BUKAN parameter
   ACO (parameter ACO tetap pop 40 + β=3 dari E4/E5).

3. **Metrik/objektif — optimasi ke AUC-PR (`average_precision`)**, bukan AUC-ROC — karena
   fokus kasus ini deteksi minoritas toksik. Ini sekaligus mengganti scoring saat ini
   (E2–E5 pakai `roc_auc` di fitness ACO & Grid Search).

> **Catatan:** re-tune AUC-PR yang "murah" (cukup ganti scoring Grid Search di subset E5 yang
> sudah ada) sengaja **TIDAK** dikerjakan terpisah — digabung ke E6 agar tidak mubazir.

---

## Menunggu Keputusan Bu Angel (2 hal yang menentukan arah E6)

1. **Definisi berhasil:** cukup unggul vs baseline **default** (sudah tercapai), atau harus
   unggul vs baseline **tuned** juga?
   - Jika cukup vs default / atau AUC-PR jadi patokan → **sudah menang**, E6 opsional/penguat.
   - Jika harus kalahkan baseline tuned di AUC-ROC → **E6 (descriptors) wajib**.
2. **Metrik headline:** tetap AUC-ROC, atau AUC-PR (lebih cocok untuk data imbalance)?
   - Jika AUC-PR → E6 optimasi ke `average_precision`; kalau AUC-ROC tetap dominan, sesuaikan.

Jangan mulai E6 sebelum dua hal ini jelas (hindari mengerjakan yang ternyata tidak diminta).

---

## Catatan Lingkungan / Cara Run (laptop Windows)
- Jalankan via **VSCode + kernel `.venv`**. **JANGAN** install `jupyter` penuh (kena Long Path
  Windows) — cukup **`ipykernel` (pin < 7)**.
- Full run headless via **`nbconvert`**. Notebook 03 (ACO) ± 3 jam pada i5-10300H, `N_JOBS=6`;
  notebook 02 & 05 cepat (bisa di-run ulang tanpa mengulang 03/04).
- ACO adalah tahap terberat. Untuk E6 (descriptors + Bayesian), benchmark kecil dulu sebelum
  full run. Di MacBook M3 8GB: Grid Search/analisis ringan boleh; run ACO penuh lebih baik di Windows 16GB.
- Semua `random_state = 42`. Simpan tiap eksperimen ke `experiment trial/experiment N/` + `RINGKASAN.md`
  (format self-contained: pipeline nb01→05 + hasil + temuan + limitasi).

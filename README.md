# Implementasi Model ACO-SVM untuk Prediksi Toksisitas NR-aromatase

Tugas Akhir — Program Studi Sarjana Informatika, Fakultas Informatika, Universitas Telkom.

Muhammad Azigha Azhar (103012300143)

## Ringkasan

Penelitian ini membangun model prediksi toksisitas **NR-aromatase** menggunakan kombinasi
**Ant Colony Optimization (ACO)** sebagai metode seleksi fitur (*wrapper*) dan
**Support Vector Machine (SVM)** sebagai classifier. Dataset yang digunakan adalah data
*assay* NR-Aromatase dari **Tox21 Data Challenge** (NCATS–NIH) sebanyak 7.226 senyawa
dalam format SMILES, yang dikonversi menjadi **Morgan Fingerprint** 2.048-bit menggunakan RDKit.

Alur: SMILES → Morgan Fingerprint → *Variance Threshold* → seleksi fitur ACO → *Grid Search*
(hyperparameter tuning) → evaluasi. Performa model ACO-SVM dibandingkan terhadap baseline SVM
menggunakan metrik akurasi, presisi, recall, dan F1-score.

## Struktur Project

```
.
├── Data/
│   ├── nr-aromatase.smiles     # dataset mentah (SMILES, Sample_ID, label)
│   └── processed/              # fingerprint + split (di-generate, tidak di-commit)
├── Docs/                       # proposal TA
├── notebooks/
│   ├── 01_preprocessing.ipynb          # 3.1 Dataset
│   ├── 02_baseline_svm.ipynb           # 3.2 (VT) + 3.3 (baseline)
│   ├── 03_feature_selection_aco.ipynb  # 3.2 (ACO, skenario S-1..S-4)
│   ├── 04_hyperparameter_tuning.ipynb  # 3.4
│   └── 05_evaluation.ipynb             # 3.5
├── aco.py                      # modul inti algoritma ACO
├── results/                    # metrik hasil eksperimen (.csv)
├── requirements.txt
└── README.md
```

## Cara Menjalankan

1. Buat virtual environment lalu install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan notebook secara berurutan dari `01_preprocessing.ipynb` sampai
   `05_evaluation.ipynb`. Notebook `01` menghasilkan fingerprint + split ke `Data/processed/`
   yang dipakai oleh notebook berikutnya.

## Skenario Seleksi Fitur

| Skenario | Variance Threshold | Konfigurasi ACO | Jumlah Semut |
|----------|--------------------|-----------------|--------------|
| S-1      | Vt = 0,1           | ACO-1           | 20           |
| S-2      | Vt = 0,2           | ACO-1           | 20           |
| S-3      | Vt = 0,1           | ACO-2           | 30           |
| S-4      | Vt = 0,2           | ACO-2           | 30           |

"""Engine seleksi fitur ACO-SVM untuk prediksi toksisitas NR-Aromatase (fingerprint PaDEL).

Modul mandiri (independen antar-eksperimen). Karakteristik mesin ACO di sini:
  1. Fitness sadar-ukuran (parsimoni): subset kecil dengan performa setara dinilai lebih baik.
  2. Local pheromone update (gaya Ant Colony System).
  3. Konstruksi variable-size: tiap fitur diputuskan ikut/tidak sendiri-sendiri (ukuran subset
     muncul dari proses, bukan ditetapkan di depan).

Isi: aco.py (mesin ACO), features.py (Variance Threshold), evaluation.py (metrik + diagnostik
overfit), tuning.py (tuning SVM via Optuna).
"""

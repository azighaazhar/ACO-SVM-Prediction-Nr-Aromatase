| Exp | Representasi | Data | VT | Pop | Beta | Subset | Fitness | Tuning | Skenario | Fitur | Kernel | AUC_uji | AUC_PR | F1 | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | Morgan FP | Kotor | 0,1 | 20/30 | 2 | 0,1 | F1 | GridSearch | S-1 | 3 | poly |  |  | 0.161 | GAGAL - ACO kalah baseline (dF1 -0,14) |
| E2 | Morgan FP | Kotor | 0,01 | 20/30 | 2 | 0,1 | AUC-ROC | GridSearch | S-1 | 51 | rbf | 0.782 |  | 0.212 | Kalah baseline (-0,05), tapi overfit jauh lebih rendah |
| E3 | Morgan FP | Kotor | 0,015 | 20/30 | 2 | 0,25 | AUC-ROC | GridSearch | S-2 | 80 | rbf | 0.826 |  | 0.408 | TEROBOSAN - S-2 lewati baseline default (+0,004) |
| E4 | Morgan FP | Kotor | 0,01 | 20/40 | 2/3 | 0,25 | AUC-ROC | GridSearch | S-3 | 128 | rbf | 0.828 | 0.208 | 0.291 | Sensitivitas; menang default, kalah tuned; pop40 & beta3 optimal |
| E5 | Morgan FP | Kotor | 0,015 | 40 | 3 | 0,3 | AUC-ROC | GridSearch | S-2 | 96 | rbf | 0.836 | 0.465 | 0.408 | Terbaik FP-only: menang default +0,014 & AUC-PR; kalah tuned -0,011 |
| E6-v1 | HYBRID (FP+desc) | Bersih | 0,01 | 40 | 3 | 0,3 | AUC-ROC | Bayesian | S-1 | 213 | rbf (C=1, g=0,0014) | 0.866 | 0.34 | 0.329 | TERBAIK & TERJUJUR - menang SEMUA baseline (vs tuned +0,015) |
| E6-v2 | Descriptor-only | Bersih | - | 40 | 3 | 0,3 | AUC-ROC | Bayesian | S-1 | 60 | rbf | 0.835 | 0.281 | 0.273 | Kalah baseline tuned (-0,014); VT tak dipakai (tak ada FP) |
| E6-v3 | FP-only (bersih) | Bersih | 0,01 | 40 | 3 | 0,3 | AUC-ROC | Bayesian | S-1 | 153 | sigmoid | 0.811 | 0.233 | 0.276 | S-2 (rbf) menang baseline; S-1 kalah - representasi terlemah |
| E6-v1 (grid) | HYBRID (FP+desc) | Bersih | 0,01 | 40 | 3 | 0,3 | AUC-ROC | GridSearch | S-1 | 213 | rbf (C=1, g=0,001) | 0.863 | 0.339 | 0.333 | Grid ~ Bayesian (selisih -0,003) - hasil E6-v1 robust |
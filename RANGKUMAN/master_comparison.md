# Master Comparison

## TABEL 1 - Ekstraksi RDKit (E1-E6)

| Eksperimen | Representasi | Data | VT | Pop | Beta | Subset | Fitness | Tuning | Fitur | Kernel | AUC_uji | AUC_PR | F1_tuned | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | Morgan FP | Kotor | 0,1 | 20/30 | 2 | 0,1 | F1 | GridSearch | 3 | poly |  |  | 0.161 | GAGAL - kalah baseline (dF1 -0,14) |
| E2 | Morgan FP | Kotor | 0,01 | 20/30 | 2 | 0,1 | AUC-ROC | GridSearch | 51 | rbf | 0.782 |  | 0.212 | Kalah baseline (-0,05); overfit lebih rendah |
| E3 | Morgan FP | Kotor | 0,015 | 20/30 | 2 | 0,25 | AUC-ROC | GridSearch | 80 | rbf | 0.826 |  | 0.408 | MENANG baseline default (+0,004) |
| E4 | Morgan FP | Kotor | 0,01 | 20/40 | 2/3 | 0,25 | AUC-ROC | GridSearch | 128 | rbf | 0.828 | 0.208 | 0.291 | Menang default, kalah tuned |
| E5 | Morgan FP | Kotor | 0,015 | 40 | 3 | 0,3 | AUC-ROC | GridSearch | 96 | rbf | 0.836 | 0.465 | 0.408 | Menang default +0,014 & AUC-PR; kalah tuned |
| E6-v1 | HYBRID (FP+desc) | Bersih | 0,01 | 40 | 3 | 0,3 | AUC-ROC | Bayesian | 213 | rbf | 0.866 | 0.34 | 0.329 | TERBAIK - menang SEMUA baseline |
| E6-v2 | Descriptor-only | Bersih | - | 40 | 3 | 0,3 | AUC-ROC | Bayesian | 60 | rbf | 0.835 | 0.281 | 0.273 | Kalah baseline tuned (-0,014) |
| E6-v3 | Morgan FP-only | Bersih | 0,01 | 40 | 3 | 0,3 | AUC-ROC | Bayesian | 153 | sigmoid | 0.811 | 0.233 | 0.276 | S-2 menang baseline; S-1 kalah |
| E6-v1 (grid) | HYBRID (FP+desc) | Bersih | 0,01 | 40 | 3 | 0,3 | AUC-ROC | GridSearch | 213 | rbf | 0.863 | 0.339 | 0.333 | Sanity: Grid ~ Bayesian (-0,003) |

## TABEL 2 - Ekstraksi PaDEL

| Eksperimen | Representasi | Data | VT | Pop | Beta | Subset | Fitness | Tuning | Fitur | Kernel | AUC_uji | AUC_PR | F1_tuned | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dirty (v1) | PaDEL FP | Kotor (bocor) | 0,01 | 40 | 3 | 0,3 | AUC-ROC | Bayesian | 307 | rbf | 0.87 | 0.501 | 0.505 | Menang tuned - TAPI angka bocor (belum pisah leak) |
| dirty v2 | PaDEL FP | Kotor (leak dipisah) | 0,01 | 40 | 3 | 0,15 | AUC-ROC | Bayesian | 153 | rbf | 0.839 | 0.422 |  | AUC test BERSIH (non-bocor); GroupKFold + max_iter 10k |
| dirty v2 | PaDEL FP | Kotor (leak dipisah) | 0,01 | 40 | 3 | 0,3 | AUC-ROC | Bayesian | 307 | rbf | 0.861 | 0.435 |  | MENANG baseline di test bersih (+0,02) |
| clean-PaDEL | PaDEL FP | Bersih (std PaDEL) | 0,01 | 40 | 3 | 0,15 | AUC-ROC | Bayesian | 153 | rbf | 0.805 | 0.374 | 0.407 | Kalah baseline tipis; menang AUC-PR |
| clean-PaDEL | PaDEL FP | Bersih (std PaDEL) | 0,01 | 40 | 3 | 0,3 | AUC-ROC | Bayesian | 307 | rbf | 0.819 | 0.4 | 0.417 | MENANG baseline (+0,002) & AUC-PR |
| clean-RDKit | PaDEL FP | Bersih (std RDKit) | 0,01 | 40 | 3 | 0,15 | AUC-ROC | Bayesian | 153 | rbf | 0.839 | 0.311 | 0.423 | KALAH baseline (-0,02); menang efisiensi fitur |
| clean-RDKit | PaDEL FP | Bersih (std RDKit) | 0,01 | 40 | 3 | 0,3 | AUC-ROC | Bayesian | 307 | rbf | 0.84 | 0.294 | 0.376 | KALAH baseline (0,860); menang efisiensi (-70% fitur) |

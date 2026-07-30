# Master Comparison

## TABEL 1 - Ekstraksi RDKit (E1-E6)

| Eksperimen | Representasi | Data | VT | Pop | Beta | Subset | Fitness | Tuning | Split | CV_Internal | Baseline_Default | Baseline_Tuned | Fitur_ACO | Kernel_ACO | ACO_SVM_AUC_ROC | AUC_PR | F1_tuned | Delta_vs_Default | Delta_vs_Tuned | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | Morgan FP | Kotor | 0,1 | 20/30 | 2 | 0,1 | F1 | GridSearch | Stratified | StratifiedKFold | 0,302 (F1; 29, rbf) | - | 3 | poly |  |  | 0.161 |  |  | GAGAL - kalah baseline (dF1 -0,14); metrik F1 bukan AUC |
| E2 | Morgan FP | Kotor | 0,01 | 20/30 | 2 | 0,1 | AUC-ROC | GridSearch | Stratified | StratifiedKFold | 0,836 (512, rbf) | - | 51 | rbf | 0.782 |  | 0.212 | -0.054 |  | Kalah baseline (-0,054); overfit lebih rendah |
| E3 | Morgan FP | Kotor | 0,015 | 20/30 | 2 | 0,25 | AUC-ROC | GridSearch | Stratified | StratifiedKFold | 0,822 (320, rbf) | - | 80 | rbf | 0.826 |  | 0.408 | 0.004 |  | MENANG baseline (+0,004) |
| E4 | Morgan FP | Kotor | 0,01 | 20/40 | 2/3 | 0,25 | AUC-ROC | GridSearch | Stratified | StratifiedKFold | 0,836 (512, rbf) | 0,854 (512, rbf) | 128 | rbf | 0.828 | 0.208 | 0.291 | -0.008 | -0.026 | Kalah default & tuned (koreksi: versi lama salah tulis 'menang default') |
| E5 | Morgan FP | Kotor | 0,015 | 40 | 3 | 0,3 | AUC-ROC | GridSearch | Stratified | StratifiedKFold | 0,822 (320, rbf) | 0,847 (320, rbf) | 96 | rbf | 0.836 | 0.465 | 0.408 | 0.014 | -0.011 | Menang default (+0,014) & AUC-PR; kalah tuned (-0,011) |
| **E6-v1** | **HYBRID (FP+desc)** | **Bersih** | **0,01** | **40** | **3** | **0,3** | **AUC-ROC** | **Bayesian** | **Stratified** | **StratifiedKFold** | **0,860 (710, rbf)** | **0,851 (710, rbf)** | **213** | **rbf** | **0.866** | **0.34** | **0.329** | **0.006** | **0.015** | **TERBAIK - menang SEMUA baseline** |
| E6-v2 | Descriptor-only | Bersih | - | 40 | 3 | 0,3 | AUC-ROC | Bayesian | Stratified | StratifiedKFold | 0,852 (200, rbf) | 0,849 (200, rbf) | 60 | rbf | 0.835 | 0.281 | 0.273 | -0.017 | -0.014 | Kalah default & tuned |
| E6-v3 (S-1) | Morgan FP-only | Bersih | 0,01 | 40 | 3 | 0,3 | AUC-ROC | Bayesian | Stratified | StratifiedKFold | 0,795 (510, rbf) | 0,829 (510, rbf) | 153 | sigmoid | 0.811 | 0.233 | 0.276 | 0.016 | -0.018 | Menang default, kalah tuned |
| E6-v3 (S-2) | Morgan FP-only | Bersih | 0,015 | 40 | 3 | 0,3 | AUC-ROC | Bayesian | Stratified | StratifiedKFold | 0,792 (334, rbf) | 0,795 (334, rbf) | 100 | rbf | 0.809 | 0.202 | 0.253 | 0.017 | 0.014 | MENANG SEMUA baseline |
| E6-v1 (grid) | HYBRID (FP+desc) | Bersih | 0,01 | 40 | 3 | 0,3 | AUC-ROC | GridSearch | Stratified | StratifiedKFold | 0,860 (710, rbf) | 0,851 (710, rbf) | 213 | rbf | 0.863 | 0.339 | 0.333 | 0.003 | 0.012 | Sanity check: ~Bayesian (-0,003 vs versi Bayesian) |

## TABEL 2 - Ekstraksi PaDEL

| Eksperimen | Representasi | Data | VT | Pop | Beta | Subset | Fitness | Tuning | Split | CV_Internal | Baseline_Default | Baseline_Tuned | Fitur_ACO | Kernel_ACO | ACO_SVM_AUC_ROC | AUC_PR | F1_tuned | Delta_vs_Default | Delta_vs_Tuned | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dirty (v1) | PaDEL FP | Kotor (bocor) | 0,01 | 40 | 3 | 0,3 | AUC-ROC | Bayesian | Stratified | StratifiedKFold | 0,852 (1022, rbf) | 0,875 (1022, rbf) | 307 | rbf | 0.87 | 0.501 | 0.505 | 0.018 | -0.005 | Menang default, kalah tuned tipis - angka BOCOR (belum pisah leak) |
| dirty v2 | PaDEL FP | Kotor (leak dipisah) | 0,01 | 40 | 3 | 0,15 | AUC-ROC | Bayesian | Stratified | GroupKFold | 0,827 (1022, rbf) | 0,842 (1022, rbf) | 153 | rbf | 0.839 | 0.422 |  | 0.012 | -0.002 | AUC test BERSIH (non-bocor); GroupKFold + max_iter 10k |
| **dirty v2** | **PaDEL FP** | **Kotor (leak dipisah)** | **0,01** | **40** | **3** | **0,3** | **AUC-ROC** | **Bayesian** | **Stratified** | **GroupKFold** | **0,827 (1022, rbf)** | **0,842 (1022, rbf)** | **307** | **rbf** | **0.861** | **0.435** |  | **0.034** | **0.02** | **MENANG SEMUA baseline (test bersih)** |
| clean-PaDEL | PaDEL FP | Bersih (std PaDEL) | 0,01 | 40 | 3 | 0,15 | AUC-ROC | Bayesian | Stratified | StratifiedKFold | 0,817 (1022, rbf) | 0,807 (1022, sigmoid) | 153 | rbf | 0.805 | 0.374 | 0.407 | -0.012 | -0.002 | Kalah default tipis; hampir setara tuned |
| clean-PaDEL | PaDEL FP | Bersih (std PaDEL) | 0,01 | 40 | 3 | 0,3 | AUC-ROC | Bayesian | Stratified | StratifiedKFold | 0,817 (1022, rbf) | 0,807 (1022, sigmoid) | 307 | rbf | 0.819 | 0.4 | 0.417 | 0.003 | 0.012 | MENANG SEMUA baseline & AUC-PR |
| clean-RDKit | PaDEL FP | Bersih (std RDKit) | 0,01 | 40 | 3 | 0,15 | AUC-ROC | Bayesian | Stratified | StratifiedKFold | 0,859 (1022, rbf) | 0,860 (1022, rbf) | 153 | rbf | 0.839 | 0.311 | 0.423 | -0.019 | -0.021 | KALAH default & tuned; menang efisiensi fitur (-85%) |
| clean-RDKit | PaDEL FP | Bersih (std RDKit) | 0,01 | 40 | 3 | 0,3 | AUC-ROC | Bayesian | Stratified | StratifiedKFold | 0,859 (1022, rbf) | 0,860 (1022, rbf) | 307 | rbf | 0.84 | 0.294 | 0.376 | -0.019 | -0.02 | KALAH default & tuned; menang efisiensi fitur (-70%) |

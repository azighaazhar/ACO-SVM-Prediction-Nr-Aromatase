"""
Eksperimen 6-v1 (GridSearch) — sanity check tuning.

SAMA PERSIS dengan E6-v1 (data bersih + representasi hybrid + subset ACO yang
identik), TAPI tahap tuning SVM final memakai **GridSearchCV** (bukan Bayesian/Optuna).
Tujuan: membuktikan hasil E6-v1 bukan artefak dari metode tuning — pembanding adil
untuk pertanyaan dosen "kenapa ganti ke Bayesian, sudah dicek dengan Grid belum?".

Tidak menjalankan ACO ulang: subset fitur dibaca dari `Data/processed/aco/*.npy`
(hasil run E6-v1). Hanya SVM final yang di-tuning ulang → hitungan menit.
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42
ROOT = Path(__file__).resolve().parents[2]          # akar proyek
PROC = ROOT / "Data" / "processed"
OUT = Path(__file__).resolve().parent               # folder eksperimen ini
SCEN = {"S-1": 0.01, "S-2": 0.015}                  # nama -> variance threshold


def build_hybrid(X_train, X_test, n_fp, vt_threshold):
    """FP -> VarianceThreshold; descriptor -> StandardScaler (fit HANYA di latih).

    Identik dengan e6utils.build_hybrid milik E6-v1 supaya ruang fitur sama persis.
    """
    Xtr_fp, Xte_fp = X_train[:, :n_fp], X_test[:, :n_fp]
    Xtr_de, Xte_de = X_train[:, n_fp:], X_test[:, n_fp:]

    vt = VarianceThreshold(vt_threshold).fit(Xtr_fp)
    tr_fp, te_fp = vt.transform(Xtr_fp), vt.transform(Xte_fp)

    sc = StandardScaler().fit(Xtr_de)
    tr_de, te_de = sc.transform(Xtr_de), sc.transform(Xte_de)

    Xtr = np.hstack([tr_fp, tr_de]).astype(np.float64)
    Xte = np.hstack([te_fp, te_de]).astype(np.float64)
    return Xtr, Xte, tr_fp.shape[1]


def best_f1_threshold(scores, y_true):
    """Ambang yang memaksimalkan F1 (dipilih dari skor CV latih, anti bocor)."""
    prec, rec, thr = precision_recall_curve(y_true, scores)
    if len(thr) == 0:
        return 0.0
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    return float(thr[int(np.argmax(f1))])


# Grid setara ruang pencarian Bayesian (4 kernel, C & gamma log-scale, poly degree 2-3)
PARAM_GRID = [
    {"kernel": ["rbf", "sigmoid"],
     "C": [0.01, 0.1, 1, 10, 100, 1000],
     "gamma": [1e-4, 1e-3, 1e-2, 1e-1, 1.0],
     "class_weight": ["balanced"]},
    {"kernel": ["poly"],
     "C": [0.01, 0.1, 1, 10, 100, 1000],
     "gamma": [1e-4, 1e-3, 1e-2, 1e-1, 1.0],
     "degree": [2, 3],
     "class_weight": ["balanced"]},
    {"kernel": ["linear"],
     "C": [0.01, 0.1, 1, 10, 100, 1000],
     "class_weight": ["balanced"]},
]


def main():
    X = np.load(PROC / "X.npy")
    y = np.load(PROC / "y.npy")
    n_fp = int(np.load(PROC / "n_fp.npy")[0])
    tr_idx = np.load(PROC / "train_idx.npy")
    te_idx = np.load(PROC / "test_idx.npy")
    print(f"Data: X{X.shape} n_fp={n_fp} | latih={len(tr_idx)} uji={len(te_idx)} "
          f"| aktif={int(y.sum())} ({y.mean()*100:.2f}%)\n")

    rows = []
    for name, vt in SCEN.items():
        Xtr, Xte, n_fp_kept = build_hybrid(X[tr_idx], X[te_idx], n_fp, vt)
        sub = np.load(PROC / "aco" / f"{name}_features.npy")   # subset ACO E6-v1
        Xtr_s, Xte_s = Xtr[:, sub], Xte[:, sub]
        ytr, yte = y[tr_idx], y[te_idx]

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        gs = GridSearchCV(SVC(), PARAM_GRID, scoring="roc_auc", cv=cv, n_jobs=-1)

        t0 = time.time()
        gs.fit(Xtr_s, ytr)
        rt = time.time() - t0
        best = gs.best_estimator_

        dec_test = best.decision_function(Xte_s)
        auc_test = roc_auc_score(yte, dec_test)
        auc_pr = average_precision_score(yte, dec_test)
        f1_def = f1_score(yte, best.predict(Xte_s))

        dec_cv = cross_val_predict(best, Xtr_s, ytr, cv=cv, method="decision_function")
        thr = best_f1_threshold(dec_cv, ytr)
        f1_tuned = f1_score(yte, (dec_test >= thr).astype(int))

        bp = gs.best_params_
        rows.append({
            "scenario": name, "vt": vt, "n_features": int(len(sub)),
            "n_fp_kept": int(n_fp_kept), "kernel": bp["kernel"], "C": bp["C"],
            "gamma": bp.get("gamma", "-"), "degree": bp.get("degree", "-"),
            "cv_auc": round(gs.best_score_, 4), "auc_test": round(auc_test, 4),
            "auc_pr": round(auc_pr, 4), "f1": round(f1_def, 4),
            "f1_tuned": round(f1_tuned, 4), "runtime_sec": round(rt, 1),
        })
        joblib.dump(best, OUT / f"{name}_best_grid.joblib")
        print(f"[{name}] done in {rt:.0f}s -> kernel={bp['kernel']} C={bp['C']} "
              f"cv_auc={gs.best_score_:.4f} test_auc={auc_test:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gridsearch_evaluation.csv", index=False)

    # Pembanding: angka Bayesian E6-v1 (dari RINGKASAN E6-v1)
    bayes = pd.DataFrame([
        {"scenario": "S-1", "cv_auc": 0.861, "auc_test": 0.866, "auc_pr": 0.340, "f1_tuned": 0.329},
        {"scenario": "S-2", "cv_auc": 0.864, "auc_test": 0.856, "auc_pr": 0.278, "f1_tuned": 0.362},
    ])
    cmp = df[["scenario", "cv_auc", "auc_test", "auc_pr", "f1_tuned"]].merge(
        bayes, on="scenario", suffixes=("_grid", "_bayes"))
    cmp["d_auc_test"] = (cmp["auc_test_grid"] - cmp["auc_test_bayes"]).round(4)
    cmp.to_csv(OUT / "comparison_grid_vs_bayes.csv", index=False)

    print("\n=== HASIL GRIDSEARCH ===")
    print(df.to_string(index=False))
    print("\n=== GRID vs BAYESIAN (auc_test) ===")
    print(cmp[["scenario", "auc_test_grid", "auc_test_bayes", "d_auc_test"]].to_string(index=False))


if __name__ == "__main__":
    main()

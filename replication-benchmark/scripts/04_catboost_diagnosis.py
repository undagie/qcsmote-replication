"""Diagnosis: do the differences from the authors' CSV come from CatBoost?

Repeats the protocol of the official script (RepeatedStratifiedKFold 5x5, StandardScaler,
QC-SMOTE k=5 K=3, CatBoost 200 iterations, seed 42) on a few datasets with different
CatBoost thread counts. The official script is not changed; QC-SMOTE and the data loader
are imported directly from vendor/QC-SMOTE.

Usage: python -P scripts/04_catboost_diagnosis.py [dataset ...]
"""
import csv
import os
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "vendor" / "QC-SMOTE"
sys.path.insert(0, str(REPO))
from qc_smote import QCSmote  # noqa: E402
from qc_smote._utils import load_keel  # noqa: E402
from catboost import CatBoostClassifier, __version__ as cb_version  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings("ignore")
KEEL = ROOT / "vendor" / "keel_data"
THREADS = [None, 1, 4]  # None = CatBoost default (all cores), as in the official script


def evaluate(X, y, thread_count, workdir: Path):
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    auc, f1 = [], []
    for tr, te in rskf.split(X, y):
        sc = StandardScaler()
        Xtr, Xte = sc.fit_transform(X[tr]), sc.transform(X[te])
        Xr, yr = QCSmote(k_neighbors=5, K_bok=3, random_state=42).fit_resample(Xtr, y[tr])
        kw = dict(iterations=200, learning_rate=0.1, depth=6, verbose=0, random_state=42,
                  train_dir=str(workdir))
        if thread_count is not None:
            kw["thread_count"] = thread_count
        clf = CatBoostClassifier(**kw).fit(Xr, yr)
        f1.append(f1_score(y[te], clf.predict(Xte), average="macro"))
        auc.append(roc_auc_score(y[te], clf.predict_proba(Xte)[:, 1]))
    return float(np.mean(auc)), float(np.mean(f1))


def main():
    names = sys.argv[1:] or ["yeast5", "yeast-2_vs_8", "yeast-1-2-8-9_vs_7", "glass0"]
    repo = {r["Dataset"]: r for r in csv.DictReader(open(REPO / "benchmark" / "qc_smote_catboost_metrics.csv"))}
    workdir = ROOT / "results" / "diagnosis_work"
    workdir.mkdir(parents=True, exist_ok=True)
    print(f"catboost {cb_version}, logical CPUs {os.cpu_count()}")
    print(f"{'dataset':22s} {'threads':>7s} {'AUC':>8s} {'F1':>8s} | {'AUC repo':>8s} {'F1 repo':>8s}")
    for ds in names:
        X, y = load_keel(ds, str(KEEL))
        for t in THREADS:
            a, f = evaluate(X, y, t, workdir)
            print(f"{ds:22s} {str(t or 'default'):>7s} {a:8.4f} {f:8.4f} | "
                  f"{float(repo[ds]['CatBoost_QC_AUC']):8.4f} {float(repo[ds]['CatBoost_QC_F1']):8.4f}", flush=True)
    shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()

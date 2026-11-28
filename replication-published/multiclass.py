"""Table 9: macro F1 on the six multi-class OpenML datasets of Section 4.5.7.

The paper names the datasets (yeast, ecoli, glass, page-blocks, vehicle, segment) and says QC-SMOTE is
"applied using a one-vs-rest strategy for underrepresented classes"; no code is published. Our reading:

- Same protocol as the binary runs: RepeatedStratifiedKFold(5, 5, random_state=42), StandardScaler fit on
  the training fold, CatBoost(200, lr 0.1, depth 6, seed 42) with a multi-class loss, macro F1.
- SMOTE and Borderline-SMOTE-1 (imblearn, k = 5) oversample every non-majority class up to the majority
  count. If the sampler raises (a class with too few samples for k = 5), the fold is trained without
  resampling, as in the authors' binary script. The paper notes that this happens on several datasets.
- QC-SMOTE, for each non-majority class c: the official QCSmote runs on "c versus all other classes" and
  the first (n_majority - n_c) of its synthetic rows are kept. Its rows are ordered by best-of-K score, so
  truncation keeps the best candidates.

The datasets are fetched from OpenML (version 1 of each name) into vendor/openml on the first run.
Writes results/multiclass.csv (mean macro F1 per dataset and method, plus fallback counts).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import csv  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402
from catboost import CatBoostClassifier  # noqa: E402
from imblearn.over_sampling import SMOTE, BorderlineSMOTE  # noqa: E402
from sklearn.datasets import fetch_openml  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold  # noqa: E402
from sklearn.preprocessing import LabelEncoder, StandardScaler  # noqa: E402

import common  # noqa: E402

DATASETS = ["yeast", "ecoli", "glass", "page-blocks", "vehicle", "segment"]
METHODS = ["none", "smote", "bsmote1", "qc"]
OPENML_HOME = common.ROOT / "vendor" / "openml"


def load_openml(name):
    bunch = fetch_openml(name=name, version=1, as_frame=True, data_home=str(OPENML_HOME))
    X = bunch.data.astype(np.float64).to_numpy()
    y = LabelEncoder().fit_transform(bunch.target.astype(str))
    return X, y, int(bunch.details["id"])


class QCOneVsRest:
    """Official QCSmote applied per non-majority class against all other classes, up to the majority count."""

    def fit_resample(self, X, y):
        counts = Counter(y)
        target = max(counts.values())
        X_parts, y_parts = [X], [y]
        for label, n_label in sorted(counts.items()):
            if n_label == target:
                continue
            X_res, _ = common.QCSmote(k_neighbors=5, K_bok=3, random_state=42).fit_resample(
                X, (y == label).astype(int))
            synthetic = X_res[len(X):][: target - n_label]  # QCSmote appends its rows after the input
            X_parts.append(synthetic)
            y_parts.append(np.full(len(synthetic), label))
        return np.vstack(X_parts), np.concatenate(y_parts)


def make_sampler(name):
    return {"none": lambda: None,
            "smote": lambda: SMOTE(k_neighbors=5, random_state=42),
            "bsmote1": lambda: BorderlineSMOTE(kind="borderline-1", k_neighbors=5, random_state=42),
            "qc": QCOneVsRest}[name]()


def evaluate(X, y, method):
    scores, fallbacks = [], 0
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    for train_idx, test_idx in rskf.split(X, y):
        scaler = StandardScaler()
        X_train, X_test = scaler.fit_transform(X[train_idx]), scaler.transform(X[test_idx])
        y_train, y_test = y[train_idx], y[test_idx]
        sampler = make_sampler(method)
        X_res, y_res = X_train, y_train
        if sampler is not None:
            try:
                X_res, y_res = sampler.fit_resample(X_train, y_train)
            except Exception:
                fallbacks += 1
                X_res, y_res = X_train, y_train
        clf = CatBoostClassifier(iterations=200, learning_rate=0.1, depth=6, verbose=0, random_state=42,
                                 loss_function="MultiClass", allow_writing_files=False)
        clf.fit(X_res, y_res)
        y_pred = np.asarray(clf.predict(X_test)).ravel().astype(y_test.dtype)
        scores.append(f1_score(y_test, y_pred, average="macro"))
    return float(np.mean(scores)), fallbacks


def main():
    rows = []
    for name in DATASETS:
        X, y, data_id = load_openml(name)
        counts = Counter(y)
        for method in METHODS:
            f1, fallbacks = evaluate(X, y, method)
            rows.append({"dataset": name, "openml_id": data_id, "n": len(y), "classes": len(counts),
                         "smallest_class": min(counts.values()), "largest_class": max(counts.values()),
                         "method": method, "f1": f1, "fallback_folds": fallbacks})
            print(f"{name:12s} {method:8s} F1 {f1:.4f}  fallback folds {fallbacks}", flush=True)
    common.RESULTS.mkdir(exist_ok=True)
    with open(common.RESULTS / "multiclass.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for method in METHODS:
        print(f"mean {method:8s} {np.mean([r['f1'] for r in rows if r['method'] == method]):.4f}")


if __name__ == "__main__":
    main()

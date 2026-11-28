"""Table 6: diversity of the generated minority samples on the seven high-IR datasets.

Following Section 4.5.4 of the published version: each sampler runs once on the full standardised dataset
(the paper states the 0.4738 duplicate fraction was computed on full datasets), and its synthetic rows are
compared with the original minority rows.

- duplicate_fraction: share of synthetic rows identical to an original minority row.
- diversity_ratio: mean pairwise Euclidean distance among synthetic rows divided by the same among the
  original minority rows (our reading of "compares the pairwise spread").
- mmd2: unbiased U-statistic estimate of the squared MMD between synthetic and original minority rows with
  a Gaussian kernel exp(-||x - y||^2 / (2 sigma^2)), sigma = median pairwise distance in the pooled sample.
- Support coverage is not computed: the paper's one-line description does not pin down a formula.

Synthetic rows are the minority rows beyond each row's original multiplicity, so samplers that also drop
original rows are handled. A sampler that adds nothing on a dataset is left out of that dataset's mean.
Writes results/diversity.csv (per dataset) and results/diversity_summary.csv (means).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import csv  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402
from scipy.spatial.distance import cdist, pdist  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import common  # noqa: E402

METHODS = {"ProWSyn": "prowsyn", "SVM-SMOTE": "svmsmote", "SMOTE": "smote", "SMOTE-IPF": "smoteipf",
           "K-SMOTE": "ksmote", "QC-SMOTE": "qc", "QC-SMOTE-nodup": "qc_interp"}


def synthetic_rows(X_min_before, X_min_after):
    """Return the added minority rows and a mask of those that copy an original minority row."""
    before = Counter(map(bytes, np.ascontiguousarray(X_min_before, dtype=np.float64)))
    seen = Counter()
    added, is_copy = [], []
    for row in np.ascontiguousarray(X_min_after, dtype=np.float64):
        key = bytes(row)
        seen[key] += 1
        if seen[key] > before.get(key, 0):
            added.append(row)
            is_copy.append(key in before)
    return np.array(added), np.array(is_copy, dtype=bool)


def mmd2_unbiased(A, B):
    sigma = np.median(pdist(np.vstack([A, B])))
    if sigma == 0:
        return 0.0
    gamma = 1.0 / (2.0 * sigma ** 2)
    Kaa = np.exp(-gamma * cdist(A, A, "sqeuclidean"))
    Kbb = np.exp(-gamma * cdist(B, B, "sqeuclidean"))
    Kab = np.exp(-gamma * cdist(A, B, "sqeuclidean"))
    m, n = len(A), len(B)
    return float((Kaa.sum() - np.trace(Kaa)) / (m * (m - 1)) + (Kbb.sum() - np.trace(Kbb)) / (n * (n - 1))
                 - 2.0 * Kab.mean())


def main():
    rows = []
    for dataset in common.dataset_list("high"):
        X, y = common.load_dataset(dataset)
        X = StandardScaler().fit_transform(X)
        X_min = X[y == 1]
        real_spread = pdist(X_min).mean()
        for label, sampler_name in METHODS.items():
            try:
                X_res, y_res = common.make_sampler(sampler_name).fit_resample(X, y)
            except Exception as error:
                print(f"{dataset} {label}: failed ({type(error).__name__})", flush=True)
                continue
            X_res, y_res = np.asarray(X_res), np.asarray(y_res)
            synthetic, is_copy = synthetic_rows(X_min, X_res[y_res == 1])
            if len(synthetic) < 2:
                print(f"{dataset} {label}: no synthetic rows, left out", flush=True)
                continue
            rows.append({"dataset": dataset, "method": label, "n_synthetic": len(synthetic),
                         "duplicate_fraction": float(is_copy.mean()),
                         "diversity_ratio": float(pdist(synthetic).mean() / real_spread),
                         "mmd2": mmd2_unbiased(synthetic, X_min)})
        print(f"{dataset}: done", flush=True)

    common.RESULTS.mkdir(exist_ok=True)
    fields = ["dataset", "method", "n_synthetic", "duplicate_fraction", "diversity_ratio", "mmd2"]
    with open(common.RESULTS / "diversity.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with open(common.RESULTS / "diversity_summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "n_datasets", "duplicate_fraction", "diversity_ratio", "mmd2"])
        for label in METHODS:
            mine = [r for r in rows if r["method"] == label]
            means = [float(np.mean([r[k] for r in mine])) if mine else float("nan")
                     for k in ("duplicate_fraction", "diversity_ratio", "mmd2")]
            writer.writerow([label, len(mine), *means])
            print(f"{label:15s} n={len(mine)} dup={means[0]:.4f} div={means[1]:.4f} mmd2={means[2]:.4f}",
                  flush=True)


if __name__ == "__main__":
    main()

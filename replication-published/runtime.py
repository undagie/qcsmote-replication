"""Table 12: mean oversampling time per dataset, relative to SMOTE.

Reuses the authors' benchmark/run_runtime.py (its VS-SMOTE timing stand-in, its median-of-3 timer and its
sampler settings) and adds SMOTE-Tomek, which the published version reports but the script does not time.
Each sampler runs on the full standardised dataset; a sampler that raises on a dataset is left out of that
dataset's mean, as in the authors' script.

Run it alone, after run_all.py, so other jobs do not slow the timings down.
Writes results/runtime.csv and results/runtime_per_dataset.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import csv  # noqa: E402
import importlib.util  # noqa: E402

import numpy as np  # noqa: E402
from imblearn.combine import SMOTETomek  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import common  # noqa: E402


def load_authors_script():
    path = common.REPO / "benchmark" / "run_runtime.py"
    spec = importlib.util.spec_from_file_location("authors_run_runtime", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    authors = load_authors_script()
    methods = {
        "SMOTE": lambda: authors.SMOTE(random_state=42),
        "K-SMOTE": lambda: authors.KMeansSMOTE(random_state=42, cluster_balance_threshold=0.05),
        "SMOTE-Tomek": lambda: SMOTETomek(random_state=42),
        "VS-SMOTE": lambda: authors.VSSMOTE(random_state=42),
        "QC-SMOTE": lambda: authors.QCSmote(random_state=42),
    }
    times = {m: [] for m in methods}
    rows = []
    for dataset in common.DATASETS:
        X, y = common.load_dataset(dataset)
        X = StandardScaler().fit_transform(X)
        for method, make in methods.items():
            seconds = authors.med_time(make, X, y)
            rows.append({"dataset": dataset, "method": method, "seconds": "" if seconds is None else seconds})
            if seconds is not None:
                times[method].append(seconds)
        print(f"{dataset}: timed", flush=True)

    common.RESULTS.mkdir(exist_ok=True)
    with open(common.RESULTS / "runtime_per_dataset.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "method", "seconds"])
        writer.writeheader()
        writer.writerows(rows)
    base = np.mean(times["SMOTE"])
    with open(common.RESULTS / "runtime.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "mean_seconds", "relative_to_smote", "n_ok"])
        for method, values in times.items():
            mean = float(np.mean(values)) if values else float("nan")
            writer.writerow([method, mean, mean / base, len(values)])
            print(f"{method:12s} {mean:.4f} s  {mean / base:6.2f}x  ({len(values)} datasets)", flush=True)


if __name__ == "__main__":
    main()

"""Check that QCSmoteVariant with every switch off reproduces the official QCSmote exactly, and count how
many folds each switch actually changes.

Uses the first 3 folds of the protocol on all 30 datasets. Exits with status 1 if any fold differs from the
official output, or if a sampler name used by run_all.py cannot be built.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from itertools import islice  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import common  # noqa: E402

SWITCHES = {"no_trust": {"no_trust": True}, "no_allocation": {"no_allocation": True},
            "no_ipq": {"no_ipq": True}, "no_floor": {"no_floor": True},
            "no_duplication": {"no_duplication": True}, "purity_0.9": {"purity_threshold": 0.9}}


def same(a, b):
    return a[0].shape == b[0].shape and np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def main():
    mismatches = 0
    changed = {name: 0 for name in SWITCHES}
    folds = 0
    for dataset in common.DATASETS:
        X, y = common.load_dataset(dataset)
        rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
        for train_idx, _ in islice(rskf.split(X, y), 3):
            X_train = StandardScaler().fit_transform(X[train_idx])
            y_train = y[train_idx]
            official = common.QCSmote(k_neighbors=5, K_bok=3, random_state=42).fit_resample(X_train, y_train)
            if not same(official, common.QCSmoteVariant().fit_resample(X_train, y_train)):
                mismatches += 1
                print(f"MISMATCH {dataset}", flush=True)
            for name, params in SWITCHES.items():
                if not same(official, common.QCSmoteVariant(**params).fit_resample(X_train, y_train)):
                    changed[name] += 1
            folds += 1
        print(f"{dataset}: checked", flush=True)

    print(f"\nfolds checked: {folds}; folds where the default variant differs from official: {mismatches}")
    for name, count in changed.items():
        print(f"  {name:15s} changes {count:3d} of {folds} folds")

    names = ["none", "smote", "bsmote1", "svmsmote", "smotetomek", "ksmote", "smobd", "assembled", "prowsyn",
             "smoteipf", "qc", "qc_k3", "qc_bok10", "qc_os1.5", "qc_pur0.5", "qc_interp", "qc_no_trust"]
    for name in names:
        common.make_sampler(name)
    for clf in ["catboost", "catboost_cw", "brf", "easyens", "rusboost"]:
        common.make_classifier(clf, 1)
    print("all sampler and classifier names build")
    sys.exit(1 if mismatches else 0)


if __name__ == "__main__":
    main()

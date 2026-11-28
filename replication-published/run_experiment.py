"""Run one sampler with one classifier on the paper's datasets under the authors' protocol.

Usage: python -P run_experiment.py <sampler> [--clf catboost] [--set all|high] [--threads N]

Writes results/<clf>__<sampler>.csv with one row per dataset: mean AUC-ROC (from predict_proba), macro F1
and G-mean (from predict) over the 25 folds, mean resampling time per fold, mean number of minority rows
added per fold, the fraction of added rows that copy an original minority row, the number of folds where
the sampler raised and the fold fell back to no resampling, and the number of folds left out because the
classifier itself could not be fit (only RUSBoost without resampling, on a few folds).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402
import csv  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from imblearn.metrics import geometric_mean_score  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import common  # noqa: E402

COLUMNS = ["dataset", "ir", "auc", "f1", "gmean", "seconds", "synthetic_per_fold", "duplicate_fraction",
           "failures", "classifier_failures"]


def evaluate(dataset, sampler_name, clf_name, threads):
    X, y = common.load_dataset(dataset)
    aucs, f1s, gmeans, seconds = [], [], [], []
    added_total = duplicates_total = failures = classifier_failures = 0
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    for train_idx, test_idx in rskf.split(X, y):
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx])
        X_test = scaler.transform(X[test_idx])
        y_train, y_test = y[train_idx], y[test_idx]

        sampler = common.make_sampler(sampler_name)
        X_res, y_res = X_train, y_train
        if sampler is not None:
            start = time.perf_counter()
            try:
                X_res, y_res = sampler.fit_resample(X_train, y_train)
                X_res, y_res = np.asarray(X_res), np.asarray(y_res)
            except Exception as error:  # same fallback as the authors' script
                print(f"  {dataset}: {sampler_name} failed ({type(error).__name__}: {error})", flush=True)
                failures += 1
                X_res, y_res = X_train, y_train
            seconds.append(time.perf_counter() - start)
            added, duplicates = common.synthetic_and_duplicates(X_train[y_train == 1], X_res[y_res == 1])
            added_total += added
            duplicates_total += duplicates

        clf = common.make_classifier(clf_name, threads)
        try:
            clf.fit(X_res, y_res)
        except ValueError as error:
            # RUSBoost raises when its first boosting stump is worse than random; the fold is left out.
            print(f"  {dataset}: {clf_name} could not be fit ({error})", flush=True)
            classifier_failures += 1
            continue
        y_pred = np.asarray(clf.predict(X_test)).ravel().astype(y_test.dtype)
        y_proba = clf.predict_proba(X_test)[:, 1]
        aucs.append(roc_auc_score(y_test, y_proba))
        f1s.append(f1_score(y_test, y_pred, average="macro"))
        gmeans.append(geometric_mean_score(y_test, y_pred))

    n_folds = len(aucs)
    return {
        "dataset": dataset,
        "ir": round(common.imbalance_ratio(y), 4),
        "auc": float(np.mean(aucs)),
        "f1": float(np.mean(f1s)),
        "gmean": float(np.mean(gmeans)),
        "seconds": float(np.mean(seconds)) if seconds else 0.0,
        "synthetic_per_fold": added_total / n_folds,
        "duplicate_fraction": duplicates_total / added_total if added_total else 0.0,
        "failures": failures,
        "classifier_failures": classifier_failures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sampler")
    parser.add_argument("--clf", default="catboost")
    parser.add_argument("--set", default="all", choices=["all", "high"])
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()

    common.RESULTS.mkdir(exist_ok=True)
    out_path = common.RESULTS / f"{args.clf}__{args.sampler}.csv"
    tmp_path = out_path.with_suffix(".csv.tmp")
    started = time.time()
    with open(tmp_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for i, dataset in enumerate(common.dataset_list(args.set), 1):
            writer.writerow(evaluate(dataset, args.sampler, args.clf, args.threads))
            handle.flush()
            print(f"[{i}] {args.clf} {args.sampler} {dataset} done", flush=True)
    os.replace(tmp_path, out_path)
    print(f"wrote {out_path.relative_to(common.ROOT)} in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()

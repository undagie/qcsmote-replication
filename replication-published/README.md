# Replication of the published QC-SMOTE experiments

Paper: P. Upman and S. N. Gowda, "QC-SMOTE", *Neurocomputing* 711 (2027) 135492, available online 29 October 2026.

This folder re-runs the experiments of the published version (Tables 2–12) as far as they can be reproduced.
Code comments, file names and outputs are in English. The results are compared with the printed numbers in
`results/SUMMARY.md`.

## What is reused

- The official QC-SMOTE code, the 30 KEEL files and the Pima cache come from `../replication-benchmark/vendor`, which
  pins them by checksum (run `python -P scripts/01_prepare.py` there first). The plain `qc` sampler is the authors' `QCSmote`, untouched.
- The protocol is the one in the authors' `benchmark/run_catboost_paper_metrics.py`: RepeatedStratifiedKFold(5, 5,
  random_state=42), StandardScaler fit on the training fold, CatBoost(iterations=200, learning_rate=0.1, depth=6,
  random_state=42), AUC-ROC from `predict_proba`, macro F1 and G-mean from `predict`, fallback to no resampling if a
  sampler raises.
- Table 12 reuses the authors' `benchmark/run_runtime.py` (its timer and its VS-SMOTE timing stand-in).

## Extra packages

`smote-variants` 1.0.1 (SMOBD, Assembled-SMOTE, SMOTEWB, ProWSyn, SMOTE-IPF), with `minisom` 2.3.6 and
`metric-learn` 0.7.0, are installed into the folder `vendor/pylib` (about 2 MB), not into the global Python:

```
python -m pip install --no-deps --target vendor/pylib smote-variants==1.0.1 minisom==2.3.6 metric-learn==0.7.0
```

`common.py` puts `vendor/pylib` on the import path. The six multi-class datasets are fetched from OpenML into
`vendor/openml` (about 0.5 MB) on the first run of `multiclass.py`. Neither folder is kept in git.

Environment used: Windows 11, Python 3.11.9, numpy 2.2.6, scikit-learn 1.5.0, imbalanced-learn 0.14.1,
CatBoost 1.2.10.

## Files

| File | Purpose |
|---|---|
| `common.py` | Paths, dataset loading, regimes, sampler and classifier factories, duplicate counting |
| `qc_variants.py` | QC-SMOTE with switches for the ablation, sensitivity and interpolation-only runs |
| `test_variants.py` | Checks that the variant class with all switches off equals the official class |
| `run_experiment.py` | One sampler × one classifier over the datasets → `results/<clf>__<sampler>.csv` |
| `run_all.py` | Job queue for Tables 2, 4, 5, 7 and 11 (skips finished jobs; logs in `results/logs`) |
| `diversity.py` | Table 6 |
| `multiclass.py` | Table 9 |
| `runtime.py` | Table 12 (run alone, after the queue) |
| `compare.py` | Writes `results/SUMMARY.md` against `config/published_numbers.json` |
| `config/published_numbers.json` | Numbers printed in the published paper |

## How to run

All scripts are run with `python -P` from this folder (`-P` keeps the current directory off the import path while
keeping the user site-packages available).

```
python -P test_variants.py
python -P run_all.py --parallel 4 --threads 4
python -P diversity.py
python -P multiclass.py
python -P runtime.py
python -P compare.py
```

Set `PYTHONHASHSEED=0` for full repeatability. CatBoost's thread count does not change its results.

## Interpretations (the paper publishes no code for Tables 4–11)

- **Ablation (Table 4)**: `no_trust` replaces the neighbourhood trust score with a constant 0.5; `no_allocation`
  gives every seed equal weight; `no_ipq` drops the midpoint-purity term of the interpolation-path score; `no_floor`
  switches the purity floor off in best-of-K selection. Four of the seven high-IR datasets are handled by plain
  duplication in every training fold, so these switches can only change the other three.
- **Sensitivity (Table 5)**: k and K are constructor arguments; overshoot is the constructor argument (it only acts
  in the default zone of the official code); "purity" is read as the low-purity duplication threshold used when
  IR < 8 (0.30 by default, matching the paper's default of 0.3). Run names are `qc_k<k>`, `qc_bok<K>`,
  `qc_os<overshoot>` and `qc_pur<threshold>`; K is spelled `bok` because Windows file names ignore case.
- **Interpolation only (Tables 6 and 7)**: all three duplication rules are switched off.
- **Diversity (Table 6)**: diversity ratio = mean pairwise distance among synthetic rows / among real minority rows.
  MMD² follows the paper's stated definition. Support coverage is not computed because the paper gives no formula.
- **Multi-class (Table 9)**: SMOTE and Borderline-SMOTE-1 oversample all non-majority classes and fall back to no
  resampling when a class is too small; QC-SMOTE runs per class against all other classes and keeps its best
  (n_majority − n_c) synthetic rows.
- **RUSBoost (Table 11)**: imbalanced-learn defaults. Without resampling it cannot be fit on 14 of 750 folds (its
  first boosting stump is worse than random and the library raises); those folds are left out and counted in the
  `classifier_failures` column.
- **K-SMOTE**: imbalanced-learn `KMeansSMOTE(cluster_balance_threshold=0.05)`, the setting of the authors' runtime
  script. It reproduces the paper's K-SMOTE duplicate fraction in Table 6 (0.0030).

## Not reproducible here

- Table 2 rows for SMOTE-WE, RSMOTE, SMOTE-CD and VS-SMOTE (no standard implementation; the paper copied them from
  Qiu et al., 2025), CopulaGAN (would need the SDV package, not installed) and NRGBoost (no Windows build).
- Table 10 (the five high-dimensional OpenML datasets are not named).
- Table 6 support coverage (no formula).
- Exact per-dataset equality with the authors' numbers: small CatBoost differences across platforms remain even when
  the training data are identical (see `../replication-benchmark/results/catboost_diagnosis.txt`).

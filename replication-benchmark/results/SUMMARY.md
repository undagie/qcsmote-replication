# QC-SMOTE replication summary

- QC-SMOTE commit: `7fdece814bde7b50bff588075e95b1cc76da85ed`
- Python 3.11.9 on Windows-10-10.0.26300-SP0, 16 logical CPUs
- Packages: numpy 2.2.6, scipy 1.14.1, scikit-learn 1.5.0, imbalanced-learn 0.14.1, pandas 2.3.3, catboost 1.2.10, joblib 1.5.2, threadpoolctl 3.6.0
- Finished (UTC): 2026-11-28T00:17:42+00:00; runs: 2; run from the notebook
- Protocol: the authors' official script, unchanged (stratified 5-fold CV repeated 5 times, StandardScaler, QC-SMOTE k=5 K=3, CatBoost 200 iterations, seed 42)

## 1. Replication vs the results the authors stored in their repo (30 datasets)

| Metric | Authors' mean | Replication mean | Identical datasets | Same to 4 decimals | Largest difference |
|---|---|---|---|---|---|
| AUC-ROC | 0.9309 | 0.9309 | 2/30 | 5/30 | 4.26e-03 (yeast-0-5-6-7-9_vs_4) |
| Macro F1 | 0.8437 | 0.8441 | 3/30 | 3/30 | 9.70e-03 (glass0) |
| G-Mean | 0.8078 | 0.8086 | 3/30 | 4/30 | 1.65e-02 (yeast-0-5-6-7-9_vs_4) |

**Conclusion: the replication is not identical per dataset to the authors' stored results; see comparison_per_dataset.csv and per_dataset_difference.png.**

QC-SMOTE errors or fallbacks in the logs: run_1: 0, run_2: 0.

## 2. Repeatability

Largest difference between runs: 0.00e+00. Results are deterministic on this machine.

## 3. Summary tables: paper (arXiv v1) vs authors' repo vs replication

| Table | Row | Column | Paper | Authors' repo | Replication |
|---|---|---|---|---|---|
| 2 | QC-SMOTE | AUC_Score | 0.9321 | 0.9309 | 0.9309 |
| 2 | QC-SMOTE | AUC_Rank | 1.1667 | 1.1667 | 1.1667 |
| 2 | QC-SMOTE | AUC_Win | 29 | 29 | 29 |
| 2 | QC-SMOTE | F1_Score | 0.8408 | 0.8437 | 0.8441 |
| 2 | QC-SMOTE | F1_Rank | 1.6667 | 2.2667 | 2.3333 |
| 2 | QC-SMOTE | F1_Win | 17 | 16 | 16 |
| 2 | VS-SMOTE | F1_Rank | 1.9000 | 1.8667 | 1.8667 |
| 2 | VS-SMOTE | F1_Win | 11 | 12 | 12 |
| 3 | Mild / QC-SMOTE | F1 | 0.8433 | 0.8433 | 0.8460 |
| 3 | Moderate / QC-SMOTE | F1 | 0.8917 | 0.8917 | 0.8903 |
| 3 | High / QC-SMOTE | F1 | 0.7621 | 0.7621 | 0.7617 |
| 6 | QC-SMOTE vs VS-SMOTE | AUC_p | 1.5e-05 | 1.538e-05 | 1.538e-05 |
| 6 | QC-SMOTE vs VS-SMOTE | F1_p | 0.127 | 0.1274 | 0.08962 |
| 7 | QC-SMOTE | Relative | 39.47 | 39.47 | 46.97 |

- Table 2: replication = repo in 48/54 cells; replication matches the paper in 42/54 cells; repo matches the paper in 43/54 cells.
- Table 3: replication = repo in 12/18 cells; replication matches the paper in 12/18 cells; repo matches the paper in 18/18 cells.
- Table 6: replication = repo in 6/12 cells; replication matches the paper in 6/12 cells; repo matches the paper in 12/12 cells.
- Table 7: replication = repo in 1/8 cells; replication matches the paper in 1/8 cells; repo matches the paper in 8/8 cells.
- The official table builder, run on the authors' CSV, reproduces the tables stored in the repo exactly.
- Table 7 (runtime) depends on the hardware, so only the ratio to SMOTE is meaningful.

## 4. Internal consistency of the paper

Datasets per regime by IR: Mild 11, Moderate 12, High 7. Weighted mean of the paper's Table 3 for QC-SMOTE: AUC 0.9309, Macro F1 0.8437. The paper's Table 2 prints AUC 0.9321 and Macro F1 0.8408. The two tables in the paper **are not consistent with each other**; the paper's Table 3 agrees with the repo numbers.

## 5. Where the differences come from

- Datasets that are only duplicated in all 25 folds (training data certainly identical): yeast-1-2-8-9_vs_7, yeast-1-4-5-8_vs_7, yeast-2_vs_8, yeast5. Those whose results still differ from the repo: yeast-1-2-8-9_vs_7, yeast-1-4-5-8_vs_7, yeast-2_vs_8, yeast5.
- The CatBoost thread count does not change the results.
- So the per-dataset differences come from library versions, most likely CatBoost (catboost 1.2.10 here; the authors' version is not recorded, requirements.txt only says `catboost>=1.0`).

## 6. Limitations

- The paper gives no per-dataset numbers, so per-dataset matching is only possible against the authors' CSV.
- Paper numbers here are from arXiv v1. The published version is compared in ../replication-published; its Tables 3, 8 and 12 equal Tables 3, 6 and 7 here.
- The baseline numbers (SMOTE, VS-SMOTE and others) in Tables 2, 3 and 6 were copied by the authors from the VS-SMOTE paper, not re-run.

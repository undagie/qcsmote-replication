# Replication of the published QC-SMOTE experiments

Paper: Upman & Gowda, Neurocomputing 711 (2027) 135492. Protocol and interpretation notes: README.md.

## Check: QC-SMOTE run equals the earlier replication of the official script

Largest per-dataset difference in AUC or F1 against `replication-benchmark/results/run_1/qc_smote_catboost_metrics.csv` over 30 datasets: 0.00e+00.

## Table 2: all methods under one protocol (CatBoost, 30 datasets)

Wins: datasets where the method has the best score among the methods run here (ties count for each). The published column marks numbers the paper copied from Qiu et al. (2025).

| method | AUC | AUC wins | F1 | F1 wins | published AUC | published F1 | note |
|---|---|---|---|---|---|---|---|
| qc | 0.9309 | 7 | 0.8441 | 5 | 0.9321 | 0.8437 | run by the authors |
| none | 0.9304 | 15 | 0.8388 | 8 | – | 0.7378 | Table 11 |
| smote | 0.9254 | 2 | 0.8403 | 3 | 0.8731 | 0.7579 | copied from Qiu |
| bsmote1 | 0.9280 | 3 | 0.8399 | 5 | 0.8807 | 0.7792 | copied from Qiu |
| ksmote | 0.9282 | 3 | 0.8442 | 3 | 0.8798 | 0.7936 | copied from Qiu |
| smotetomek | 0.9254 | 2 | 0.8400 | 3 | 0.8884 | 0.7874 | run by the authors |
| smobd | 0.9291 | 5 | 0.8404 | 5 | 0.8856 | 0.7879 | run by the authors |
| assembled | 0.9264 | 3 | 0.8398 | 7 | 0.8904 | 0.7952 | run by the authors |
| smotewb | 0.9288 | 2 | 0.8449 | 1 | 0.8689 | 0.7692 | copied from Qiu |

### Table 8 analogue: QC-SMOTE vs each method, two-sided Wilcoxon over 30 datasets, Holm

| QC-SMOTE vs | ΔAUC | Holm p (AUC) | ΔF1 | Holm p (F1) |
|---|---|---|---|---|
| none | +0.0006 | 0.191 | +0.0053 | 0.392 |
| smote | +0.0055 | 0.00484 | +0.0038 | 0.387 |
| bsmote1 | +0.0030 | 0.076 | +0.0041 | 0.272 |
| ksmote | +0.0027 | 0.135 | -0.0001 | 1 |
| smotetomek | +0.0055 | 0.00395 | +0.0041 | 0.251 |
| smobd | +0.0018 | 0.135 | +0.0037 | 0.433 |
| assembled | +0.0045 | 0.0137 | +0.0043 | 0.387 |
| smotewb | +0.0022 | 0.0115 | -0.0008 | 1 |

## Table 3: QC-SMOTE by imbalance regime

| regime | n | AUC | published | F1 | published |
|---|---|---|---|---|---|
| Mild | 11 | 0.9218 | 0.9219 | 0.8460 | 0.8433 |
| Moderate | 12 | 0.9645 | 0.9643 | 0.8903 | 0.8917 |
| High | 7 | 0.8876 | 0.8878 | 0.7617 | 0.7621 |

## Table 4: ablation, macro F1 on the 7 high-IR datasets

Four of the seven datasets (yeast-1-2-8-9_vs_7, yeast-1-4-5-8_vs_7, yeast-2_vs_8, yeast5) are handled by QC-SMOTE's plain duplication rule in every training fold, so the ablated components can only change the other three.

| variant | F1 | published F1 | datasets that differ from qc |
|---|---|---|---|
| qc | 0.7617 | 0.7621 | 0 |
| qc_no_trust | 0.7631 | 0.7211 | 3 |
| qc_no_allocation | 0.7602 | 0.7198 | 3 |
| qc_no_ipq | 0.7602 | 0.7092 | 3 |
| qc_no_floor | 0.7612 | 0.7110 | 2 |

## Table 5: sensitivity (CatBoost, 30 datasets)

Purity is read as the low-purity duplication threshold used when IR < 8 (0.30 by default).

| setting | AUC | published | F1 | published |
|---|---|---|---|---|
| qc_k3 | 0.9307 | 0.9291 | 0.8440 | 0.8411 |
| qc | 0.9309 | 0.9321 | 0.8441 | 0.8437 |
| qc_k10 | 0.9308 | 0.9301 | 0.8446 | 0.8414 |
| qc_k20 | 0.9309 | 0.9250 | 0.8438 | 0.8385 |
| qc_k50 | 0.9309 | 0.9218 | 0.8432 | 0.8321 |
| qc_bok1 | 0.9314 | 0.9105 | 0.8444 | 0.8261 |
| qc_bok5 | 0.9308 | 0.9285 | 0.8439 | 0.8411 |
| qc_bok10 | 0.9301 | 0.9278 | 0.8430 | 0.8389 |
| qc_bok20 | 0.9304 | 0.9115 | 0.8440 | 0.8293 |
| qc_os1 | 0.9309 | 0.9281 | 0.8448 | 0.8413 |
| qc_os1.5 | 0.9307 | 0.9301 | 0.8443 | 0.8431 |
| qc_os1.75 | 0.9309 | 0.9289 | 0.8438 | 0.8435 |
| qc_os2 | 0.9310 | 0.9297 | 0.8436 | 0.8418 |
| qc_pur0.1 | 0.9309 | 0.9117 | 0.8441 | 0.8278 |
| qc_pur0.5 | 0.9309 | 0.9205 | 0.8438 | 0.8339 |
| qc_pur0.7 | 0.9307 | 0.9109 | 0.8432 | 0.8273 |
| qc_pur0.9 | 0.9308 | 0.8951 | 0.8433 | 0.8198 |

## Table 6: diversity of generated samples (7 high-IR datasets, full data)

Each cell: ours (published). Support coverage is not computed (no formula in the paper).

| method | datasets | dup. fraction | diversity ratio | support coverage | MMD² |
|---|---|---|---|---|---|
| ProWSyn | 7 | 0.0388 (0.0002) | 0.7950 (0.8142) | – (0.2007) | 0.0038 (-0.0049) |
| SVM-SMOTE | 7 | 0.0000 (0.0000) | 0.8839 (0.8839) | – (0.0696) | 0.0344 (0.0341) |
| SMOTE | 7 | 0.0008 (0.0008) | 0.8317 (0.8317) | – (0.0857) | -0.0124 (-0.0123) |
| SMOTE-IPF | 7 | 0.0001 (0.0009) | 0.8259 (0.8253) | – (0.0854) | -0.0124 (-0.0120) |
| K-SMOTE | 7 | 0.0030 (0.0030) | 0.6556 (0.6689) | – (0.0282) | 0.1270 (0.1036) |
| QC-SMOTE | 7 | 0.4738 (0.4738) | 0.8202 (0.8188) | – (0.0237) | 0.0080 (0.0079) |
| QC-SMOTE-nodup | 7 | 0.0021 (0.0021) | 0.7125 (0.7104) | – (0.0383) | 0.0543 (0.0543) |

## Table 7: duplicate fraction and interpolation-only QC-SMOTE by regime

| regime | n | dup. fraction | published | QC AUC / F1 | published | interp-only AUC / F1 | published |
|---|---|---|---|---|---|---|---|
| Mild | 11 | 0.0006 | 0.0006 | 0.9218 / 0.8460 | 0.9219 / 0.8433 | 0.9218 / 0.8460 | 0.9219 / 0.8433 |
| Moderate | 12 | 0.2120 | 0.2121 | 0.9645 / 0.8903 | 0.9643 / 0.8917 | 0.9643 / 0.8916 | 0.9644 / 0.8916 |
| High | 7 | 0.6207 | 0.6207 | 0.8876 / 0.7617 | 0.8878 / 0.7621 | 0.8804 / 0.7654 | 0.8811 / 0.7677 |

## Table 9: multi-class macro F1 (6 OpenML datasets)

| method | F1 | published | fallback folds (of 150) |
|---|---|---|---|
| none | 0.7629 | 0.7654 | 0 |
| smote | 0.7650 | 0.7657 | 50 |
| bsmote1 | 0.7638 | 0.7676 | 50 |
| qc | 0.7611 | 0.7878 | 0 |

## Table 10: not replicable

The paper does not name its five high-dimensional OpenML datasets.

## Table 11: macro F1 with other classifiers (30 datasets)

Each cell: ours (published). RUSBoost without resampling cannot be fit on a few folds (its first boosting stump is worse than random, and imbalanced-learn raises); those folds are left out of the dataset's mean.

| classifier | none | SMOTE | QC-SMOTE |
|---|---|---|---|
| catboost | 0.8388 (0.7378) | 0.8403 (0.7579) | 0.8441 (0.8436) |
| catboost_cw | 0.8466 (0.7446) | 0.8403 (0.7783) | 0.8441 (0.8438) |
| brf | 0.8226 (0.7425) | 0.8373 (0.7571) | 0.8379 (0.8379) |
| easyens | 0.7818 (0.7219) | 0.8126 (0.7426) | 0.8201 (0.8200) |
| rusboost | 0.7554 (0.7155, 14 folds left out) | 0.8126 (0.7526) | 0.8201 (0.8199) |

## Table 12: oversampling runtime (30 datasets, full data, median of 3)

VS-SMOTE is the authors' lightweight timing stand-in from their runtime script.

| method | mean s | published | relative | published | datasets |
|---|---|---|---|---|---|
| SMOTE | 0.0019 | 0.0009 | 1.00 | 1.00 | 30 |
| K-SMOTE | 0.0801 | 0.0090 | 42.39 | 9.84 | 30 |
| SMOTE-Tomek | 0.0243 | 0.0098 | 12.85 | 11.36 | 30 |
| VS-SMOTE | 1.4026 | 0.1905 | 742.25 | 208.73 | 30 |
| QC-SMOTE | 0.0908 | 0.0360 | 48.05 | 39.47 | 30 |

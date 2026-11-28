# Part 1: the official QC-SMOTE benchmark, run unchanged

This folder re-runs the QC-SMOTE benchmark with **the authors' official code, unchanged**, and compares the results with:

1. the per-dataset results the authors stored in their repo (`benchmark/qc_smote_catboost_metrics.csv`), and
2. the summary tables of the paper as printed in arXiv:2606.24625v1 (Tables 2, 3, 6 and 7). In the published version
   (*Neurocomputing* 711 (2027) 135492) these are Tables 2, 3, 8 and 12; Tables 3, 8 and 12 carry the same numbers, and
   Table 2 changed (see `../replication-published`).

Code: https://github.com/parthupman/QC-SMOTE (Apache-2.0), pinned at commit `7fdece814bde7b50bff588075e95b1cc76da85ed`.

## What is pinned

| Input | Version used | How it is checked |
|---|---|---|
| QC-SMOTE code | commit `7fdece8…` (23 July 2026) | git blob hash of every file (19 files), recorded in `config/sources.json` |
| 29 KEEL datasets | full dataset files from the official KEEL repository | SHA-256 of every `.dat` file |
| Pima | OpenML `data_id=37`, as in the official code | SHA-256 of the X and y arrays |
| Python and packages | Python 3.11.9, versions in `requirements-lock.txt` | recorded again in `results/environment.json` and `results/pip_freeze.txt` |
| Randomness | seed 42 in the official code, `PYTHONHASHSEED=0` | the benchmark is run twice and compared |

The protocol is the one in the official `benchmark/run_catboost_paper_metrics.py`: stratified 5-fold cross-validation
repeated 5 times (`random_state=42`); `StandardScaler` fitted on the training folds only; QC-SMOTE
`k_neighbors=5, K_bok=3, random_state=42` on the training folds only; CatBoost `iterations=200, learning_rate=0.1,
depth=6, random_state=42`; AUC-ROC, macro F1 and G-mean averaged per dataset.

## How to run

There are two equivalent ways. The third-party code and data are not stored in git; step 1 downloads them (about
3 MB) into `vendor/` and checks every file.

### Option A: scripts (PowerShell, from this folder)

```powershell
python -m pip install -r requirements-lock.txt
python -P scripts/01_prepare.py
python -P scripts/02_run.py --repeat 2
```

`02_run.py` calls `scripts/03_compare.py` at the end. To redo only the comparison, run `python -P scripts/03_compare.py`.
The optional diagnosis is `python -P scripts/04_catboost_diagnosis.py`. `-P` keeps Python from importing modules from
the script folder; it does not change the results.

### Option B: notebook (`replication_qcsmote.ipynb`)

The notebook is self-contained: all download addresses, checksums and paper numbers are embedded, so it does not need
`config/` or `scripts/`. Put it in a working folder, open it in Jupyter or VS Code, change the parameters in the first
code cell if needed (`REPEATS`, `RUN_TABLE7`, `RUN_DIAGNOSIS`, `INSTALL_PACKAGES`), and run all cells. The copy in this
folder contains the output of one full run.

## Outputs

| File | Contents |
|---|---|
| `results/SUMMARY.md` | Replication vs repo, repeatability, replication vs paper, internal consistency of the paper, diagnosis |
| `results/comparison_per_dataset.csv` | 30 datasets × 3 metrics: authors' numbers, replication numbers, differences |
| `results/comparison_tables.csv` | Every cell of Tables 2, 3, 6 and 7: paper, authors' repo, replication |
| `results/per_dataset_difference.png` | Chart of the per-dataset differences between the replication and the authors' CSV |
| `results/catboost_diagnosis.txt` | Where the differences come from: QC-SMOTE branch and CatBoost thread count |
| `results/run_N/` | Per-dataset CSV, tables built by the official script, and logs of each run |
| `results/authors_repo/` | Copy of the authors' stored results, plus the tables rebuilt from their CSV |
| `results/environment.json`, `results/pip_freeze.txt` | Python, packages, operating system, CPU and durations |

The official code reads the KEEL files from `<repo>/../keel_data`, so the data live in `vendor/keel_data` next to
`vendor/QC-SMOTE`. The official scripts write their results inside the repo folder, so the run scripts copy each run's
results to `results/` and then restore the repo files to the authors' versions and verify them again. Log files show
this folder's absolute path as `<folder>`.

## Notes

- The paper gives no per-dataset numbers. Per-dataset matching is only possible against the CSV in the authors' repo.
- The baseline numbers (SMOTE, VS-SMOTE and the others) in Tables 2, 3 and 6 were copied by the authors from the
  VS-SMOTE paper (`data/published_vs_smote_baselines.csv`). This part does not re-run them; `../replication-published`
  does.
- Table 7 depends on the hardware. Only the ratio to SMOTE can be compared, not the seconds. The `VSSMOTE` class in
  `run_runtime.py` is a lightweight version written by the authors for timing, not the original VS-SMOTE.
- newthyroid2: the KEEL zip is called `new-thyroid2.zip`, but it holds `newthyroid2.dat`, the name the official code uses.
- If the KEEL data are used in a publication, KEEL asks for this citation: J. Alcalá-Fdez et al. (2011), "KEEL
  Data-Mining Software Tool: Data Set Repository, Integration of Algorithms and Experimental Analysis Framework",
  *Journal of Multiple-Valued Logic and Soft Computing* 17, 255–287.

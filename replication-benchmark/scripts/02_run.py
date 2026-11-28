"""Step 2: run the official QC-SMOTE benchmark scripts without changing them.

Order of work:
  0. Verify the inputs (calls 01_prepare.py --check, no internet).
  1. Save a copy of the authors' stored results to results/authors_repo/, then
     rebuild Tables 2, 3 and 6 from the authors' CSV with the official script
     (a check of the table builder).
  2. For each run: run benchmark/run_catboost_paper_metrics.py, then
     benchmark/build_paper_tables.py on that run's output.
     Run 1 also runs benchmark/run_runtime.py (Table 7).
  3. Restore the result files inside vendor/QC-SMOTE to the authors' versions,
     record the environment, then run 03_compare.py.

Usage (from the replication-benchmark folder):
  python -P scripts/02_run.py                  one run
  python -P scripts/02_run.py --repeat 2       two runs, to check determinism
  python -P scripts/02_run.py --no-runtime     skip Table 7

Log files replace the absolute path of this folder with "<folder>".
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor"
REPO = VENDOR / "QC-SMOTE"
RESULTS = ROOT / "results"
AUTHORS = RESULTS / "authors_repo"
CFG = json.loads((ROOT / "config" / "sources.json").read_text(encoding="utf-8"))

METRICS_CSV = "benchmark/qc_smote_catboost_metrics.csv"
TABLES = ["results/table2_main.csv", "results/table3_regime.csv", "results/table6_significance.csv"]
RUNTIME_TABLE = "results/table7_runtime.csv"
RESULT_FILES = [METRICS_CSV, *TABLES, RUNTIME_TABLE]
PACKAGES = ["numpy", "scipy", "scikit-learn", "imbalanced-learn", "pandas", "catboost", "joblib", "threadpoolctl"]


def run(script: str, log: Path, workdir: Path, env: dict) -> float:
    workdir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.Popen([sys.executable, "-P", str(REPO / script)], cwd=workdir, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace")
        for line in p.stdout:
            f.write(line.replace(str(ROOT), "<folder>"))
        p.wait()
    duration = time.time() - start
    if p.returncode != 0:
        raise SystemExit(f"FAILED: {script} exited with code {p.returncode}. See {log}")
    return round(duration, 1)


def copy(rel_list, src: Path, dst: Path) -> None:
    for rel in rel_list:
        target = dst / Path(rel).name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, target)


def restore() -> None:
    for rel in RESULT_FILES:
        shutil.copy2(AUTHORS / Path(rel).name, REPO / rel)


def record_environment(durations: dict, repeats: int, runtime: bool) -> None:
    info = {
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "qc_smote_commit": CFG["repo"]["commit"],
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "operating_system": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count(),
        "packages": {p: metadata.version(p) for p in PACKAGES},
        "environment_variables_set": {"PYTHONHASHSEED": "0", "SCIKIT_LEARN_DATA": "vendor/sklearn_data"},
        "runs": repeats,
        "table7_runtime_run": runtime,
        "duration_seconds": durations,
        "run_from": "scripts/02_run.py",
    }
    (RESULTS / "environment.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    frozen = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (RESULTS / "pip_freeze.txt").write_text(frozen, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeat", type=int, default=1, help="number of benchmark runs (default 1)")
    ap.add_argument("--no-runtime", action="store_true", help="skip Table 7 (oversampling runtime)")
    a = ap.parse_args()

    subprocess.run([sys.executable, "-P", str(ROOT / "scripts" / "01_prepare.py"), "--check"], check=True)

    RESULTS.mkdir(exist_ok=True)
    if AUTHORS.exists():
        shutil.rmtree(AUTHORS)
    copy(RESULT_FILES, REPO, AUTHORS)  # already verified identical to the commit by --check

    env = os.environ.copy()
    env.update(PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
               SCIKIT_LEARN_DATA=str(VENDOR / "sklearn_data"))
    durations = {}
    try:
        print("Rebuilding the tables from the authors' CSV ...")
        durations["tables_from_authors_csv"] = run("benchmark/build_paper_tables.py",
                                                   AUTHORS / "tables_log.txt", AUTHORS / "work", env)
        copy(TABLES, REPO, AUTHORS / "rebuilt_tables")
        restore()

        for i in range(1, a.repeat + 1):
            d = RESULTS / f"run_{i}"
            if d.exists():
                shutil.rmtree(d)
            d.mkdir()
            print(f"Run {i}/{a.repeat}: benchmark, 30 datasets x 25 folds (several minutes) ...")
            durations[f"run_{i}_benchmark"] = run("benchmark/run_catboost_paper_metrics.py",
                                                  d / "benchmark_log.txt", d / "work", env)
            copy([METRICS_CSV], REPO, d)
            durations[f"run_{i}_tables"] = run("benchmark/build_paper_tables.py",
                                               d / "tables_log.txt", d / "work", env)
            copy(TABLES, REPO, d / "tables")
            if i == 1 and not a.no_runtime:
                print("Run 1: oversampling runtime (Table 7) ...")
                durations["run_1_runtime"] = run("benchmark/run_runtime.py",
                                                 d / "runtime_log.txt", d / "work", env)
                copy([RUNTIME_TABLE], REPO, d / "tables")
            restore()
            shutil.rmtree(d / "work", ignore_errors=True)
    finally:
        restore()
        shutil.rmtree(AUTHORS / "work", ignore_errors=True)

    record_environment(durations, a.repeat, not a.no_runtime)
    subprocess.run([sys.executable, "-P", str(ROOT / "scripts" / "01_prepare.py"), "--check"], check=True)
    subprocess.run([sys.executable, "-P", str(ROOT / "scripts" / "03_compare.py")], check=True)


if __name__ == "__main__":
    sys.exit(main())

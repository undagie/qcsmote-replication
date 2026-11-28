"""Run every classification experiment of the published paper that can be reproduced, as a job queue.

Usage: python -P run_all.py [--parallel 4] [--threads 4]

Each job is one run_experiment.py call in its own process; its log goes to results/logs. A job whose result
file already exists is skipped, so the queue can be stopped and restarted.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

# (classifier, sampler, dataset set), grouped by the table they feed.
TABLE2 = [("catboost", s, "all") for s in
          ["qc", "none", "smote", "bsmote1", "ksmote", "smotetomek", "smobd", "assembled", "smotewb"]]
TABLE7 = [("catboost", "qc_interp", "all")]
TABLE11 = [(c, s, "all") for c in ["catboost_cw", "brf", "easyens", "rusboost"] for s in ["none", "smote", "qc"]]
TABLE5 = [("catboost", s, "all") for s in
          ["qc_k3", "qc_k10", "qc_k20", "qc_k50", "qc_bok1", "qc_bok5", "qc_bok10", "qc_bok20",
           "qc_os1", "qc_os1.5", "qc_os1.75", "qc_os2", "qc_pur0.1", "qc_pur0.5", "qc_pur0.7", "qc_pur0.9"]]
TABLE4 = [("catboost", s, "high") for s in ["qc_no_trust", "qc_no_allocation", "qc_no_ipq", "qc_no_floor"]]
JOBS = TABLE2 + TABLE7 + TABLE4 + TABLE11 + TABLE5


def run_job(job, threads):
    clf, sampler, which = job
    name = f"{clf}__{sampler}"
    if (RESULTS / f"{name}.csv").exists():
        return f"skip {name}"
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8")
    command = [sys.executable, "-P", str(ROOT / "run_experiment.py"), sampler, "--clf", clf, "--set", which,
               "--threads", str(threads)]
    started = time.time()
    with open(RESULTS / "logs" / f"{name}.log", "w", encoding="utf-8") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
    return f"{'done' if code == 0 else f'FAILED ({code})'} {name} in {time.time() - started:.0f} s"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        for message in pool.map(lambda job: run_job(job, args.threads), JOBS):
            print(f"[{time.time() - started:6.0f} s] {message}", flush=True)
    print(f"all {len(JOBS)} jobs finished in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()

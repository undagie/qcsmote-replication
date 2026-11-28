"""Step 3: compare the replication with the authors' stored results and with the paper.

Inputs:
  results/authors_repo/              results the authors stored at the pinned commit
  results/run_*/                     replication results from 02_run.py
  config/paper_numbers_arxiv_v1.json summary-table numbers printed in the paper (arXiv v1)

Outputs:
  results/comparison_per_dataset.csv
  results/comparison_tables.csv
  results/SUMMARY.md

Usage: python -P scripts/03_compare.py
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
AUTHORS = RESULTS / "authors_repo"
PAPER = json.loads((ROOT / "config" / "paper_numbers_arxiv_v1.json").read_text(encoding="utf-8"))
BASELINES = ROOT / "vendor" / "QC-SMOTE" / "data" / "published_vs_smote_baselines.csv"
METRICS = [("CatBoost_QC_AUC", "AUC-ROC"), ("CatBoost_QC_F1", "Macro F1"), ("CatBoost_QC_GMean", "G-Mean")]
IDENTICAL = 1e-12


def read(p: Path) -> list:
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def per_dataset(p: Path) -> dict:
    return {r["Dataset"]: {k: float(r[k]) for k, _ in METRICS} for r in read(p)}


def same_4dp(a: float, b: float) -> bool:
    return f"{a:.4f}" == f"{b:.4f}"


def matches_print(value: float, printed: float, decimals: int = None) -> bool:
    """True if 'value' rounded to the precision of the printed number 'printed' gives the same number."""
    if decimals is not None:
        return f"{value:.{decimals}f}" == f"{printed:.{decimals}f}"
    s = repr(printed)
    mantissa = re.sub(r"e.*$", "", s).replace("-", "").replace(".", "").lstrip("0")
    sig = max(1, len(mantissa))
    return float(f"{value:.{sig}g}") == float(f"{printed:.{sig}g}")


def table_csv(p: Path, key: str) -> dict:
    return {r[key]: r for r in read(p)}


def main() -> None:
    runs_dirs = sorted(RESULTS.glob("run_*"), key=lambda p: int(p.name.split("_")[1]))
    if not runs_dirs:
        raise SystemExit("No results/run_* yet. Run 02_run.py first.")
    r1 = runs_dirs[0]
    repo = per_dataset(AUTHORS / "qc_smote_catboost_metrics.csv")
    runs = [per_dataset(u / "qc_smote_catboost_metrics.csv") for u in runs_dirs]
    ir = {}
    for r in read(BASELINES):
        ir.setdefault(r["Dataset"], float(r["IR"]))

    # ---------- per dataset ----------
    if list(repo) != list(runs[0]):
        raise SystemExit("The replication's dataset list or order differs from the authors' CSV")
    rows = []
    for ds in repo:
        b = {"Dataset": ds, "IR": ir.get(ds, "")}
        for k, label in METRICS:
            b[f"{label} authors"] = repo[ds][k]
            b[f"{label} replication"] = runs[0][ds][k]
            b[f"{label} difference"] = runs[0][ds][k] - repo[ds][k]
            if len(runs) > 1:
                b[f"{label} run2 - run1"] = runs[1][ds][k] - runs[0][ds][k]
        rows.append(b)
    with open(RESULTS / "comparison_per_dataset.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    ds_summary = []
    for k, label in METRICS:
        diff = [runs[0][d][k] - repo[d][k] for d in repo]
        ds_summary.append({
            "metric": label,
            "max": max(abs(x) for x in diff),
            "identical": sum(abs(x) <= IDENTICAL for x in diff),
            "same4": sum(same_4dp(runs[0][d][k], repo[d][k]) for d in repo),
            "mean_authors": sum(repo[d][k] for d in repo) / len(repo),
            "mean_replication": sum(runs[0][d][k] for d in repo) / len(repo),
            "worst": max(repo, key=lambda d: abs(runs[0][d][k] - repo[d][k])),
        })
    between_runs = None
    if len(runs) > 1:
        between_runs = max(abs(runs[i][d][k] - runs[0][d][k])
                           for i in range(1, len(runs)) for d in repo for k, _ in METRICS)

    # ---------- summary tables ----------
    t_rows = []

    def add(table, row, column, paper, repo_v, repl_v, decimals=None):
        printed = "" if paper is None else (f"{paper:.{decimals}f}" if decimals is not None else f"{paper:g}")
        t_rows.append({
            "Table": table, "Row": row, "Column": column,
            "Paper arXiv v1": printed, "Authors repo": repo_v, "Replication": repl_v,
            "Replication = repo": "yes" if repl_v == repo_v else "no",
            "Replication matches paper": ("" if paper is None else
                                          ("yes" if matches_print(float(repl_v), paper, decimals) else "no")),
            "Repo matches paper": ("" if paper is None else
                                   ("yes" if matches_print(float(repo_v), paper, decimals) else "no")),
        })

    a2 = table_csv(AUTHORS / "table2_main.csv", "Method")
    p2 = table_csv(r1 / "tables" / "table2_main.csv", "Method")
    for m, values in PAPER["table2"].items():
        for j, col in enumerate(PAPER["table2_columns"]):
            dec = 0 if col.endswith("Win") else 4
            add("2", m, col, values[j], a2[m][col], p2[m][col], dec)

    a3 = {(r["Regime"], r["Method"]): r for r in read(AUTHORS / "table3_regime.csv")}
    p3 = {(r["Regime"], r["Method"]): r for r in read(r1 / "tables" / "table3_regime.csv")}
    for reg, content in PAPER["table3"].items():
        for m, values in content.items():
            for j, col in enumerate(PAPER["table3_columns"]):
                add("3", f"{reg} / {m}", col, values[j], a3[(reg, m)][col], p3[(reg, m)][col], 4)

    a6 = table_csv(AUTHORS / "table6_significance.csv", "Comparison")
    p6 = table_csv(r1 / "tables" / "table6_significance.csv", "Comparison")
    for m, values in PAPER["table6"].items():
        key = f"QC-SMOTE vs {m}"
        for j, col in enumerate(PAPER["table6_columns"]):
            add("6", key, col, values[j], a6[key][col], p6[key][col])

    t7 = r1 / "tables" / "table7_runtime.csv"
    if t7.exists():
        a7 = table_csv(AUTHORS / "table7_runtime.csv", "Method")
        p7 = table_csv(t7, "Method")
        for m, values in PAPER["table7"].items():
            for j, col in enumerate(PAPER["table7_columns"]):
                dec = 2 if col == "Relative" else 4
                add("7", m, col, values[j], a7[m][col], p7[m][col], dec)

    # tables rebuilt from the authors' CSV must equal the tables stored in the repo
    builder_ok = all(
        (AUTHORS / "rebuilt_tables" / n).read_text(encoding="utf-8").splitlines()
        == (AUTHORS / n).read_text(encoding="utf-8").splitlines()
        for n in ("table2_main.csv", "table3_regime.csv", "table6_significance.csv"))

    with open(RESULTS / "comparison_tables.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(t_rows[0]))
        w.writeheader()
        w.writerows(t_rows)

    # ---------- internal consistency of the paper: Table 3 vs Table 2 ----------
    bounds = {"Mild": lambda x: x < 5, "Moderate": lambda x: 5 <= x < 15, "High": lambda x: x >= 15}
    counts = {reg: sum(f(v) for v in ir.values()) for reg, f in bounds.items()}
    total = sum(counts.values())
    weighted = {col: sum(PAPER["table3"][reg]["QC-SMOTE"][j] * counts[reg] for reg in counts) / total
                for j, col in enumerate(PAPER["table3_columns"])}

    # ---------- logs: any fallback or error? ----------
    errors = {}
    for u in runs_dirs:
        text = (u / "benchmark_log.txt").read_text(encoding="utf-8", errors="replace")
        errors[u.name] = len(re.findall(r"Error in QCSmote|Error loading dataset", text))

    environment = json.loads((RESULTS / "environment.json").read_text(encoding="utf-8")) \
        if (RESULTS / "environment.json").exists() else {}

    write_summary(ds_summary, between_runs, len(runs), t_rows, builder_ok, counts, weighted, errors, environment)
    print((RESULTS / "SUMMARY.md").read_text(encoding="utf-8"))


def f4(x) -> str:
    return f"{float(x):.4f}"


def write_summary(ds_summary, between_runs, n_runs, t_rows, builder_ok, counts, weighted, errors, env) -> None:
    def find(table, row, column):
        return next(r for r in t_rows if r["Table"] == table and r["Row"] == row and r["Column"] == column)

    all_identical = all(r["identical"] == 30 for r in ds_summary)
    L = []
    L.append("# QC-SMOTE replication summary\n")
    if env:
        L.append(f"- QC-SMOTE commit: `{env.get('qc_smote_commit')}`")
        L.append(f"- Python {env.get('python')} on {env.get('operating_system')}, {env.get('logical_cpus')} logical CPUs")
        L.append("- Packages: " + ", ".join(f"{k} {v}" for k, v in env.get("packages", {}).items()))
        L.append(f"- Finished (UTC): {env.get('finished_utc')}; runs: {n_runs}; run from {env.get('run_from')}")
    L.append("- Protocol: the authors' official script, unchanged (stratified 5-fold CV repeated 5 times, "
             "StandardScaler, QC-SMOTE k=5 K=3, CatBoost 200 iterations, seed 42)\n")

    L.append("## 1. Replication vs the results the authors stored in their repo (30 datasets)\n")
    L.append("| Metric | Authors' mean | Replication mean | Identical datasets | Same to 4 decimals | Largest difference |")
    L.append("|---|---|---|---|---|---|")
    for r in ds_summary:
        L.append(f"| {r['metric']} | {f4(r['mean_authors'])} | {f4(r['mean_replication'])} | {r['identical']}/30 | "
                 f"{r['same4']}/30 | {r['max']:.2e} ({r['worst']}) |")
    L.append("")
    if all_identical:
        L.append("**Conclusion: the replication is identical to the authors' stored results for all three metrics "
                 "on all 30 datasets.**\n")
    else:
        L.append("**Conclusion: the replication is not identical per dataset to the authors' stored results; see "
                 "comparison_per_dataset.csv for the datasets that differ.**\n")
    L.append("QC-SMOTE errors or fallbacks in the logs: " + ", ".join(f"{k}: {v}" for k, v in errors.items()) + ".\n")

    if between_runs is not None:
        L.append("## 2. Repeatability\n")
        L.append(f"Largest difference between runs over all datasets and metrics: {between_runs:.2e}. "
                 + ("Results are deterministic on this machine." if between_runs <= IDENTICAL
                    else "Results are not fully deterministic on this machine."))
        L.append("")

    L.append("## 3. Summary tables: paper (arXiv v1) vs authors' repo vs replication\n")
    L.append("| Table | Row | Column | Paper | Authors' repo | Replication |")
    L.append("|---|---|---|---|---|---|")
    chosen = [("2", "QC-SMOTE", "AUC_Score"), ("2", "QC-SMOTE", "AUC_Rank"), ("2", "QC-SMOTE", "AUC_Win"),
              ("2", "QC-SMOTE", "F1_Score"), ("2", "QC-SMOTE", "F1_Rank"), ("2", "QC-SMOTE", "F1_Win"),
              ("2", "VS-SMOTE", "F1_Rank"), ("2", "VS-SMOTE", "F1_Win"),
              ("3", "Mild / QC-SMOTE", "F1"), ("3", "Moderate / QC-SMOTE", "F1"), ("3", "High / QC-SMOTE", "F1"),
              ("6", "QC-SMOTE vs VS-SMOTE", "AUC_p"), ("6", "QC-SMOTE vs VS-SMOTE", "F1_p"),
              ("7", "QC-SMOTE", "Relative")]
    for t, b, k in chosen:
        try:
            r = find(t, b, k)
        except StopIteration:
            continue
        L.append(f"| {t} | {b} | {k} | {r['Paper arXiv v1']} | {r['Authors repo']} | {r['Replication']} |")
    L.append("")
    for t in ("2", "3", "6", "7"):
        sub = [r for r in t_rows if r["Table"] == t]
        if not sub:
            continue
        L.append(f"- Table {t}: replication = repo in {sum(r['Replication = repo'] == 'yes' for r in sub)}/{len(sub)} cells; "
                 f"replication matches the paper in {sum(r['Replication matches paper'] == 'yes' for r in sub)}/{len(sub)} cells; "
                 f"repo matches the paper in {sum(r['Repo matches paper'] == 'yes' for r in sub)}/{len(sub)} cells.")
    L.append(f"- The official table builder, run on the authors' CSV, "
             f"{'reproduces the tables stored in the repo exactly' if builder_ok else 'does NOT reproduce the tables stored in the repo'}.")
    L.append("- Table 7 (runtime) depends on the hardware, so only the ratio to SMOTE is meaningful.\n")

    L.append("## 4. Internal consistency of the paper\n")
    L.append(f"Datasets per regime by IR: Mild {counts['Mild']}, Moderate {counts['Moderate']}, High {counts['High']}.")
    p2 = PAPER["table2"]["QC-SMOTE"]
    L.append(f"Weighted mean of the paper's Table 3 for QC-SMOTE: AUC {f4(weighted['AUC'])}, Macro F1 {f4(weighted['F1'])}. "
             f"The paper's Table 2 prints AUC {f4(p2[0])} and Macro F1 {f4(p2[3])}.")
    differs = not (same_4dp(weighted["AUC"], p2[0]) and same_4dp(weighted["F1"], p2[3]))
    L.append("The two tables in the paper " + ("**are not consistent with each other**; the paper's Table 3 agrees with "
                                               "the repo numbers." if differs else "are consistent.") + "\n")

    L.append("## 5. Limitations\n")
    L.append("- The paper gives no per-dataset numbers, so per-dataset matching is only possible against the authors' CSV.")
    L.append("- Paper numbers here are from arXiv v1. The published version is compared in ../replication-published; "
             "its Tables 3, 8 and 12 equal Tables 3, 6 and 7 here.")
    L.append("- The baseline numbers (SMOTE, VS-SMOTE and others) in Tables 2, 3 and 6 were copied by the authors from "
             "the VS-SMOTE paper, not re-run.")
    (RESULTS / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

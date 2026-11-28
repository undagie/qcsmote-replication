"""Compare our results with the numbers printed in the published paper and write results/SUMMARY.md.

Reads the CSV files written by run_all.py, diversity.py, multiclass.py and runtime.py, and the published
numbers in config/published_numbers.json. Sections whose result files are missing are marked as not run.
Means are taken over datasets, as in the paper.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import csv  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

import common  # noqa: E402

PUBLISHED = json.loads((common.ROOT / "config" / "published_numbers.json").read_text(encoding="utf-8"))
OFFICIAL_RUN = common.REPLICATION / "results" / "run_1" / "qc_smote_catboost_metrics.csv"
TABLE2_METHODS = [("qc", "QC-SMOTE"), ("none", None), ("smote", "SMOTE"), ("bsmote1", "B-SMOTE1"),
                  ("ksmote", "K-SMOTE"), ("smotetomek", "SMOTETomek"), ("smobd", "SMOBD"),
                  ("assembled", "Assembled-SMOTE"), ("smotewb", "SMOTEWB")]


def read_csv(path):
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def result(clf, sampler):
    """Per-dataset rows of one run as {dataset: row with float values}, or None if not run."""
    rows = read_csv(common.RESULTS / f"{clf}__{sampler}.csv")
    if rows is None:
        return None
    return {r["dataset"]: {k: (v if k == "dataset" else float(v)) for k, v in r.items()} for r in rows}


def mean(rows, key, datasets=None):
    datasets = datasets or list(rows)
    return float(np.mean([rows[d][key] for d in datasets]))


def fmt(value, digits=4):
    return "–" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value:.{digits}f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def holm(pvalues):
    """Holm step-down adjustment, written as in the authors' build_paper_tables.py."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    adjusted, previous = {}, 0.0
    for i, (name, p) in enumerate(items):
        previous = max(previous, min(1.0, (len(items) - i) * p))
        adjusted[name] = previous
    return adjusted


def regimes():
    groups = {"Mild": [], "Moderate": [], "High": []}
    for d in common.DATASETS:
        groups[common.regime(common.imbalance_ratio(common.load_dataset(d)[1]))].append(d)
    return groups


def section_check(out):
    ours, official = result("catboost", "qc"), read_csv(OFFICIAL_RUN)
    out.append("## Check: QC-SMOTE run equals the earlier replication of the official script\n")
    if ours is None or official is None:
        out.append("Not run yet.\n")
        return
    diffs = [max(abs(ours[r["Dataset"]]["auc"] - float(r["CatBoost_QC_AUC"])),
                 abs(ours[r["Dataset"]]["f1"] - float(r["CatBoost_QC_F1"]))) for r in official]
    out.append(f"Largest per-dataset difference in AUC or F1 against `{OFFICIAL_RUN.relative_to(common.ROOT.parent).as_posix()}`"
               f" over {len(diffs)} datasets: {max(diffs):.2e}.\n")


def section_table2(out, runs):
    out.append("## Table 2: all methods under one protocol (CatBoost, 30 datasets)\n")
    out.append("Wins: datasets where the method has the best score among the methods run here (ties count for "
               "each). The published column marks numbers the paper copied from Qiu et al. (2025).\n")
    ran = [(s, p) for s, p in TABLE2_METHODS if runs.get(s)]
    best = {k: {d: max(runs[s][d][k] for s, _ in ran) for d in common.DATASETS} for k in ("auc", "f1")}
    rows = []
    for sampler, name in TABLE2_METHODS:
        r = runs.get(sampler)
        if r is None:
            rows.append([sampler, "not run", "", "", "", "", "", ""])
            continue
        wins = {k: sum(r[d][k] == best[k][d] for d in common.DATASETS) for k in ("auc", "f1")}
        pub = PUBLISHED["table2"].get(name) if name else None
        if sampler == "none":
            pub_auc, pub_f1, source = None, PUBLISHED["table11_f1"]["catboost"][0], "Table 11"
        elif pub:
            pub_auc, pub_f1 = pub["values"][0], pub["values"][2]
            source = "copied from Qiu" if pub["copied_from_qiu"] else "run by the authors"
        else:
            pub_auc = pub_f1 = None
            source = ""
        failures = int(sum(r[d]["failures"] for d in common.DATASETS))
        rows.append([sampler, fmt(mean(r, "auc")), wins["auc"], fmt(mean(r, "f1")), wins["f1"],
                     fmt(pub_auc), fmt(pub_f1), f"{source}; fallback folds {failures}" if failures else source])
    out.append(table(["method", "AUC", "AUC wins", "F1", "F1 wins", "published AUC", "published F1", "note"],
                     rows) + "\n")

    qc = runs.get("qc")
    if qc is None:
        return
    out.append("### Table 8 analogue: QC-SMOTE vs each method, two-sided Wilcoxon over 30 datasets, Holm\n")
    raw = {k: {} for k in ("auc", "f1")}
    for sampler, _ in ran:
        if sampler == "qc":
            continue
        for k in raw:
            a = [qc[d][k] for d in common.DATASETS]
            b = [runs[sampler][d][k] for d in common.DATASETS]
            try:
                raw[k][sampler] = wilcoxon(a, b).pvalue
            except ValueError:
                raw[k][sampler] = 1.0
    adjusted = {k: holm(v) for k, v in raw.items()}
    rows = []
    for sampler, _ in ran:
        if sampler == "qc":
            continue
        rows.append([sampler,
                     f"{mean(qc, 'auc') - mean(runs[sampler], 'auc'):+.4f}", f"{adjusted['auc'][sampler]:.3g}",
                     f"{mean(qc, 'f1') - mean(runs[sampler], 'f1'):+.4f}", f"{adjusted['f1'][sampler]:.3g}"])
    out.append(table(["QC-SMOTE vs", "ΔAUC", "Holm p (AUC)", "ΔF1", "Holm p (F1)"], rows) + "\n")


def section_table3(out, runs, groups):
    qc = runs.get("qc")
    out.append("## Table 3: QC-SMOTE by imbalance regime\n")
    if qc is None:
        out.append("Not run yet.\n")
        return
    rows = [[g, len(ds), fmt(mean(qc, "auc", ds)), fmt(PUBLISHED["table3_qc"][g][0]),
             fmt(mean(qc, "f1", ds)), fmt(PUBLISHED["table3_qc"][g][1])] for g, ds in groups.items()]
    out.append(table(["regime", "n", "AUC", "published", "F1", "published"], rows) + "\n")


def section_table4(out, runs, groups):
    out.append("## Table 4: ablation, macro F1 on the 7 high-IR datasets\n")
    out.append("Four of the seven datasets (yeast-1-2-8-9_vs_7, yeast-1-4-5-8_vs_7, yeast-2_vs_8, yeast5) are "
               "handled by QC-SMOTE's plain duplication rule in every training fold, so the ablated components "
               "can only change the other three.\n")
    high = groups["High"]
    rows = []
    for sampler in ["qc", "qc_no_trust", "qc_no_allocation", "qc_no_ipq", "qc_no_floor"]:
        r = runs.get(sampler) or result("catboost", sampler)
        published = PUBLISHED["table4_f1_high_ir"][sampler]
        if r is None:
            rows.append([sampler, "not run", fmt(published), ""])
            continue
        changed = sum(abs(r[d]["f1"] - runs["qc"][d]["f1"]) > 1e-12 for d in high) if runs.get("qc") else ""
        rows.append([sampler, fmt(mean(r, "f1", high)), fmt(published), changed])
    out.append(table(["variant", "F1", "published F1", "datasets that differ from qc"], rows) + "\n")


def section_table5(out, runs):
    out.append("## Table 5: sensitivity (CatBoost, 30 datasets)\n")
    out.append("Purity is read as the low-purity duplication threshold used when IR < 8 (0.30 by default).\n")
    rows = []
    for sampler, published in PUBLISHED["table5"].items():
        if sampler == "columns":
            continue
        r = runs.get(sampler) or result("catboost", sampler)
        rows.append([sampler, fmt(mean(r, "auc")) if r else "not run", fmt(published[0]),
                     fmt(mean(r, "f1")) if r else "", fmt(published[1])])
    out.append(table(["setting", "AUC", "published", "F1", "published"], rows) + "\n")


def section_table7(out, runs, groups):
    out.append("## Table 7: duplicate fraction and interpolation-only QC-SMOTE by regime\n")
    qc, interp = runs.get("qc"), result("catboost", "qc_interp")
    if qc is None or interp is None:
        out.append("Not run yet.\n")
        return
    rows = []
    for g, ds in groups.items():
        p = PUBLISHED["table7"][g]
        rows.append([g, len(ds), fmt(mean(qc, "duplicate_fraction", ds)), fmt(p[1]),
                     f"{fmt(mean(qc, 'auc', ds))} / {fmt(mean(qc, 'f1', ds))}", f"{fmt(p[2])} / {fmt(p[3])}",
                     f"{fmt(mean(interp, 'auc', ds))} / {fmt(mean(interp, 'f1', ds))}", f"{fmt(p[4])} / {fmt(p[5])}"])
    out.append(table(["regime", "n", "dup. fraction", "published", "QC AUC / F1", "published",
                      "interp-only AUC / F1", "published"], rows) + "\n")


def section_table11(out):
    out.append("## Table 11: macro F1 with other classifiers (30 datasets)\n")
    rows = []
    for clf, published in PUBLISHED["table11_f1"].items():
        if clf == "columns":
            continue
        cells = [clf]
        for sampler, pub in zip(["none", "smote", "qc"], published):
            r = result(clf, sampler)
            if r is None:
                cells.append(f"not run ({fmt(pub)})")
                continue
            left_out = int(sum(row.get("classifier_failures", 0) for row in r.values()))
            note = f", {left_out} folds left out" if left_out else ""
            cells.append(f"{fmt(mean(r, 'f1'))} ({fmt(pub)}{note})")
        rows.append(cells)
    out.append("Each cell: ours (published). RUSBoost without resampling cannot be fit on a few folds (its first "
               "boosting stump is worse than random, and imbalanced-learn raises); those folds are left out of "
               "the dataset's mean.\n\n" + table(["classifier", "none", "SMOTE", "QC-SMOTE"], rows) + "\n")


def section_table6(out):
    out.append("## Table 6: diversity of generated samples (7 high-IR datasets, full data)\n")
    rows = read_csv(common.RESULTS / "diversity_summary.csv")
    if rows is None:
        out.append("Not run yet.\n")
        return
    lines = []
    for r in rows:
        p = PUBLISHED["table6"][r["method"]]
        lines.append([r["method"], r["n_datasets"], f"{fmt(float(r['duplicate_fraction']))} ({fmt(p[0])})",
                      f"{fmt(float(r['diversity_ratio']))} ({fmt(p[1])})", f"– ({fmt(p[2])})",
                      f"{fmt(float(r['mmd2']))} ({fmt(p[3])})"])
    out.append("Each cell: ours (published). Support coverage is not computed (no formula in the paper).\n\n"
               + table(["method", "datasets", "dup. fraction", "diversity ratio", "support coverage", "MMD²"],
                       lines) + "\n")


def section_table9(out):
    out.append("## Table 9: multi-class macro F1 (6 OpenML datasets)\n")
    rows = read_csv(common.RESULTS / "multiclass.csv")
    if rows is None:
        out.append("Not run yet.\n")
        return
    lines = []
    for method, published in PUBLISHED["table9_multiclass_f1"].items():
        mine = [r for r in rows if r["method"] == method]
        fallbacks = sum(int(r["fallback_folds"]) for r in mine)
        lines.append([method, fmt(float(np.mean([float(r["f1"]) for r in mine]))), fmt(published), fallbacks])
    out.append(table(["method", "F1", "published", "fallback folds (of 150)"], lines) + "\n")


def section_table12(out):
    out.append("## Table 12: oversampling runtime (30 datasets, full data, median of 3)\n")
    rows = read_csv(common.RESULTS / "runtime.csv")
    if rows is None:
        out.append("Not run yet.\n")
        return
    lines = []
    for r in rows:
        p = PUBLISHED["table12_runtime"].get(r["method"], [None, None])
        lines.append([r["method"], f"{float(r['mean_seconds']):.4f}", fmt(p[0]),
                      f"{float(r['relative_to_smote']):.2f}", fmt(p[1], 2), r["n_ok"]])
    out.append("VS-SMOTE is the authors' lightweight timing stand-in from their runtime script.\n\n"
               + table(["method", "mean s", "published", "relative", "published", "datasets"], lines) + "\n")


def main():
    runs = {s: result("catboost", s) for s, _ in TABLE2_METHODS}
    groups = regimes()
    out = ["# Replication of the published QC-SMOTE experiments\n",
           "Paper: Upman & Gowda, Neurocomputing 711 (2027) 135492. Protocol and interpretation notes: README.md.\n"]
    section_check(out)
    section_table2(out, runs)
    section_table3(out, runs, groups)
    section_table4(out, runs, groups)
    section_table5(out, runs)
    section_table6(out)
    section_table7(out, runs, groups)
    section_table9(out)
    out.append("## Table 10: not replicable\n\nThe paper does not name its five high-dimensional OpenML datasets.\n")
    section_table11(out)
    section_table12(out)
    text = "\n".join(out)
    (common.RESULTS / "SUMMARY.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

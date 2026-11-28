"""Shared setup for the replication of the published QC-SMOTE experiments.

Paper: Upman & Gowda, Neurocomputing 711 (2027) 135492.
Protocol (same as the authors' benchmark/run_catboost_paper_metrics.py): RepeatedStratifiedKFold(5, 5,
random_state=42), StandardScaler fit on the training fold, sampler on the scaled training fold, classifier
scored on the untouched test fold. If a sampler raises, the fold is trained without resampling, as in the
authors' script.

The official QC-SMOTE code, the KEEL files and the Pima cache are reused from ../replication-benchmark, which
pins them by checksum. smote-variants, minisom and metric-learn are installed in vendor/pylib only, so the
global Python environment is untouched.
"""
import logging
import os
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPLICATION = ROOT.parent / "replication-benchmark"
REPO = REPLICATION / "vendor" / "QC-SMOTE"
KEEL = REPLICATION / "vendor" / "keel_data"
RESULTS = ROOT / "results"
os.environ.setdefault("SCIKIT_LEARN_DATA", str(REPLICATION / "vendor" / "sklearn_data"))
for path in (ROOT / "vendor" / "pylib", REPO, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

warnings.filterwarnings("ignore")

from qc_smote import QCSmote  # noqa: E402
from qc_smote._utils import load_keel, load_pima  # noqa: E402
from qc_variants import QCSmoteVariant  # noqa: E402

# D1-D30 in the paper's order.
DATASETS = ["ecoli1", "ecoli2", "ecoli3", "ecoli4", "glass-0-1-2-3_vs_4-5-6", "glass0", "glass1", "glass6",
            "newthyroid2", "page-blocks-1-3_vs_4", "page-blocks0", "pima", "segment0", "shuttle-c0-vs-c4",
            "vehicle0", "vehicle1", "vehicle2", "vehicle3", "vowel0", "wisconsin", "yeast-0-5-6-7-9_vs_4",
            "yeast-1-2-8-9_vs_7", "yeast-1-4-5-8_vs_7", "yeast-1_vs_7", "yeast-2_vs_4", "yeast-2_vs_8",
            "yeast1", "yeast3", "yeast4", "yeast5"]


def load_dataset(name):
    """Return X, y with the minority class as 1, using the authors' loaders."""
    if name == "pima":
        return load_pima()
    return load_keel(name, str(KEEL))


def imbalance_ratio(y):
    counts = Counter(y)
    return max(counts.values()) / min(counts.values())


def regime(ir):
    """IR regimes of the paper: Mild < 5, Moderate 5-15, High >= 15."""
    if ir < 5:
        return "Mild"
    if ir < 15:
        return "Moderate"
    return "High"


def dataset_list(which="all"):
    if which == "all":
        return list(DATASETS)
    if which == "high":
        return [d for d in DATASETS if regime(imbalance_ratio(load_dataset(d)[1])) == "High"]
    raise ValueError(f"unknown dataset set: {which}")


class SmoteVariants:
    """Adapter that gives a smote_variants oversampler the imblearn fit_resample interface."""

    def __init__(self, class_name, **params):
        self.class_name = class_name
        self.params = params

    def fit_resample(self, X, y):
        import smote_variants as sv
        # The package sets its logger to DEBUG on import, so it is quietened after the import.
        logging.getLogger("smote_variants").setLevel(logging.CRITICAL)
        sampler = getattr(sv, self.class_name)(random_state=42, **self.params)
        return sampler.sample(np.asarray(X, dtype=np.float64), np.asarray(y))


# QC-SMOTE variants by name; the plain "qc" uses the official class, untouched.
_QC_SWITCHES = {"qc_no_trust": "no_trust", "qc_no_allocation": "no_allocation", "qc_no_ipq": "no_ipq",
                "qc_no_floor": "no_floor", "qc_interp": "no_duplication"}


def _qc_sampler(name):
    if name == "qc":
        return QCSmote(k_neighbors=5, K_bok=3, random_state=42)
    if name in _QC_SWITCHES:
        return QCSmoteVariant(**{_QC_SWITCHES[name]: True})
    # K is spelled "bok" in names because Windows file names ignore case (qc_K10 and qc_k10 would collide).
    for prefix, key, cast in (("qc_pur", "purity_threshold", float), ("qc_os", "overshoot", float),
                              ("qc_bok", "K_bok", int), ("qc_k", "k_neighbors", int)):
        if name.startswith(prefix):
            return QCSmoteVariant(**{key: cast(name[len(prefix):])})
    raise ValueError(f"unknown QC-SMOTE variant: {name}")


def make_sampler(name):
    """Return a fresh sampler for one training fold, or None for no resampling."""
    if name == "none":
        return None
    if name.startswith("qc"):
        return _qc_sampler(name)
    from imblearn.combine import SMOTETomek
    from imblearn.over_sampling import SMOTE, SVMSMOTE, BorderlineSMOTE, KMeansSMOTE
    imblearn_samplers = {
        "smote": lambda: SMOTE(k_neighbors=5, random_state=42),
        "bsmote1": lambda: BorderlineSMOTE(kind="borderline-1", k_neighbors=5, random_state=42),
        "svmsmote": lambda: SVMSMOTE(k_neighbors=5, random_state=42),
        "smotetomek": lambda: SMOTETomek(random_state=42),
        # The setting of the authors' runtime script; it also reproduces the paper's K-SMOTE duplicate
        # fraction in Table 6 (0.0030).
        "ksmote": lambda: KMeansSMOTE(random_state=42, cluster_balance_threshold=0.05),
    }
    if name in imblearn_samplers:
        return imblearn_samplers[name]()
    smote_variants_classes = {"smobd": "SMOBD", "assembled": "Assembled_SMOTE", "prowsyn": "ProWSyn",
                              "smoteipf": "SMOTE_IPF", "smotewb": "SMOTEWB"}
    if name in smote_variants_classes:
        return SmoteVariants(smote_variants_classes[name])
    raise ValueError(f"unknown sampler: {name}")


def make_classifier(name, threads=None):
    """Classifiers of Table 11; "catboost" is the main one with the authors' fixed hyperparameters."""
    if name in ("catboost", "catboost_cw"):
        from catboost import CatBoostClassifier
        params = dict(iterations=200, learning_rate=0.1, depth=6, verbose=0, random_state=42,
                      allow_writing_files=False)
        if threads:
            params["thread_count"] = threads
        if name == "catboost_cw":
            params["auto_class_weights"] = "Balanced"
        return CatBoostClassifier(**params)
    if name == "brf":
        from imblearn.ensemble import BalancedRandomForestClassifier
        return BalancedRandomForestClassifier(random_state=42, n_jobs=threads)
    if name == "easyens":
        from imblearn.ensemble import EasyEnsembleClassifier
        return EasyEnsembleClassifier(random_state=42, n_jobs=threads)
    if name == "rusboost":
        from imblearn.ensemble import RUSBoostClassifier
        return RUSBoostClassifier(random_state=42)
    raise ValueError(f"unknown classifier: {name}")


def synthetic_and_duplicates(X_min_before, X_min_after):
    """Count minority rows added by a sampler and how many of them copy an original minority row.

    Rows are compared as exact bytes, as a multiset, so samplers that drop original rows (SMOTE-IPF,
    SMOTE-Tomek) are handled: a row counts as added only beyond its original multiplicity.
    """
    def rows(X):
        X = np.ascontiguousarray(X, dtype=np.float64)
        return Counter(X.view(np.dtype((np.void, X.dtype.itemsize * X.shape[1]))).ravel().tolist())

    before, after = rows(X_min_before), rows(X_min_after)
    added = duplicates = 0
    for row, count in after.items():
        extra = count - before.get(row, 0)
        if extra > 0:
            added += extra
            if row in before:
                duplicates += extra
    return added, duplicates

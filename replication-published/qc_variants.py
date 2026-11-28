"""QC-SMOTE variants for the ablation (Table 4), sensitivity (Table 5) and interpolation-only (Table 7) runs.

The authors' repository has no code for these tables, so each switch below is our reading of the paper's
description, mapped onto the official source:

- no_trust: the neighbourhood trust score is replaced by a constant 0.5 for every seed.
- no_allocation: seeds get equal weight before the synthetic budget is split (the zero-weight rule for
  noise seeds is dropped too).
- no_ipq: the interpolation-path quality score keeps the safe level and clearance terms but drops the
  midpoint purity term.
- no_floor: the purity floor passed to best-of-K selection is switched off by raising its IR threshold to
  infinity (zone classification keeps the original threshold).
- no_duplication: all three duplication rules are switched off (low-purity injection, duplicate mixing,
  and plain duplication for high IR with a small minority), leaving interpolation only.
- purity_threshold: the low-purity injection threshold used when IR < 8 (0.30 by default).

The variant class patches the source of ``QCSmote._generate`` and recompiles it in the module's own
namespace. With every switch off, ``QCSmoteVariant`` must give exactly the same output as ``QCSmote``;
test_variants.py checks this.
"""
import inspect
import math
import textwrap

from qc_smote import QCSmote
from qc_smote import _qc_smote as _official

# (switch, original text, replacement). Each original text must occur exactly once in _generate.
_PATCHES = [
    ("no_trust",
     "        nts = (safe_level + density_norm + isolation_norm) / 3.0\n",
     "        nts = (safe_level + density_norm + isolation_norm) / 3.0\n"
     "        if self.no_trust:\n"
     "            nts = np.full(n_min, 0.5)\n"),
    ("no_allocation",
     "        w_sum = weights.sum()\n",
     "        if self.no_allocation:\n"
     "            weights = np.ones(n_min)\n"
     "        w_sum = weights.sum()\n"),
    ("no_ipq",
     "safe_level[j] * mid_purity[idx] * clearance_score[idx]",
     "safe_level[j] * (1.0 if self.no_ipq else mid_purity[idx]) * clearance_score[idx]"),
    ("no_floor",
     "self._PURITY_FLOOR_IR_MIN, self._PURITY_FLOOR_MIN, self._PURITY_FLOOR_BASE,",
     "(math.inf if self.no_floor else self._PURITY_FLOOR_IR_MIN), self._PURITY_FLOOR_MIN, "
     "self._PURITY_FLOOR_BASE,"),
    ("no_duplication",
     "low_pur_mask = sel_pur < dup_thresh",
     "low_pur_mask = (sel_pur < dup_thresh) & (not self.no_duplication)"),
]


def _build_patched_generate():
    source = inspect.getsource(QCSmote._generate)
    for name, original, replacement in _PATCHES:
        count = source.count(original)
        if count != 1:
            raise RuntimeError(f"patch {name}: expected one match in QCSmote._generate, found {count}")
        source = source.replace(original, replacement)
    namespace = dict(vars(_official))
    namespace["math"] = math
    exec(compile(textwrap.dedent(source), "<qc_variants._generate>", "exec"), namespace)
    return namespace["_generate"]


class QCSmoteVariant(QCSmote):
    """QCSmote with switches that turn single components off (see the module docstring)."""

    _generate = _build_patched_generate()

    def __init__(self, k_neighbors=5, K_bok=3, overshoot=1.25, random_state=42, no_trust=False,
                 no_allocation=False, no_ipq=False, no_floor=False, no_duplication=False,
                 purity_threshold=None):
        super().__init__(k_neighbors=k_neighbors, K_bok=K_bok, overshoot=overshoot,
                         random_state=random_state)
        self.no_trust = no_trust
        self.no_allocation = no_allocation
        self.no_ipq = no_ipq
        self.no_floor = no_floor
        self.no_duplication = no_duplication
        if no_duplication:
            # Duplicate mixing and the high-IR small-minority shortcut are gated by these constants.
            self._DUP_MIX_PUR_GATE = math.inf
            self._HIGH_IR_DUP_IR_MIN = math.inf
        if purity_threshold is not None:
            self._DUP_INJECT_THRESH = purity_threshold

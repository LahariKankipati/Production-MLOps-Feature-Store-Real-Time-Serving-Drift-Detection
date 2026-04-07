"""
calculator.py — PSI and KL Divergence drift calculators.

TWO METRICS, TWO PURPOSES:

PSI (Population Stability Index) — for CATEGORICAL features
    Measures how much a categorical distribution has shifted.
    PSI = Σ (actual% - expected%) × ln(actual% / expected%)
    Thresholds: < 0.1 stable, 0.1–0.2 moderate, >= 0.2 significant

KL Divergence — for NUMERICAL features
    Symmetric KL divergence using direct histogram binning.
    Both baseline and current are binned using the SAME baseline edges,
    then extended to cover out-of-range values via extra edge bins.
    KL(P||Q) = Σ P(x) × log(P(x) / Q(x))
    Thresholds: < 0.1 stable, 0.1–0.25 moderate, >= 0.25 significant
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from loguru import logger


# ── Thresholds ─────────────────────────────────────────────────────────────────

PSI_MODERATE = 0.1
PSI_HIGH = 0.2

KL_MODERATE = 0.1
KL_HIGH = 0.25

EPSILON = 1e-10


# ── PSI Calculator ─────────────────────────────────────────────────────────────

class PSICalculator:
    """Population Stability Index for categorical features."""

    def compute(
        self,
        baseline_dist: Dict[str, float],
        current_counts: Dict[str, int],
    ) -> Tuple[float, str]:
        if not current_counts:
            return 0.0, "none"

        total_current = sum(current_counts.values())
        if total_current == 0:
            return 0.0, "none"

        all_categories = set(baseline_dist.keys()) | set(current_counts.keys())

        psi = 0.0
        for cat in all_categories:
            expected = baseline_dist.get(cat, EPSILON)
            actual_count = current_counts.get(cat, 0)
            actual = actual_count / total_current
            expected = max(expected, EPSILON)
            actual = max(actual, EPSILON)
            psi += (actual - expected) * math.log(actual / expected)

        return round(psi, 6), self._alert_level(psi)

    def _alert_level(self, psi: float) -> str:
        if psi >= PSI_HIGH:
            return "high"
        elif psi >= PSI_MODERATE:
            return "moderate"
        return "none"


# ── KL Divergence Calculator ───────────────────────────────────────────────────

class KLDivergenceCalculator:
    """
    Symmetric KL Divergence for numerical features.

    Uses EXTENDED baseline bins: takes the original baseline histogram
    edges and adds two extra buckets on each side to capture out-of-range
    current values (e.g. 3x inflation). Both distributions are binned on
    this extended grid, then compared directly — no sample reconstruction.

    WHY NO RECONSTRUCTION?
    Reconstructing baseline from histogram midpoints creates an artificially
    smooth distribution. Comparing that against any real random sample
    (even from the same distribution) produces high KL due to shape mismatch,
    not real drift. Direct histogram comparison is stable and low-FP.
    """

    N_EXTRA_BINS = 3  # extra bins added outside baseline range on each side

    def compute(
        self,
        baseline_bins: List[float],
        baseline_freq: List[float],
        current_values: List[float],
    ) -> Tuple[float, str]:
        if not current_values or len(current_values) < 30:
            return 0.0, "none"

        bins = np.array(baseline_bins, dtype=float)
        baseline_freq_arr = np.array(baseline_freq, dtype=float)
        current_arr = np.array(current_values, dtype=float)

        bin_width = (bins[-1] - bins[0]) / max(len(bins) - 1, 1)
        if bin_width <= 0:
            return 0.0, "none"

        # Extend bins to cover out-of-range current values
        left_ext = np.array([
            bins[0] - bin_width * i
            for i in range(self.N_EXTRA_BINS, 0, -1)
        ])
        right_ext = np.array([
            bins[-1] + bin_width * i
            for i in range(1, self.N_EXTRA_BINS + 1)
        ])
        extended_bins = np.concatenate([left_ext, bins, right_ext])

        # Extend baseline freq with zero-weight extra bins
        extra_zeros = np.zeros(self.N_EXTRA_BINS)
        p_counts = np.concatenate([extra_zeros, baseline_freq_arr, extra_zeros])

        # Bin current values on extended grid
        q_counts, _ = np.histogram(current_arr, bins=extended_bins)
        q_counts = q_counts.astype(float)

        # Normalize
        p = p_counts / max(p_counts.sum(), EPSILON)
        q = q_counts / max(q_counts.sum(), EPSILON)

        # Smooth zeros
        p = np.where(p < EPSILON, EPSILON, p)
        q = np.where(q < EPSILON, EPSILON, q)

        # Re-normalize after smoothing
        p = p / p.sum()
        q = q / q.sum()

        # Symmetric KL
        kl_pq = np.sum(p * np.log(p / q))
        kl_qp = np.sum(q * np.log(q / p))
        symmetric_kl = float((kl_pq + kl_qp) / 2)

        # Clip numerical noise
        symmetric_kl = max(0.0, symmetric_kl)

        return round(symmetric_kl, 6), self._alert_level(symmetric_kl)

    def _alert_level(self, kl: float) -> str:
        if kl >= KL_HIGH:
            return "high"
        elif kl >= KL_MODERATE:
            return "moderate"
        return "none"


# ── Baseline loader ────────────────────────────────────────────────────────────

class BaselineStore:
    """Loads and caches the training baseline distributions."""

    def __init__(self, baseline_path: str = "data/baselines/training_baseline.json"):
        self.path = Path(baseline_path)
        self._baseline: Optional[dict] = None

    def load(self) -> dict:
        if self._baseline is None:
            if not self.path.exists():
                raise FileNotFoundError(
                    f"Baseline not found at {self.path}. "
                    "Run: python -m serving.train first."
                )
            with open(self.path) as f:
                self._baseline = json.load(f)
            logger.info(f"Loaded baseline: {len(self._baseline)} features")
        return self._baseline

    def get_feature(self, feature_name: str) -> Optional[dict]:
        return self.load().get(feature_name)

    def get_numerical_features(self) -> List[str]:
        return [k for k, v in self.load().items() if v.get("type") == "numerical"]

    def get_categorical_features(self) -> List[str]:
        return [k for k, v in self.load().items() if v.get("type") == "categorical"]

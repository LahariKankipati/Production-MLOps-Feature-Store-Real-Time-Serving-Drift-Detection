"""
detector.py — Drift detection engine.

Runs every hour (or on demand):
    1. Fetch recent feature values from PostgreSQL (last N snapshots)
    2. Compare each feature's distribution vs training baseline
    3. Compute PSI (categorical) or KL divergence (numerical)
    4. Store scores in drift_scores table
    5. Fire alerts if thresholds exceeded

Alert pipeline:
    score > 0.1  → log WARNING
    score > 0.2  → log CRITICAL + set retraining flag
    score > 0.25 → trigger retraining flag in PostgreSQL

Usage:
    # Run once
    python -m drift.detector

    # Run continuously (hourly)
    python -m drift.detector --continuous
"""

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from loguru import logger
from sqlalchemy import create_engine, text

from drift.calculator import (
    PSICalculator,
    KLDivergenceCalculator,
    BaselineStore,
    PSI_MODERATE,
    PSI_HIGH,
    KL_MODERATE,
    KL_HIGH,
)


# ── Data classes ───────────────────────────────────────────────────────────────

@dataclass
class DriftResult:
    feature_name: str
    drift_metric: str        # 'psi' or 'kl_divergence'
    score: float
    alert_level: str         # 'none' / 'moderate' / 'high'
    threshold_moderate: float
    threshold_high: float
    sample_count: int
    window_start: datetime
    window_end: datetime
    is_alert: bool = field(init=False)

    def __post_init__(self):
        self.is_alert = self.alert_level in ("moderate", "high")

    @property
    def threshold(self) -> float:
        return self.threshold_high


@dataclass
class DriftReport:
    computed_at: datetime
    window_hours: int
    total_features: int
    features_with_drift: int
    high_drift_features: List[str]
    moderate_drift_features: List[str]
    results: List[DriftResult]
    retraining_recommended: bool

    def summary(self) -> str:
        lines = [
            f"\n{'─'*55}",
            f"  Drift Report — {self.computed_at.strftime('%Y-%m-%d %H:%M')}",
            f"{'─'*55}",
            f"  Window:        last {self.window_hours}h",
            f"  Features:      {self.total_features} evaluated",
            f"  Drifting:      {self.features_with_drift} ({self.features_with_drift/max(self.total_features,1)*100:.0f}%)",
        ]
        if self.high_drift_features:
            lines.append(f"  HIGH drift:    {', '.join(self.high_drift_features)}")
        if self.moderate_drift_features:
            lines.append(f"  Moderate drift: {', '.join(self.moderate_drift_features)}")
        if self.retraining_recommended:
            lines.append(f"  ⚠  RETRAINING RECOMMENDED")
        lines.append(f"{'─'*55}")
        return "\n".join(lines)


# ── Drift Detector ─────────────────────────────────────────────────────────────

class DriftDetector:
    """
    Computes drift scores for all features against the training baseline.

    Data source: PostgreSQL feature_snapshots table
    (written by the feature pipeline on every transaction)
    """

    def __init__(
        self,
        window_hours: int = 1,
        min_samples: int = 50,
        postgres_url: str = None,
    ):
        self.window_hours = window_hours
        self.min_samples = min_samples

        url = postgres_url or os.getenv(
            "POSTGRES_URL",
            "postgresql://featurestore:featurestore@localhost:5432/featurestore"
        )
        self.engine = create_engine(url)
        self.baseline = BaselineStore()
        self.psi_calc = PSICalculator()
        self.kl_calc = KLDivergenceCalculator()

    def run(self, as_of: Optional[datetime] = None) -> DriftReport:
        """
        Run drift detection for all features.
        Returns a full DriftReport with per-feature scores.
        """
        now = as_of or datetime.now()
        window_start = now - timedelta(hours=self.window_hours)

        logger.info(
            f"Running drift detection: "
            f"{window_start.strftime('%H:%M')} → {now.strftime('%H:%M')}"
        )

        baseline = self.baseline.load()
        results = []

        # ── Numerical features (KL divergence) ────────────────────────────
        for feature_name in self.baseline.get_numerical_features():
            feat_baseline = baseline[feature_name]
            values = self._fetch_numerical_values(
                feature_name, window_start, now
            )

            if len(values) < self.min_samples:
                logger.debug(
                    f"Skipping {feature_name}: only {len(values)} samples "
                    f"(need {self.min_samples})"
                )
                continue

            score, alert = self.kl_calc.compute(
                baseline_bins=feat_baseline["histogram"]["bins"],
                baseline_freq=feat_baseline["histogram"]["freq"],
                current_values=values,
            )

            result = DriftResult(
                feature_name=feature_name,
                drift_metric="kl_divergence",
                score=score,
                alert_level=alert,
                threshold_moderate=KL_MODERATE,
                threshold_high=KL_HIGH,
                sample_count=len(values),
                window_start=window_start,
                window_end=now,
            )
            results.append(result)

        # ── Categorical features (PSI) ─────────────────────────────────────
        for feature_name in self.baseline.get_categorical_features():
            feat_baseline = baseline[feature_name]
            counts = self._fetch_categorical_counts(
                feature_name, window_start, now
            )

            total = sum(counts.values())
            if total < self.min_samples:
                logger.debug(
                    f"Skipping {feature_name}: only {total} samples"
                )
                continue

            score, alert = self.psi_calc.compute(
                baseline_dist=feat_baseline["distribution"],
                current_counts=counts,
            )

            result = DriftResult(
                feature_name=feature_name,
                drift_metric="psi",
                score=score,
                alert_level=alert,
                threshold_moderate=PSI_MODERATE,
                threshold_high=PSI_HIGH,
                sample_count=total,
                window_start=window_start,
                window_end=now,
            )
            results.append(result)

        # ── Store results ──────────────────────────────────────────────────
        self._store_results(results)
        self._fire_alerts(results)

        # ── Build report ───────────────────────────────────────────────────
        high = [r.feature_name for r in results if r.alert_level == "high"]
        moderate = [r.feature_name for r in results if r.alert_level == "moderate"]
        drifting = [r for r in results if r.is_alert]

        report = DriftReport(
            computed_at=now,
            window_hours=self.window_hours,
            total_features=len(results),
            features_with_drift=len(drifting),
            high_drift_features=high,
            moderate_drift_features=moderate,
            results=results,
            retraining_recommended=len(high) > 0,
        )

        logger.info(
            f"Drift scan complete: {len(results)} features, "
            f"{len(drifting)} drifting, {len(high)} high"
        )

        return report

    # ── Data fetchers ──────────────────────────────────────────────────────────

    def _fetch_numerical_values(
        self,
        feature_name: str,
        since: datetime,
        until: datetime,
    ) -> List[float]:
        """Fetch recent numerical feature values from PostgreSQL."""
        with self.engine.connect() as conn:
            result = conn.execute(text("""
                SELECT feature_value
                FROM feature_snapshots
                WHERE feature_name = :name
                  AND valid_from >= :since
                  AND valid_from < :until
                  AND feature_value IS NOT NULL
                ORDER BY valid_from DESC
                LIMIT 10000
            """), {"name": feature_name, "since": since, "until": until})
            return [float(row[0]) for row in result.fetchall()]

    def _fetch_categorical_counts(
        self,
        feature_name: str,
        since: datetime,
        until: datetime,
    ) -> Dict[str, int]:
        """Fetch categorical value counts from PostgreSQL."""
        with self.engine.connect() as conn:
            result = conn.execute(text("""
                SELECT feature_str, COUNT(*) as cnt
                FROM feature_snapshots
                WHERE feature_name = :name
                  AND valid_from >= :since
                  AND valid_from < :until
                  AND feature_str IS NOT NULL
                GROUP BY feature_str
            """), {"name": feature_name, "since": since, "until": until})
            return {row[0]: int(row[1]) for row in result.fetchall()}

    # ── Storage and alerts ─────────────────────────────────────────────────────

    def _store_results(self, results: List[DriftResult]) -> None:
        """Store all drift scores in PostgreSQL."""
        if not results:
            return
        rows = [
            {
                "feature_name": r.feature_name,
                "drift_metric": r.drift_metric,
                "score": r.score,
                "threshold": r.threshold,
                "is_alert": r.is_alert,
                "window_start": r.window_start,
                "window_end": r.window_end,
                "sample_count": r.sample_count,
            }
            for r in results
        ]
        with self.engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO drift_scores
                    (feature_name, drift_metric, score, threshold,
                     is_alert, window_start, window_end, sample_count)
                VALUES
                    (:feature_name, :drift_metric, :score, :threshold,
                     :is_alert, :window_start, :window_end, :sample_count)
            """), rows)
        logger.debug(f"Stored {len(rows)} drift scores to PostgreSQL")

    def _fire_alerts(self, results: List[DriftResult]) -> None:
        """Log alerts based on drift thresholds."""
        for r in results:
            if r.alert_level == "high":
                logger.critical(
                    f"HIGH DRIFT — {r.feature_name} | "
                    f"{r.drift_metric.upper()}={r.score:.4f} "
                    f"(threshold={r.threshold_high}) | "
                    f"samples={r.sample_count} | "
                    f"⚠ RETRAINING RECOMMENDED"
                )
            elif r.alert_level == "moderate":
                logger.warning(
                    f"MODERATE DRIFT — {r.feature_name} | "
                    f"{r.drift_metric.upper()}={r.score:.4f} "
                    f"(threshold={r.threshold_moderate}) | "
                    f"samples={r.sample_count}"
                )


# ── Drift simulator ────────────────────────────────────────────────────────────

class DriftSimulator:
    """
    Injects artificial drift into the feature store for testing.

    Simulates 3 drift scenarios:
        1. Gradual shift  — amounts slowly increase over time
        2. Sudden shift   — overnight category distribution changes
        3. Seasonal shift — time-of-day patterns shift

    Used in W5 benchmarks to measure hours-to-detect.
    """

    def __init__(self, postgres_url: str = None):
        url = postgres_url or os.getenv(
            "POSTGRES_URL",
            "postgresql://featurestore:featurestore@localhost:5432/featurestore"
        )
        self.engine = create_engine(url)

    def inject_category_drift(
        self,
        n_snapshots: int = 500,
        drifted_dist: Optional[Dict[str, float]] = None,
    ) -> None:
        """
        Inject categorical drift: replace merchant_category distribution
        with a shifted version (simulates post-holiday spending shift).
        """
        if drifted_dist is None:
            # Simulate: online_retail dominates, grocery drops
            drifted_dist = {
                "online_retail": 0.45,
                "streaming": 0.20,
                "grocery": 0.10,
                "restaurant": 0.08,
                "gas_station": 0.05,
                "retail": 0.07,
                "pharmacy": 0.05,
            }

        import random
        import numpy as np
        categories = list(drifted_dist.keys())
        probs = list(drifted_dist.values())
        total = sum(probs)
        probs = [p / total for p in probs]

        now = datetime.now()
        rows = []
        for i in range(n_snapshots):
            cat = np.random.choice(categories, p=probs)
            ts = now - timedelta(minutes=random.randint(0, 55))
            rows.append({
                "entity_id": f"user_{random.randint(0, 999):05d}",
                "entity_type": "user",
                "feature_name": "merchant_category",
                "feature_value": None,
                "feature_str": cat,
                "computed_at": ts,
                "valid_from": ts,
            })

        with self.engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO feature_snapshots
                    (entity_id, entity_type, feature_name, feature_value,
                     feature_str, computed_at, valid_from)
                VALUES
                    (:entity_id, :entity_type, :feature_name, :feature_value,
                     :feature_str, :computed_at, :valid_from)
            """), rows)

        logger.info(
            f"Injected {n_snapshots} drifted merchant_category snapshots "
            f"(distribution: {drifted_dist})"
        )

    def inject_amount_drift(
        self,
        n_snapshots: int = 500,
        multiplier: float = 3.0,
    ) -> None:
        """
        Inject numerical drift: inflate transaction amounts.
        Simulates fraud wave or inflation-driven spending shift.
        """
        import random
        import numpy as np

        now = datetime.now()
        rows = []

        # Baseline mean ~100, drifted mean ~300
        for i in range(n_snapshots):
            ts = now - timedelta(minutes=random.randint(0, 55))
            drifted_amount = float(np.random.lognormal(
                mean=math.log(100 * multiplier), sigma=0.8
            ))

            for feature_name, value in [
                ("current_amount", drifted_amount),
                ("current_amount_log", math.log1p(drifted_amount)),
                ("amt_mean_1h", drifted_amount * 0.9),
                ("amt_mean_24h", drifted_amount * 0.85),
            ]:
                rows.append({
                    "entity_id": f"user_{random.randint(0, 999):05d}",
                    "entity_type": "user",
                    "feature_name": feature_name,
                    "feature_value": value,
                    "feature_str": None,
                    "computed_at": ts,
                    "valid_from": ts,
                })

        with self.engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO feature_snapshots
                    (entity_id, entity_type, feature_name, feature_value,
                     feature_str, computed_at, valid_from)
                VALUES
                    (:entity_id, :entity_type, :feature_name, :feature_value,
                     :feature_str, :computed_at, :valid_from)
            """), rows)

        logger.info(
            f"Injected {n_snapshots} amount-drifted snapshots "
            f"(multiplier={multiplier}x)"
        )


import math


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    from dotenv import load_dotenv
    load_dotenv()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--continuous", action="store_true",
        help="Run continuously every hour"
    )
    parser.add_argument(
        "--window", type=int, default=1,
        help="Window size in hours (default: 1)"
    )
    parser.add_argument(
        "--min-samples", type=int, default=30,
        help="Minimum samples required (default: 30)"
    )
    args = parser.parse_args()

    detector = DriftDetector(
        window_hours=args.window,
        min_samples=args.min_samples,
    )

    if args.continuous:
        logger.info("Running drift detection continuously (every hour)...")
        while True:
            report = detector.run()
            print(report.summary())
            logger.info("Sleeping 1 hour until next scan...")
            time.sleep(3600)
    else:
        report = detector.run()
        print(report.summary())

        if report.results:
            print(f"\n  Per-feature scores (top 10 by score):")
            print(f"  {'Feature':<30} {'Metric':<15} {'Score':>8}  {'Alert'}")
            print(f"  {'─'*30} {'─'*15} {'─'*8}  {'─'*10}")
            sorted_results = sorted(
                report.results, key=lambda r: r.score, reverse=True
            )[:10]
            for r in sorted_results:
                alert_str = {
                    "high": "⚠ HIGH",
                    "moderate": "~ moderate",
                    "none": "  ok",
                }.get(r.alert_level, "")
                print(
                    f"  {r.feature_name:<30} {r.drift_metric:<15} "
                    f"{r.score:>8.4f}  {alert_str}"
                )
        else:
            print("\n  No features had enough samples for drift detection.")
            print("  Run the pipeline first: python -m feature_store.pipeline")

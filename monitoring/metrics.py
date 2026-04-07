"""
metrics.py — Prometheus metrics definitions for the ML Feature Store.

Exposes custom metrics from FastAPI that Prometheus scrapes every 15s.
Grafana then visualizes these metrics in dashboards.

Metrics exposed:
    feature_freshness_seconds     — age of feature vectors in Redis
    prediction_latency_seconds    — end-to-end prediction latency histogram
    fraud_score_histogram         — distribution of fraud scores
    feature_drift_score           — current PSI/KL score per feature
    model_prediction_total        — counter: total predictions by result
    redis_feature_keys_total      — gauge: number of feature keys in Redis
    feature_pipeline_processed    — counter: transactions processed

Usage:
    # In api.py (already wired in):
    from monitoring.metrics import MetricsCollector
    collector = MetricsCollector()
    collector.record_prediction(fraud_score=0.83, latency_ms=4.2, is_fraud=True)
"""

import time
from typing import Optional

from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    Summary,
    REGISTRY,
    generate_latest,
    CONTENT_TYPE_LATEST,
)
from loguru import logger


# ── Metric definitions ─────────────────────────────────────────────────────────

# Prediction latency — histogram with fine-grained buckets for sub-50ms tracking
PREDICTION_LATENCY = Histogram(
    "ml_prediction_latency_seconds",
    "End-to-end prediction latency in seconds",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0],
)

# Fraud score distribution — how is the model scoring transactions?
FRAUD_SCORE = Histogram(
    "ml_fraud_score",
    "Distribution of fraud scores from the model",
    buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

# Prediction counter — fraud vs normal
PREDICTION_COUNTER = Counter(
    "ml_predictions_total",
    "Total predictions made",
    ["result"],   # labels: 'fraud' or 'normal'
)

# Feature freshness — how stale are the Redis feature vectors?
FEATURE_FRESHNESS = Gauge(
    "ml_feature_freshness_seconds",
    "Age of the oldest feature vector in seconds",
)

# Redis key count
REDIS_KEYS = Gauge(
    "ml_redis_feature_keys_total",
    "Total number of feature keys currently in Redis",
)

# Redis memory
REDIS_MEMORY_MB = Gauge(
    "ml_redis_memory_mb",
    "Redis memory usage in MB",
)

# Drift scores — one gauge per feature, updated by drift detector
DRIFT_SCORE = Gauge(
    "ml_feature_drift_score",
    "Current drift score for a feature",
    ["feature_name", "metric"],   # labels
)

# Drift alerts — 1 if currently drifting, 0 if stable
DRIFT_ALERT = Gauge(
    "ml_feature_drift_alert",
    "1 if feature is currently drifting above threshold, 0 if stable",
    ["feature_name"],
)

# Pipeline throughput
PIPELINE_PROCESSED = Counter(
    "ml_pipeline_transactions_total",
    "Total transactions processed by the feature pipeline",
)

# Model confidence distribution
CONFIDENCE_COUNTER = Counter(
    "ml_prediction_confidence_total",
    "Predictions by confidence level",
    ["confidence"],   # labels: 'high', 'medium', 'low'
)

# Feature retrieval latency (Redis read)
FEATURE_RETRIEVAL_LATENCY = Histogram(
    "ml_feature_retrieval_latency_seconds",
    "Latency for fetching features from Redis",
    buckets=[0.0001, 0.0005, 0.001, 0.005, 0.01, 0.025, 0.05],
)


# ── Metrics collector ──────────────────────────────────────────────────────────

class MetricsCollector:
    """
    Convenience wrapper around Prometheus metrics.
    Called from api.py on each prediction and from
    the background drift updater.
    """

    def record_prediction(
        self,
        fraud_score: float,
        latency_ms: float,
        is_fraud: bool,
        confidence: str = "medium",
    ) -> None:
        """Record a completed prediction."""
        PREDICTION_LATENCY.observe(latency_ms / 1000)
        FRAUD_SCORE.observe(fraud_score)
        PREDICTION_COUNTER.labels(result="fraud" if is_fraud else "normal").inc()
        CONFIDENCE_COUNTER.labels(confidence=confidence).inc()

    def record_feature_retrieval(self, latency_ms: float) -> None:
        """Record Redis feature fetch latency."""
        FEATURE_RETRIEVAL_LATENCY.observe(latency_ms / 1000)

    def update_redis_stats(self, n_keys: int, memory_mb: float) -> None:
        """Update Redis health gauges."""
        REDIS_KEYS.set(n_keys)
        REDIS_MEMORY_MB.set(memory_mb)

    def update_drift_score(
        self,
        feature_name: str,
        metric: str,
        score: float,
        is_alert: bool,
    ) -> None:
        """Push a drift score to Prometheus."""
        DRIFT_SCORE.labels(
            feature_name=feature_name,
            metric=metric,
        ).set(score)
        DRIFT_ALERT.labels(feature_name=feature_name).set(1.0 if is_alert else 0.0)

    def update_feature_freshness(self, age_seconds: float) -> None:
        """Update oldest feature vector age."""
        FEATURE_FRESHNESS.set(age_seconds)

    def record_pipeline_batch(self, n_processed: int) -> None:
        """Increment pipeline transaction counter."""
        PIPELINE_PROCESSED.inc(n_processed)


# ── Background metrics updater ─────────────────────────────────────────────────

class BackgroundMetricsUpdater:
    """
    Runs in a background thread to keep Prometheus gauges fresh.
    Updates Redis stats and drift scores every 60 seconds.
    """

    def __init__(
        self,
        online_store,
        collector: MetricsCollector,
        interval_seconds: int = 60,
    ):
        self.online_store = online_store
        self.collector = collector
        self.interval = interval_seconds
        self._running = False
        self._thread = None

    def start(self) -> None:
        """Start the background updater thread."""
        import threading
        self._running = True
        self._thread = threading.Thread(
            target=self._run_loop,
            daemon=True,
            name="metrics-updater",
        )
        self._thread.start()
        logger.info("Background metrics updater started (60s interval)")

    def stop(self) -> None:
        self._running = False

    def _run_loop(self) -> None:
        while self._running:
            try:
                self._update_redis_stats()
                self._update_drift_scores()
            except Exception as e:
                logger.warning(f"Metrics update error: {e}")
            time.sleep(self.interval)

    def _update_redis_stats(self) -> None:
        stats = self.online_store.get_stats()
        self.collector.update_redis_stats(
            n_keys=stats.get("total_feature_keys", 0),
            memory_mb=stats.get("used_memory_mb", 0),
        )

    def _update_drift_scores(self) -> None:
        """Pull latest drift scores from PostgreSQL and push to Prometheus."""
        try:
            from sqlalchemy import create_engine, text
            import os

            url = os.getenv(
                "POSTGRES_URL",
                "postgresql://featurestore:featurestore@localhost:5432/featurestore"
            )
            engine = create_engine(url)

            with engine.connect() as conn:
                result = conn.execute(text("""
                    SELECT feature_name, drift_metric, score, is_alert
                    FROM latest_drift
                """))
                rows = result.fetchall()

            for row in rows:
                self.collector.update_drift_score(
                    feature_name=row[0],
                    metric=row[1],
                    score=float(row[2]),
                    is_alert=bool(row[3]),
                )
        except Exception as e:
            logger.debug(f"Could not update drift scores: {e}")

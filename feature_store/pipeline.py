"""
pipeline.py — Feature computation pipeline.

Takes raw transactions and computes ML features.

Features computed per user:
    Rolling aggregates (time windows):
        - amt_mean_1h   : mean transaction amount in last 1 hour
        - amt_mean_24h  : mean transaction amount in last 24 hours
        - amt_mean_7d   : mean transaction amount in last 7 days
        - amt_std_24h   : std dev of amount in last 24 hours
        - tx_count_1h   : number of transactions in last 1 hour
        - tx_count_24h  : number of transactions in last 24 hours

    Velocity features:
        - tx_velocity_1h: transactions per hour (last 1h)
        - amt_velocity  : total spend in last 1 hour

    Time features (directly from transaction):
        - hour_of_day   : 0–23 (sin+cos encoded)
        - day_of_week   : 0–6 (sin+cos encoded)
        - is_weekend    : 1 if Saturday/Sunday

    Categorical (one-hot or label):
        - merchant_category : current transaction's merchant category
        - is_new_merchant   : 1 if user hasn't used this merchant before

WHY SIN/COS ENCODING FOR TIME?
Hour 23 and hour 0 are adjacent (one hour apart) but numerically
far apart (23 vs 0). Sin/cos encoding wraps around correctly.
    hour_sin = sin(2π × hour / 24)
    hour_cos = cos(2π × hour / 24)

Usage:
    python -m feature_store.pipeline
"""

import math
import os
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from loguru import logger
from tqdm import tqdm

from feature_store.simulator import Transaction, TransactionSimulator
from feature_store.store import OnlineFeatureStore, OfflineFeatureStore


# ── Feature engineering ────────────────────────────────────────────────────────

class FeatureEngine:
    """
    Computes features from raw transactions.

    For production: these would be computed via a streaming system
    (Kafka + Flink). For this project: we compute them in Python
    over a sliding window of recent transactions per user.
    """

    # Merchant categories seen in training (for consistent encoding)
    KNOWN_CATEGORIES = [
        'grocery', 'restaurant', 'gas_station', 'pharmacy', 'retail',
        'entertainment', 'travel', 'healthcare', 'electronics', 'jewelry',
        'cash_advance', 'online_gambling', 'wire_transfer', 'online_retail',
        'streaming', 'unknown'
    ]

    def __init__(self):
        # In-memory sliding window: {user_id: [Transaction, ...]}
        # In production this would be stored in Redis or Flink state
        self._history: Dict[str, List[Transaction]] = defaultdict(list)
        self._merchant_history: Dict[str, set] = defaultdict(set)

    def compute(
        self,
        transaction: Transaction,
        now: Optional[datetime] = None,
    ) -> Dict[str, float]:
        """
        Compute features for a transaction.
        Updates the user's history window with this transaction.
        """
        now = now or transaction.timestamp
        user_id = transaction.user_id

        # Get recent history (within 7 days)
        self._prune_history(user_id, now)
        history = self._history[user_id]

        features = {}

        # ── Rolling aggregate features ─────────────────────────────────────
        features.update(self._rolling_aggregates(history, now))

        # ── Velocity features ──────────────────────────────────────────────
        features.update(self._velocity_features(history, now))

        # ── Time features (sin/cos encoded) ───────────────────────────────
        features.update(self._time_features(transaction))

        # ── Merchant features ──────────────────────────────────────────────
        features.update(self._merchant_features(transaction, user_id))

        # ── Current transaction features ───────────────────────────────────
        features['current_amount'] = transaction.amount
        features['current_amount_log'] = math.log1p(transaction.amount)

        # Update history AFTER computing (don't use current tx in rolling stats)
        self._history[user_id].append(transaction)
        self._merchant_history[user_id].add(transaction.merchant_id)

        return features

    def _rolling_aggregates(
        self,
        history: List[Transaction],
        now: datetime,
    ) -> dict:
        """Compute rolling window aggregate features."""
        windows = {
            '1h': timedelta(hours=1),
            '24h': timedelta(hours=24),
            '7d': timedelta(days=7),
        }
        features = {}

        for window_name, window_delta in windows.items():
            cutoff = now - window_delta
            window_txs = [t for t in history if t.timestamp >= cutoff]
            amounts = [t.amount for t in window_txs]

            n = len(amounts)
            features[f'tx_count_{window_name}'] = float(n)

            if n > 0:
                features[f'amt_mean_{window_name}'] = sum(amounts) / n
                features[f'amt_sum_{window_name}'] = sum(amounts)
                if n > 1:
                    mean = sum(amounts) / n
                    variance = sum((a - mean) ** 2 for a in amounts) / (n - 1)
                    features[f'amt_std_{window_name}'] = math.sqrt(variance)
                else:
                    features[f'amt_std_{window_name}'] = 0.0
                features[f'amt_max_{window_name}'] = max(amounts)
                features[f'amt_min_{window_name}'] = min(amounts)
            else:
                features[f'amt_mean_{window_name}'] = 0.0
                features[f'amt_sum_{window_name}'] = 0.0
                features[f'amt_std_{window_name}'] = 0.0
                features[f'amt_max_{window_name}'] = 0.0
                features[f'amt_min_{window_name}'] = 0.0

        return features

    def _velocity_features(
        self,
        history: List[Transaction],
        now: datetime,
    ) -> dict:
        """Transaction velocity — how fast is the user spending?"""
        cutoff_1h = now - timedelta(hours=1)
        recent = [t for t in history if t.timestamp >= cutoff_1h]

        n_1h = len(recent)
        amt_1h = sum(t.amount for t in recent)

        return {
            'tx_velocity_1h': float(n_1h),  # raw count as velocity
            'amt_velocity_1h': amt_1h,
            'avg_tx_gap_minutes': (
                60.0 / n_1h if n_1h > 0 else 60.0
            ),  # avg minutes between transactions
        }

    def _time_features(self, tx: Transaction) -> dict:
        """
        Cyclical time encoding using sin/cos.
        Ensures hour 23 and hour 0 are close in feature space.
        """
        hour = tx.hour_of_day
        dow = tx.day_of_week

        return {
            'hour_sin': math.sin(2 * math.pi * hour / 24),
            'hour_cos': math.cos(2 * math.pi * hour / 24),
            'dow_sin': math.sin(2 * math.pi * dow / 7),
            'dow_cos': math.cos(2 * math.pi * dow / 7),
            'is_weekend': float(dow >= 5),
            'is_night': float(hour < 6 or hour >= 22),  # fraud peaks at night
            'hour_of_day': float(hour),
            'day_of_week': float(dow),
        }

    def _merchant_features(self, tx: Transaction, user_id: str) -> dict:
        """Merchant-based features."""
        known_merchants = self._merchant_history.get(user_id, set())
        is_new = float(tx.merchant_id not in known_merchants)

        # High-risk category flag
        high_risk_cats = {'cash_advance', 'wire_transfer', 'online_gambling', 'jewelry'}
        is_high_risk = float(tx.merchant_category in high_risk_cats)

        return {
            'is_new_merchant': is_new,
            'is_high_risk_category': is_high_risk,
            'merchant_category': tx.merchant_category,  # stored as string
        }

    def _prune_history(self, user_id: str, now: datetime) -> None:
        """Remove transactions older than 7 days from memory."""
        cutoff = now - timedelta(days=7)
        self._history[user_id] = [
            t for t in self._history[user_id]
            if t.timestamp >= cutoff
        ]


# ── Feature pipeline ───────────────────────────────────────────────────────────

class FeaturePipeline:
    """
    End-to-end pipeline:
        Transaction → FeatureEngine → OnlineStore + OfflineStore

    Writes every computed feature vector to:
        1. Redis (online store) — for real-time prediction serving
        2. PostgreSQL (offline store) — for training and drift analysis
    """

    def __init__(
        self,
        online_store: Optional[OnlineFeatureStore] = None,
        offline_store: Optional[OfflineFeatureStore] = None,
    ):
        self.engine = FeatureEngine()
        self.online = online_store or OnlineFeatureStore()
        self.offline = offline_store or OfflineFeatureStore()
        self._processed = 0
        self._errors = 0

    def process(self, transaction: Transaction) -> Dict[str, float]:
        """
        Process a single transaction end-to-end.
        Returns the computed feature vector.
        """
        try:
            # Compute features
            features = self.engine.compute(transaction)

            # Separate numerical and categorical for storage
            num_features = {
                k: v for k, v in features.items()
                if not isinstance(v, str)
            }
            cat_features = {
                k: v for k, v in features.items()
                if isinstance(v, str)
            }

            all_features = {**num_features, **cat_features}

            # Write to online store (Redis) — latest values
            self.online.write(
                entity_id=transaction.user_id,
                entity_type="user",
                features=all_features,
            )

            # Write snapshot to offline store (PostgreSQL) — historical
            self.offline.write_snapshot(
                entity_id=transaction.user_id,
                entity_type="user",
                features=all_features,
                timestamp=transaction.timestamp,
            )

            # Also save raw transaction
            self.offline.write_transaction(transaction)

            self._processed += 1
            return all_features

        except Exception as e:
            self._errors += 1
            logger.warning(f"Pipeline error for {transaction.transaction_id}: {e}")
            return {}

    def process_batch(
        self,
        transactions: List[Transaction],
        show_progress: bool = True,
    ) -> None:
        """Process a batch of transactions in order."""
        iterator = tqdm(transactions, desc="Processing transactions") \
            if show_progress else transactions

        for tx in iterator:
            self.process(tx)

        logger.success(
            f"Batch complete: {self._processed:,} processed, "
            f"{self._errors} errors"
        )

    @property
    def stats(self) -> dict:
        return {
            "processed": self._processed,
            "errors": self._errors,
            "online_store": self.online.get_stats(),
        }


# ── CLI entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    logger.info("Starting feature pipeline...")

    # Generate synthetic data
    sim = TransactionSimulator(n_users=200, fraud_rate=0.02, transactions_per_hour=100)
    logger.info("Generating 4 hours of transactions for quick test...")
    transactions = sim.generate_batch(hours=4)
    logger.info(f"Generated {len(transactions):,} transactions")

    # Run pipeline
    pipeline = FeaturePipeline()
    pipeline.process_batch(transactions)

    # Verify with a spot check
    stats = pipeline.stats
    print(f"\n{'─'*50}")
    print(f"Pipeline stats:")
    for k, v in stats.items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                print(f"  {k2}: {v2}")
        else:
            print(f"  {k}: {v}")

    # Spot check: read features for first user
    sample_user = transactions[0].user_id
    features = pipeline.online.read(sample_user, "user")
    print(f"\nSample features for {sample_user}:")
    for k, v in sorted(features.items())[:10]:
        print(f"  {k:<30} {v}")
    print(f"{'─'*50}")
    print(f"\nPipeline working. Next: python -m serving.api")

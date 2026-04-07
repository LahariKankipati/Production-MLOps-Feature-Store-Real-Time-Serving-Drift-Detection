"""
store.py — Online and offline feature stores.

TWO STORES, TWO PURPOSES:

Online store (Redis):
    - Sub-10ms feature serving for real-time predictions
    - Always has the LATEST feature values
    - Used at prediction time

Offline store (PostgreSQL):
    - Historical feature snapshots with timestamps
    - Point-in-time correct retrieval — "what were features at time T?"
    - Used for model training (prevents data leakage)

WHY BOTH?
Training-serving skew is the #1 cause of ML model degradation.
If you train on "current" features but predict with "latest" features,
the model was never actually trained on what it sees in production.
Point-in-time correct retrieval fixes this — training uses exactly
what the model would have seen at prediction time.
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Any

import redis
from loguru import logger
from sqlalchemy import create_engine, text
from sqlalchemy.pool import QueuePool


# ── Online feature store (Redis) ───────────────────────────────────────────────

class OnlineFeatureStore:
    """
    Redis-based online feature store.

    Stores feature vectors as Redis hashes:
        Key:   "features:{entity_type}:{entity_id}"
        Field: feature_name
        Value: feature_value (JSON-serialized)

    TTL: 48 hours — stale features auto-expire.
    """

    FEATURE_TTL = 48 * 3600  # 48 hours in seconds
    KEY_PREFIX = "features"

    def __init__(self, redis_url: str = None):
        url = redis_url or os.getenv("REDIS_URL", "redis://localhost:6379")
        self._client = redis.from_url(url, decode_responses=True)
        # Test connection
        self._client.ping()
        logger.info(f"OnlineFeatureStore connected to Redis")

    def write(
        self,
        entity_id: str,
        entity_type: str,
        features: Dict[str, Any],
    ) -> None:
        """
        Write feature vector for an entity.
        Overwrites existing features — always stores the latest values.
        """
        key = f"{self.KEY_PREFIX}:{entity_type}:{entity_id}"
        # Serialize all values to strings for Redis
        serialized = {k: json.dumps(v) for k, v in features.items()}
        self._client.hset(key, mapping=serialized)
        self._client.expire(key, self.FEATURE_TTL)

    def read(
        self,
        entity_id: str,
        entity_type: str,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Read feature vector for an entity. Sub-10ms.

        Args:
            entity_id:     e.g. "user_00042"
            entity_type:   "user" or "card"
            feature_names: specific features to fetch (None = all)
        """
        key = f"{self.KEY_PREFIX}:{entity_type}:{entity_id}"

        if feature_names:
            raw = self._client.hmget(key, feature_names)
            result = {}
            for name, val in zip(feature_names, raw):
                if val is not None:
                    result[name] = json.loads(val)
        else:
            raw = self._client.hgetall(key)
            result = {k: json.loads(v) for k, v in raw.items()}

        return result

    def exists(self, entity_id: str, entity_type: str) -> bool:
        key = f"{self.KEY_PREFIX}:{entity_type}:{entity_id}"
        return bool(self._client.exists(key))

    def delete(self, entity_id: str, entity_type: str) -> None:
        key = f"{self.KEY_PREFIX}:{entity_type}:{entity_id}"
        self._client.delete(key)

    def get_stats(self) -> dict:
        """Return Redis memory and key stats."""
        info = self._client.info("memory")
        n_keys = len(self._client.keys(f"{self.KEY_PREFIX}:*"))
        return {
            "total_feature_keys": n_keys,
            "used_memory_mb": round(info["used_memory"] / 1e6, 2),
            "peak_memory_mb": round(info["used_memory_peak"] / 1e6, 2),
        }

    def ping(self) -> bool:
        try:
            return self._client.ping()
        except Exception:
            return False


# ── Offline feature store (PostgreSQL) ────────────────────────────────────────

class OfflineFeatureStore:
    """
    PostgreSQL-based offline feature store with point-in-time correct retrieval.

    Every feature computation is snapshotted with a timestamp.
    Training uses time-travel queries to get features as they existed
    at a specific point in time — preventing future data leakage.

    Example:
        # What did user_00042's features look like on Jan 15 at 2pm?
        features = store.read_at_time("user_00042", "user", datetime(2024, 1, 15, 14, 0))
    """

    def __init__(self, postgres_url: str = None):
        url = postgres_url or os.getenv(
            "POSTGRES_URL",
            "postgresql://featurestore:featurestore@localhost:5432/featurestore"
        )
        self._engine = create_engine(
            url,
            poolclass=QueuePool,
            pool_size=5,
            max_overflow=10,
        )
        logger.info("OfflineFeatureStore connected to PostgreSQL")

    def write_snapshot(
        self,
        entity_id: str,
        entity_type: str,
        features: Dict[str, Any],
        timestamp: datetime,
    ) -> None:
        """
        Save a feature snapshot to PostgreSQL.
        Called every time features are computed for an entity.
        """
        rows = []
        for name, value in features.items():
            if isinstance(value, str):
                rows.append({
                    "entity_id": entity_id,
                    "entity_type": entity_type,
                    "feature_name": name,
                    "feature_value": None,
                    "feature_str": value,
                    "computed_at": timestamp,
                    "valid_from": timestamp,
                })
            else:
                rows.append({
                    "entity_id": entity_id,
                    "entity_type": entity_type,
                    "feature_name": name,
                    "feature_value": float(value) if value is not None else None,
                    "feature_str": None,
                    "computed_at": timestamp,
                    "valid_from": timestamp,
                })

        with self._engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO feature_snapshots
                    (entity_id, entity_type, feature_name, feature_value,
                     feature_str, computed_at, valid_from)
                VALUES
                    (:entity_id, :entity_type, :feature_name, :feature_value,
                     :feature_str, :computed_at, :valid_from)
            """), rows)

    def read_at_time(
        self,
        entity_id: str,
        entity_type: str,
        as_of: datetime,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Point-in-time correct feature retrieval.

        Returns the feature values that were valid AT the given timestamp —
        the most recent snapshot BEFORE as_of.

        This is the core mechanism that prevents training-serving skew.
        """
        name_filter = ""
        params = {
            "entity_id": entity_id,
            "entity_type": entity_type,
            "as_of": as_of,
        }

        if feature_names:
            name_filter = "AND feature_name = ANY(:names)"
            params["names"] = feature_names

        query = f"""
            SELECT DISTINCT ON (feature_name)
                feature_name,
                feature_value,
                feature_str,
                valid_from
            FROM feature_snapshots
            WHERE entity_id = :entity_id
              AND entity_type = :entity_type
              AND valid_from <= :as_of
              {name_filter}
            ORDER BY feature_name, valid_from DESC
        """

        with self._engine.connect() as conn:
            result = conn.execute(text(query), params)
            rows = result.fetchall()

        features = {}
        for row in rows:
            if row.feature_str is not None:
                features[row.feature_name] = row.feature_str
            else:
                features[row.feature_name] = row.feature_value

        return features

    def write_transaction(self, tx) -> None:
        """Save a raw transaction to PostgreSQL."""
        with self._engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO transactions
                    (transaction_id, user_id, card_id, amount, merchant_id,
                     merchant_category, timestamp, is_fraud)
                VALUES
                    (:transaction_id, :user_id, :card_id, :amount, :merchant_id,
                     :merchant_category, :timestamp, :is_fraud)
                ON CONFLICT (transaction_id) DO NOTHING
            """), {
                "transaction_id": tx.transaction_id,
                "user_id": tx.user_id,
                "card_id": tx.card_id,
                "amount": tx.amount,
                "merchant_id": tx.merchant_id,
                "merchant_category": tx.merchant_category,
                "timestamp": tx.timestamp,
                "is_fraud": tx.is_fraud,
            })

    def get_transactions(
        self,
        user_id: str,
        since: datetime,
        until: Optional[datetime] = None,
    ) -> List[dict]:
        """Fetch historical transactions for a user within a time window."""
        until = until or datetime.now()
        with self._engine.connect() as conn:
            result = conn.execute(text("""
                SELECT transaction_id, user_id, card_id, amount,
                       merchant_category, hour_of_day, timestamp, is_fraud
                FROM transactions
                WHERE user_id = :user_id
                  AND timestamp >= :since
                  AND timestamp <= :until
                ORDER BY timestamp ASC
            """), {"user_id": user_id, "since": since, "until": until})
            return [dict(row._mapping) for row in result.fetchall()]

    def ping(self) -> bool:
        try:
            with self._engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

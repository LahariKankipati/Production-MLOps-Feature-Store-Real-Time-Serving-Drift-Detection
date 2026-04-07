"""
simulator.py — Synthetic transaction generator for fraud detection.

Generates realistic credit card transactions with:
    - Normal distribution: typical spending patterns
    - Fraud distribution: higher amounts, unusual hours, different merchants
    - Drift mode: gradually shifts the distribution to simulate concept drift

This is what we use instead of a real dataset — it lets us:
    1. Control exactly when drift starts (for benchmarking drift detection)
    2. Control fraud rate
    3. Generate unlimited data
    4. Test our drift detector under known conditions

Usage:
    # Stream transactions in real time
    simulator = TransactionSimulator()
    for tx in simulator.stream(n=1000):
        process(tx)

    # Generate historical batch with drift after hour 24
    transactions = simulator.generate_batch(hours=48, drift_after_hour=24)
"""

import random
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from typing import Iterator, List, Optional
import numpy as np

# Reproducible random seed for tests
random.seed(42)
np.random.seed(42)


# ── Data model ────────────────────────────────────────────────────────────────

@dataclass
class Transaction:
    """A single credit card transaction."""
    transaction_id: str
    user_id: str
    card_id: str
    amount: float                   # transaction amount in USD
    merchant_id: str
    merchant_category: str          # MCC category
    hour_of_day: int                # 0–23
    day_of_week: int                # 0=Mon, 6=Sun
    is_fraud: bool
    timestamp: datetime

    def to_dict(self) -> dict:
        d = asdict(self)
        d['timestamp'] = self.timestamp.isoformat()
        return d


# ── Merchant categories ────────────────────────────────────────────────────────

# Normal spending: grocery, gas, restaurant dominate
NORMAL_CATEGORIES = {
    'grocery': 0.28,
    'restaurant': 0.20,
    'gas_station': 0.15,
    'pharmacy': 0.10,
    'retail': 0.12,
    'entertainment': 0.08,
    'travel': 0.04,
    'healthcare': 0.03,
}

# Fraud transactions: more electronics, jewelry, cash advances
FRAUD_CATEGORIES = {
    'electronics': 0.30,
    'jewelry': 0.20,
    'cash_advance': 0.25,
    'online_gambling': 0.10,
    'wire_transfer': 0.10,
    'retail': 0.05,
}

# Drifted categories: more online shopping (simulates post-holiday shift)
DRIFTED_CATEGORIES = {
    'online_retail': 0.35,    # new dominant category
    'grocery': 0.18,
    'restaurant': 0.12,
    'gas_station': 0.08,
    'streaming': 0.12,        # new category appears
    'retail': 0.10,
    'pharmacy': 0.05,
}

# Amount distributions (mean, std) by category — normal spend
CATEGORY_AMOUNTS = {
    'grocery': (65, 30),
    'restaurant': (35, 20),
    'gas_station': (55, 20),
    'pharmacy': (40, 25),
    'retail': (80, 60),
    'entertainment': (45, 30),
    'travel': (250, 200),
    'healthcare': (120, 100),
    'electronics': (400, 300),
    'jewelry': (600, 400),
    'cash_advance': (300, 200),
    'online_gambling': (150, 100),
    'wire_transfer': (800, 500),
    'online_retail': (85, 55),
    'streaming': (15, 5),
}


# ── Simulator ─────────────────────────────────────────────────────────────────

class TransactionSimulator:
    """
    Generates realistic synthetic transactions for fraud detection.

    Key design decisions:
    - Users have consistent spending patterns (same user tends to shop same places)
    - Fraud is more likely at night and on weekends
    - Drift is gradual (not sudden) to test detector sensitivity
    - Amount follows log-normal distribution (realistic for spend data)
    """

    def __init__(
        self,
        n_users: int = 1000,
        n_merchants: int = 500,
        fraud_rate: float = 0.02,
        transactions_per_hour: int = 500,
        seed: int = 42,
    ):
        self.n_users = n_users
        self.n_merchants = n_merchants
        self.fraud_rate = fraud_rate
        self.transactions_per_hour = transactions_per_hour
        random.seed(seed)
        np.random.seed(seed)

        # Pre-generate user and merchant IDs
        self.user_ids = [f"user_{i:05d}" for i in range(n_users)]
        self.card_ids = [f"card_{i:05d}" for i in range(n_users)]
        self.merchant_ids = [f"merch_{i:05d}" for i in range(n_merchants)]

        # Each user has a "home category" — their most frequent spend type
        self.user_home_categories = {
            uid: random.choice(list(NORMAL_CATEGORIES.keys()))
            for uid in self.user_ids
        }

    # ── Public API ─────────────────────────────────────────────────────────────

    def generate_batch(
        self,
        hours: int = 48,
        start_time: Optional[datetime] = None,
        drift_after_hour: Optional[int] = None,
    ) -> List[Transaction]:
        """
        Generate a full batch of transactions.

        Args:
            hours:            Total hours to simulate
            start_time:       Start timestamp (defaults to 48h ago)
            drift_after_hour: If set, inject distribution drift after this hour
        """
        if start_time is None:
            start_time = datetime.now() - timedelta(hours=hours)

        transactions = []
        for hour in range(hours):
            t = start_time + timedelta(hours=hour)
            drifted = drift_after_hour is not None and hour >= drift_after_hour

            # Traffic varies by hour — less at night
            hour_multiplier = self._hour_traffic_multiplier(t.hour)
            n = int(self.transactions_per_hour * hour_multiplier)

            for _ in range(n):
                # Spread transactions randomly within the hour
                offset = random.randint(0, 3599)
                tx_time = t + timedelta(seconds=offset)
                tx = self._generate_one(tx_time, drifted=drifted)
                transactions.append(tx)

        return sorted(transactions, key=lambda x: x.timestamp)

    def stream(
        self,
        n: int = 1000,
        drifted: bool = False,
    ) -> Iterator[Transaction]:
        """Stream n transactions one at a time (for real-time simulation)."""
        now = datetime.now()
        for i in range(n):
            offset = random.randint(-3600, 0)
            tx_time = now + timedelta(seconds=offset)
            yield self._generate_one(tx_time, drifted=drifted)

    def get_normal_stats(self) -> dict:
        """
        Return expected distribution stats for the normal (non-drifted) regime.
        Used to set the training baseline for drift detection.
        """
        return {
            'amount': {'mean': 72.4, 'std': 85.2, 'min': 1.0, 'max': 2000.0},
            'hour_of_day': {'mean': 13.2, 'std': 5.8, 'min': 0, 'max': 23},
            'day_of_week': {'mean': 3.0, 'std': 2.0, 'min': 0, 'max': 6},
            'merchant_category': NORMAL_CATEGORIES,
        }

    # ── Private methods ────────────────────────────────────────────────────────

    def _generate_one(self, timestamp: datetime, drifted: bool = False) -> Transaction:
        """Generate a single transaction."""
        user_idx = random.randint(0, self.n_users - 1)
        user_id = self.user_ids[user_idx]
        card_id = self.card_ids[user_idx]

        is_fraud = random.random() < self.fraud_rate

        if is_fraud:
            category = self._sample_category(FRAUD_CATEGORIES)
            amount = self._fraud_amount(category)
            # Fraud more likely at unusual hours
            hour = self._fraud_hour()
        else:
            if drifted:
                category = self._sample_category(DRIFTED_CATEGORIES)
            else:
                # 60% chance user stays in their home category
                if random.random() < 0.6:
                    category = self.user_home_categories[user_id]
                else:
                    category = self._sample_category(NORMAL_CATEGORIES)
            amount = self._normal_amount(category, drifted=drifted)
            hour = timestamp.hour

        merchant_id = random.choice(self.merchant_ids)

        return Transaction(
            transaction_id=str(uuid.uuid4()),
            user_id=user_id,
            card_id=card_id,
            amount=round(max(0.01, amount), 2),
            merchant_id=merchant_id,
            merchant_category=category,
            hour_of_day=hour,
            day_of_week=timestamp.weekday(),
            is_fraud=is_fraud,
            timestamp=timestamp,
        )

    def _normal_amount(self, category: str, drifted: bool = False) -> float:
        """Sample transaction amount — log-normal distribution."""
        mean, std = CATEGORY_AMOUNTS.get(category, (70, 50))
        if drifted:
            # Drift: amounts increase by ~20% (e.g. post-holiday inflation)
            mean *= 1.2
            std *= 1.3
        # Log-normal gives realistic spend distribution (long right tail)
        log_mean = np.log(mean)
        log_std = 0.6
        return float(np.random.lognormal(log_mean, log_std))

    def _fraud_amount(self, category: str) -> float:
        """Fraud amounts — higher and more variable."""
        mean, std = CATEGORY_AMOUNTS.get(category, (400, 300))
        return float(abs(np.random.normal(mean, std * 1.5)))

    def _fraud_hour(self) -> int:
        """Fraud peaks late night / early morning."""
        # 70% chance between 11pm–5am
        if random.random() < 0.70:
            return random.choice([23, 0, 1, 2, 3, 4, 5])
        return random.randint(0, 23)

    def _sample_category(self, dist: dict) -> str:
        """Sample a category from a probability distribution."""
        categories = list(dist.keys())
        probs = list(dist.values())
        total = sum(probs)
        probs = [p / total for p in probs]
        return np.random.choice(categories, p=probs)

    def _hour_traffic_multiplier(self, hour: int) -> float:
        """Traffic volume varies by hour — peaks midday and evening."""
        multipliers = {
            0: 0.1, 1: 0.05, 2: 0.03, 3: 0.03, 4: 0.05, 5: 0.15,
            6: 0.4,  7: 0.7,  8: 0.85, 9: 0.9,  10: 0.95, 11: 1.0,
            12: 1.1, 13: 1.0, 14: 0.95, 15: 0.95, 16: 1.0, 17: 1.1,
            18: 1.15, 19: 1.1, 20: 0.9, 21: 0.7, 22: 0.4, 23: 0.2,
        }
        return multipliers.get(hour, 0.5)


# ── CLI for quick data generation ─────────────────────────────────────────────

if __name__ == "__main__":
    from loguru import logger

    logger.info("Generating 48h of synthetic transactions (with drift after hour 24)...")
    sim = TransactionSimulator(n_users=1000, fraud_rate=0.02, transactions_per_hour=500)
    txs = sim.generate_batch(hours=48, drift_after_hour=24)

    fraud_count = sum(1 for t in txs if t.is_fraud)
    normal_count = len(txs) - fraud_count
    amounts = [t.amount for t in txs]

    print(f"\n{'─'*50}")
    print(f"Generated {len(txs):,} transactions over 48 hours")
    print(f"  Fraud:   {fraud_count:,} ({fraud_count/len(txs)*100:.1f}%)")
    print(f"  Normal:  {normal_count:,}")
    print(f"  Amount:  mean=${sum(amounts)/len(amounts):.2f}, "
          f"min=${min(amounts):.2f}, max=${max(amounts):.2f}")

    # Show category breakdown
    from collections import Counter
    cats = Counter(t.merchant_category for t in txs)
    print(f"\nTop categories:")
    for cat, cnt in cats.most_common(6):
        print(f"  {cat:<20} {cnt:>6,} ({cnt/len(txs)*100:.1f}%)")
    print(f"{'─'*50}")
    print("Next: python -m feature_store.pipeline")

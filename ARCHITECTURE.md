# Architecture Deep Dive

Every design decision explained — the why behind each choice, tradeoffs considered, and what would change at production scale.

---

## System flow

```
┌──────────────────────────────────────────────────────────────────┐
│  Transaction comes in                                             │
│  {user_id, amount, merchant_category, timestamp}                 │
└───────────────────────────┬──────────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│  Feature Engine (pipeline.py)                                    │
│                                                                  │
│  1. Fetch user's recent history (in-memory sliding window)       │
│  2. Compute rolling aggregates: amt_mean_1h, tx_count_24h, ...   │
│  3. Compute velocity: tx_velocity_1h, amt_velocity_1h            │
│  4. Encode time cyclically: hour_sin/cos, dow_sin/cos            │
│  5. Compute merchant features: is_new_merchant, is_high_risk     │
└──────────┬───────────────────────────────┬───────────────────────┘
           │                               │
    Write latest                    Write snapshot
    (overwrite)                     (append with timestamp)
           │                               │
           ▼                               ▼
┌──────────────────┐             ┌────────────────────────┐
│  Redis           │             │  PostgreSQL             │
│  features:user:  │             │  feature_snapshots      │
│  user_00042      │             │  (entity_id,            │
│  {34 features}   │             │   feature_name,         │
│  TTL: 48h        │             │   feature_value,        │
│                  │             │   valid_from)           │
└────────┬─────────┘             └──────────┬─────────────┘
         │                                  │
  Prediction time                     Training time
         │                                  │
         ▼                                  ▼
┌──────────────────┐             ┌────────────────────────┐
│  HGETALL → 0.3ms │             │  SELECT ... WHERE       │
│  34 features in  │             │  valid_from <= :label_  │
│  one round-trip  │             │  timestamp             │
└────────┬─────────┘             │  (point-in-time query) │
         │                       └────────────────────────┘
         ▼
┌──────────────────┐
│  XGBoost model   │
│  inference <1ms  │
│  fraud_score     │
└──────────────────┘
```

---

## Component 1: Feature pipeline

**File:** `feature_store/pipeline.py`

### Feature design

**Rolling aggregates** — the most important fraud signals. A user spending $2,500 is suspicious only if their usual spend is $50. Rolling windows capture this context:
```
amt_mean_1h   = mean(amounts in last 60 minutes)
amt_mean_24h  = mean(amounts in last 24 hours)
amt_mean_7d   = mean(amounts in last 7 days)
tx_count_1h   = number of transactions in last 60 minutes
```
Three windows (1h, 24h, 7d) capture short-term anomalies, daily patterns, and weekly baselines respectively.

**Velocity features** — how fast is the user spending right now?
```
tx_velocity_1h    = transaction count in last hour (proxy for card testing)
amt_velocity_1h   = total spend in last hour
avg_tx_gap_minutes = 60 / tx_velocity_1h (average minutes between transactions)
```
Card testers make many small transactions quickly — velocity catches this.

**Cyclical time encoding** — why not just use `hour_of_day: 23`?

Hour 23 and hour 0 are 1 hour apart in reality but 23 apart numerically. A model treating them as linear would learn wrong relationships. Sin/cos encoding wraps the feature space:
```python
hour_sin = sin(2π × hour / 24)
hour_cos = cos(2π × hour / 24)
```
Now hours 23 and 0 are adjacent in feature space — mathematically correct, no information lost.

**Merchant features** — categorical risk signals:
```
is_new_merchant    = 1 if user hasn't transacted at this merchant before
is_high_risk_category = 1 if category in {cash_advance, wire_transfer, online_gambling, jewelry}
```

### Production note
In production this runs as Apache Flink or Spark Structured Streaming, reading from Kafka. The Python sliding-window approach here is semantically identical but single-threaded. The feature schema and computation logic are production-ready.

---

## Component 2: Online feature store (Redis)

**File:** `feature_store/store.py` — `OnlineFeatureStore`

### Data model
```
Key:   features:{entity_type}:{entity_id}
Type:  Redis Hash
TTL:   48 hours

Example:
  Key:    features:user:user_00042
  Fields: amt_mean_1h → 45.2
          tx_count_24h → 12.0
          merchant_category → "grocery"
          ... (34 features total)
```

### Why Redis hashes?
One `HGETALL` returns all 34 features in a single network round-trip (~0.3ms). Storing each feature as a separate Redis key would require 34 round-trips (~10ms) or a pipeline that adds complexity and still can't beat hash performance.

### Why 48-hour TTL?
Features older than 48 hours represent spending patterns from 2+ days ago — not useful for real-time fraud detection. TTL-based expiry means:
- Memory bounded automatically (no unbounded growth)
- Stale features can't corrupt predictions
- No cleanup job needed

### Latency achieved
```
P50:  0.15ms
P95:  0.21ms
P99:  0.37ms
(1,000 reads, 34 features each, local Docker)
```

---

## Component 3: Offline feature store (PostgreSQL)

**File:** `feature_store/store.py` — `OfflineFeatureStore`

### The training-serving skew problem

This is the most common silent bug in production ML. Consider:

1. User makes a $500 fraudulent transaction at 3pm on Jan 15
2. You build a training set the next day
3. You join the fraud label with the user's "current" features
4. The `amt_mean_24h` feature is now $500+ (includes the fraud amount)
5. But at 3pm on Jan 15, `amt_mean_24h` was $45 (before the fraud)

You've trained your model on a signal it will **never see in production** — the model learns "fraud looks like someone who already spent $500" instead of "fraud looks like someone whose spend suddenly spiked."

### The fix: point-in-time correct retrieval

Every feature computation is saved with a `valid_from` timestamp. Training uses:

```sql
SELECT DISTINCT ON (feature_name)
    feature_name, feature_value, feature_str
FROM feature_snapshots
WHERE entity_id    = :user_id
  AND entity_type  = 'user'
  AND valid_from   <= :label_timestamp   -- ← the key constraint
ORDER BY feature_name, valid_from DESC
```

For each feature, this returns the most recent snapshot **before** the label timestamp. The model trains on exactly what it would have seen at prediction time.

### Schema
```sql
feature_snapshots (
    entity_id     VARCHAR,   -- user_00042
    entity_type   VARCHAR,   -- 'user'
    feature_name  VARCHAR,   -- 'amt_mean_24h'
    feature_value FLOAT,     -- 45.2  (numerical)
    feature_str   VARCHAR,   -- 'grocery'  (categorical)
    valid_from    TIMESTAMPTZ -- when this value became valid
)
```

---

## Component 4: Drift detector

**Files:** `drift/calculator.py`, `drift/detector.py`

### Why two metrics?

**PSI (Population Stability Index) — for categorical features**

PSI was designed for exactly this use case (credit risk, 1990s) and handles categorical distributions naturally:
```
PSI = Σ (actual% − expected%) × ln(actual% / expected%)
```
It correctly handles:
- New categories appearing post-drift (new merchant types)
- Categories disappearing
- Proportional shifts between existing categories

Industry-standard thresholds: < 0.1 stable, 0.1–0.2 monitor, ≥ 0.2 retrain.

**Symmetric KL Divergence — for numerical features**

KL divergence captures the full shape of a distribution change, not just mean/std:
```
KL_sym = (KL(P||Q) + KL(Q||P)) / 2
```
We use the symmetric form (Jensen-Shannon style) because standard KL is asymmetric — order matters and results are unstable. Symmetric KL gives the same answer regardless of which is "reference."

**Why not just monitor mean ± 2σ (naive approach)?**

Benchmarks show PSI/KL detects drift:
- **19x faster** for gradual amount inflation
- **6x faster** for seasonal time-of-day shifts
- **2x faster** for sudden category distribution changes

Naive monitoring misses distribution shape changes that preserve the mean. Example: a fraud wave that doubles high-value transactions while keeping average spend constant — KL catches it, mean±2σ doesn't.

### Extended bin approach (key implementation detail)

Naive KL: bin current values using baseline bin edges. Problem: if current values are 3× larger (inflation), they all fall outside the baseline bins → everything lands in the overflow bucket → KL ≈ 0 (completely wrong, no drift detected).

Our fix: extend baseline bin edges by 3 extra buckets on each side before binning:
```python
left_ext  = [bin[0] - width*3, bin[0] - width*2, bin[0] - width*1]
right_ext = [bin[-1] + width*1, bin[-1] + width*2, bin[-1] + width*3]
extended_bins = left_ext + original_bins + right_ext
```
Out-of-range values now land in the extension buckets, contributing correctly to the KL score.

### False positive rate: 2.35%

Validated by sampling 1,700 feature distributions from the exact training baseline histogram (no drift injected) and measuring how often the detector incorrectly fires. Well below the 5% target.

---

## Component 5: Serving API

**File:** `serving/api.py`

### Request flow with timing
```
POST /predict
  ├── Fetch from Redis          ~0.3ms   (HGETALL, single round-trip)
  ├── Merge transaction feats   ~0.01ms  (Python dict update)
  ├── XGBoost inference         ~0.5ms   (predict_proba, single row)
  ├── Record Prometheus metric  ~0.01ms  (in-process counter)
  └── Log to PostgreSQL         ~1ms     (INSERT, non-blocking)
  ─────────────────────────────────────
  Total P99:                    ~5.6ms
```

### Model: XGBoost with class imbalance handling
- Fraud rate: 2.8% → `scale_pos_weight = 34.4` (normal/fraud ratio)
- `eval_metric = aucpr` — average precision is better than ROC-AUC for imbalanced data (ROC-AUC can be misleading when negatives vastly outnumber positives)
- `early_stopping_rounds = 20` — prevents overfitting on the small fraud class

### Prometheus metrics
```
ml_prediction_latency_seconds    histogram  P50/P95/P99 tracking
ml_fraud_score                   histogram  Score distribution over time
ml_predictions_total             counter    Throughput by fraud/normal
ml_feature_drift_score           gauge      Per-feature PSI/KL score
ml_feature_drift_alert           gauge      Binary drift alert (0/1)
ml_redis_feature_keys_total      gauge      Data freshness proxy
ml_feature_retrieval_latency_*   histogram  Redis read latency
```

---

## Database schema

```sql
-- Source of truth
transactions (
    transaction_id, user_id, card_id, amount,
    merchant_category, timestamp, is_fraud
)

-- Point-in-time feature store
feature_snapshots (
    entity_id, entity_type, feature_name,
    feature_value, feature_str, valid_from
)
-- Index: (entity_id, entity_type, feature_name, valid_from DESC)

-- Drift monitoring
drift_scores (
    feature_name, drift_metric, score, threshold,
    is_alert, window_start, window_end, sample_count
)

-- Prediction audit trail
predictions (
    transaction_id, user_id, fraud_score,
    prediction, confidence, features_used, latency_ms
)

-- Training baselines (set once)
feature_baselines (
    feature_name, feature_type, mean, std,
    histogram_bins, histogram_freq, category_dist
)
```

---

## What changes at production scale

| Aspect | This project | Production equivalent |
|:-------|:-------------|:----------------------|
| Transaction ingestion | Python generator | Apache Kafka |
| Feature computation | Python sliding window | Apache Flink / Spark Streaming |
| Online store | Redis Docker | AWS ElastiCache (Redis) |
| Offline store | PostgreSQL Docker | Delta Lake / Feast / Hopsworks |
| Model serving | FastAPI + uvicorn | KServe / BentoML / SageMaker |
| Drift monitoring | Custom PSI/KL | Arize AI / WhyLabs |
| Orchestration | Manual | Apache Airflow |
| CI/CD | None | GitHub Actions + MLflow model registry |

The **feature logic, drift metrics, data model, and API contract** are production-grade and identical to what these systems implement internally — only the infrastructure layer changes.

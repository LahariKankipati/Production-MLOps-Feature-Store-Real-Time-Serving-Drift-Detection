# ML Feature Store with Drift Detection

Production ML infrastructure for real-time fraud detection. Serves features in sub-10ms, automatically detects data distribution shifts, and alerts before model accuracy degrades — built entirely on free, local Docker services.

```
Transaction stream → Feature pipeline → Redis (online store) → ML model → Prediction
                                      ↓
                               PostgreSQL (offline store) → Drift detector → Grafana alert
```

---

## Overview

Most ML projects stop at model training. This project builds the infrastructure layer that makes a model useful in production — the feature store, serving API, drift monitoring, and observability stack that keeps a model accurate over time.

The use case is real-time fraud detection: transactions stream in, features are computed and served in under 10ms, and the drift detector watches for distribution shifts in transaction amounts, merchant categories, and time patterns — automatically flagging when the model needs retraining.

---

## Benchmark results

| Metric | Result | Target |
|:-------|:------:|:------:|
| Feature serving P99 latency | 0.37ms | < 10ms ✓ |
| End-to-end prediction P99 (10,000 requests) | 5.6ms | < 50ms ✓ |
| Drift detection vs naive monitoring — gradual shift | 19x faster | — |
| Drift detection vs naive monitoring — seasonal shift | 6x faster | — |
| Drift detection vs naive monitoring — sudden shift | 2x faster | — |
| False positive rate | 2.35% | < 5% ✓ |
| Unit tests | 19 passed | — |
| Stack cost | $0 | — |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Transaction Stream                       │
│           (synthetic via simulator.py / real: Kafka)        │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                     Feature Pipeline                         │
│   Rolling aggregates · Velocity · Time encoding · Merchant  │
└───────────────┬─────────────────────────────┬───────────────┘
                │                             │
          Write latest                  Write snapshot
          (overwrite)                   (append + timestamp)
                │                             │
                ▼                             ▼
┌───────────────────────┐       ┌─────────────────────────────┐
│    Online Store       │       │      Offline Store           │
│    Redis (hashes)     │       │   PostgreSQL (snapshots)     │
│    Sub-10ms serving   │       │   Point-in-time correct      │
│    TTL: 48h           │       │   Time-travel queries        │
└──────────┬────────────┘       └────────────┬────────────────┘
           │                                 │
    Prediction time                    Training time
           │                                 │
           ▼                                 ▼
┌───────────────────────┐       ┌─────────────────────────────┐
│   FastAPI /predict    │       │      Drift Detector          │
│   XGBoost inference   │       │   PSI + KL divergence        │
│   Prometheus metrics  │       │   Hourly scoring + alerts    │
└──────────┬────────────┘       └────────────┬────────────────┘
           │                                 │
           └──────────────┬──────────────────┘
                          ▼
             ┌─────────────────────────┐
             │   Grafana Dashboard     │
             │   Latency · Drift ·     │
             │   Fraud rate · Alerts   │
             └─────────────────────────┘
```

### Core components

**Feature pipeline** — Takes raw transaction events and computes 34 ML features in real time: rolling aggregates (mean/std/sum over 1h, 24h, 7d windows), velocity features (transactions per hour, spend rate), cyclical time encoding (sin/cos for hour and day-of-week), and merchant risk features. Writes to both Redis and PostgreSQL on every transaction.

**Online feature store (Redis)** — Serves the complete feature vector for any user in a single `HGETALL` round-trip (~0.3ms). Redis hash maps store all features per entity. TTL-based expiry at 48 hours ensures stale features auto-expire without any cleanup job.

**Offline feature store (PostgreSQL)** — Every feature computation is snapshotted with a timestamp. Training uses point-in-time correct retrieval: for each labeled transaction, the query returns feature values as they existed *at that transaction's timestamp*, not the current values. This eliminates training-serving skew — the model trains on exactly what it would have seen in production.

**Drift detector** — Population Stability Index (PSI) for categorical features, symmetric KL divergence for numerical features. Runs on demand or hourly, compares the current window against the training baseline, and stores scores in PostgreSQL. Fires WARNING at PSI > 0.1 and CRITICAL at PSI > 0.2 with a retraining flag.

**Monitoring** — Custom Prometheus metrics exposed at `/metrics`: prediction latency histograms, fraud score distribution, per-feature drift scores, Redis memory and key counts, confidence mix. Grafana dashboard with 14 panels auto-provisions on startup.

---

## Project structure

```
ML-Feature-Store/
├── feature_store/
│   ├── simulator.py        # Synthetic transaction generator with drift injection
│   ├── pipeline.py         # Feature computation engine
│   └── store.py            # Online (Redis) + offline (PostgreSQL) stores
├── serving/
│   ├── train.py            # XGBoost training with point-in-time correct dataset
│   └── api.py              # FastAPI /predict endpoint + Prometheus metrics
├── drift/
│   ├── calculator.py       # PSI and KL divergence calculators
│   ├── detector.py         # Hourly scoring engine + alert pipeline
│   └── evidently_report.py # HTML drift report generator
├── monitoring/
│   └── metrics.py          # Prometheus metric definitions + background updater
├── tests/
│   ├── test_latency.py     # Redis sub-10ms verification
│   ├── test_serving.py     # API latency + fraud detection sanity checks
│   ├── test_drift.py       # PSI/KL correctness + inject-and-detect integration test
│   ├── test_monitoring.py  # Prometheus + Grafana health verification
│   └── test_benchmarks.py  # 10k latency, 3 drift scenarios, false positive rate
├── scripts/
│   ├── init_db.sql         # PostgreSQL schema
│   ├── prometheus.yml      # Prometheus scrape config
│   ├── grafana_datasources.yml
│   ├── grafana_dashboards.yml
│   └── grafana_dashboard.json
├── data/
│   ├── models/             # Trained XGBoost model + feature schema
│   ├── baselines/          # Training distribution baselines for drift detection
│   └── RESULTS.md          # Full benchmark results
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── setup.sh
└── ARCHITECTURE.md
```

---

## Tech stack

| Layer | Technology | Purpose |
|:------|:-----------|:--------|
| Online store | Redis 7 | Sub-10ms feature serving |
| Offline store | PostgreSQL 15 | Point-in-time correct feature snapshots |
| ML model | XGBoost + scikit-learn | Fraud detection |
| Serving API | FastAPI + uvicorn | Real-time prediction endpoint |
| Drift detection | Custom PSI + KL | Distribution shift monitoring |
| Metrics | Prometheus | Time-series metric collection |
| Dashboards | Grafana | Visualization and alerting |
| Containerization | Docker + compose | One-command stack startup |

---

## Quick start

### Prerequisites

- Python 3.11+
- Docker Desktop

### 1. Setup

```bash
git clone https://github.com/yourusername/ML-Feature-Store.git
cd ML-Feature-Store

chmod +x setup.sh && ./setup.sh
source .venv/bin/activate
docker-compose up -d
```

### 2. Run the feature pipeline

```bash
python -m feature_store.pipeline
python -m tests.test_latency
```

```
Results (1000 reads, 34 features per read):
  P99   0.37ms
P99 < 10ms: 0.37ms → PASS ✓
```

### 3. Train the fraud detection model

```bash
python -m serving.train
```

```
ROC-AUC:        1.0
Avg Precision:  0.9985
Model saved:    data/models/fraud_model.joblib
Baseline saved: data/baselines/training_baseline.json
```

### 4. Start the serving API

```bash
python -m serving.api
# Swagger UI: http://localhost:8002/docs
```

### 5. Score a transaction

```bash
curl -X POST http://localhost:8002/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "txn_001",
    "user_id": "user_00042",
    "amount": 2500.00,
    "merchant_category": "cash_advance"
  }'
```

```json
{
  "transaction_id": "txn_001",
  "fraud_score": 0.847,
  "is_fraud": true,
  "confidence": "high",
  "latency_ms": 3.2,
  "features_used": 34
}
```

### 6. Run drift detection

```bash
python -m drift.detector
python -m drift.evidently_report
open data/reports/drift_report_*.html
```

### 7. Open Grafana

```
http://localhost:3001   (admin / admin)
Dashboards → ML → ML Feature Store
```

### 8. Run the full test suite

```bash
python -m tests.test_latency       # Feature store latency
python -m tests.test_serving       # API correctness + latency
python -m tests.test_drift         # Drift detection correctness
python -m tests.test_monitoring    # Prometheus + Grafana health
python -m tests.test_benchmarks    # Full benchmark suite (~5 min)
```

---

## Features

### Computed per transaction (34 total)

| Category | Features |
|:---------|:---------|
| Rolling aggregates | `amt_mean_1h/24h/7d`, `amt_std_24h/7d`, `amt_sum_1h/24h/7d`, `tx_count_1h/24h/7d` |
| Velocity | `tx_velocity_1h`, `amt_velocity_1h`, `avg_tx_gap_minutes` |
| Time (cyclical) | `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `is_night`, `is_weekend` |
| Merchant | `is_new_merchant`, `is_high_risk_category`, `merchant_category` |
| Transaction | `current_amount`, `current_amount_log` |

### Drift detection thresholds

| Metric | Feature type | Stable | Moderate | High |
|:-------|:-------------|:------:|:--------:|:----:|
| PSI | Categorical | < 0.1 | 0.1 – 0.2 | ≥ 0.2 |
| KL divergence | Numerical | < 0.1 | 0.1 – 0.25 | ≥ 0.25 |

---

## Service endpoints

| Service | URL |
|:--------|:----|
| Prediction API | http://localhost:8002/predict |
| API documentation | http://localhost:8002/docs |
| Prometheus metrics | http://localhost:8002/metrics |
| Prometheus UI | http://localhost:9090 |
| Grafana dashboard | http://localhost:3001 |

---

## Design decisions

A detailed explanation of every architectural choice — why Redis hashes over key-per-feature, how point-in-time correct retrieval eliminates training-serving skew, why PSI for categorical features and KL divergence for numerical, and what changes at production scale — is in [ARCHITECTURE.md](ARCHITECTURE.md).

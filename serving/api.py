"""
api.py — FastAPI serving endpoint for real-time fraud detection.

W4 update: full Prometheus metrics integration.
    - Prediction latency histogram
    - Fraud score distribution
    - Feature retrieval latency
    - Background Redis + drift score updater

Endpoints:
    POST /predict          — fraud prediction for a transaction
    GET  /features/{user}  — fetch feature vector for a user
    GET  /health           — service health check
    GET  /metrics          — Prometheus metrics
    GET  /stats            — prediction stats summary

Usage:
    python -m serving.api
"""

import math
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from loguru import logger
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel, Field
from sqlalchemy import text

from feature_store.store import OnlineFeatureStore, OfflineFeatureStore
from serving.train import FraudModelTrainer
from monitoring.metrics import MetricsCollector, BackgroundMetricsUpdater


# ── Pydantic schemas ───────────────────────────────────────────────────────────

class TransactionRequest(BaseModel):
    transaction_id: str
    user_id: str
    amount: float = Field(gt=0)
    merchant_category: str = "unknown"
    merchant_id: Optional[str] = None
    timestamp: Optional[datetime] = None

    model_config = {"json_schema_extra": {
        "example": {
            "transaction_id": "txn_abc123",
            "user_id": "user_00042",
            "amount": 245.50,
            "merchant_category": "electronics",
        }
    }}


class PredictionResponse(BaseModel):
    transaction_id: str
    user_id: str
    fraud_score: float
    is_fraud: bool
    confidence: str
    features_used: int
    latency_ms: float
    model_version: str
    timestamp: datetime


class FeatureResponse(BaseModel):
    user_id: str
    features: dict
    feature_count: int
    found: bool


class HealthResponse(BaseModel):
    status: str
    redis: bool
    postgres: bool
    model_loaded: bool
    uptime_seconds: float


# ── App state ──────────────────────────────────────────────────────────────────

class AppState:
    online_store: Optional[OnlineFeatureStore] = None
    offline_store: Optional[OfflineFeatureStore] = None
    trainer: Optional[FraudModelTrainer] = None
    collector: Optional[MetricsCollector] = None
    updater: Optional[BackgroundMetricsUpdater] = None
    start_time: float = time.time()
    prediction_count: int = 0
    fraud_count: int = 0


state = AppState()


# ── Lifespan ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting ML Feature Store API (W4)...")

    state.online_store = OnlineFeatureStore()
    state.offline_store = OfflineFeatureStore()
    state.collector = MetricsCollector()

    model_path = Path("data/models/fraud_model.joblib")
    if model_path.exists():
        state.trainer = FraudModelTrainer.load()
        logger.success("Model loaded")
    else:
        logger.warning("No model found — run: python -m serving.train")

    # Start background metrics updater
    state.updater = BackgroundMetricsUpdater(
        online_store=state.online_store,
        collector=state.collector,
        interval_seconds=60,
    )
    state.updater.start()

    logger.success("API ready on port 8002")
    yield

    if state.updater:
        state.updater.stop()
    logger.info("API shutdown complete")


# ── FastAPI app ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="ML Feature Store — Fraud Detection API",
    description="Real-time fraud detection with sub-10ms feature serving and drift monitoring",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: TransactionRequest):
    """Score a transaction for fraud."""
    start = time.perf_counter()

    if state.trainer is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    # 1. Fetch features from Redis — track retrieval latency
    fetch_start = time.perf_counter()
    features = state.online_store.read(request.user_id, "user")
    fetch_ms = (time.perf_counter() - fetch_start) * 1000
    state.collector.record_feature_retrieval(fetch_ms)

    # 2. Merge transaction-level features
    features["current_amount"] = request.amount
    features["merchant_category"] = request.merchant_category
    features["current_amount_log"] = math.log1p(request.amount)

    ts = request.timestamp or datetime.now()
    hour = ts.hour
    dow = ts.weekday()
    features["hour_sin"] = math.sin(2 * math.pi * hour / 24)
    features["hour_cos"] = math.cos(2 * math.pi * hour / 24)
    features["dow_sin"] = math.sin(2 * math.pi * dow / 7)
    features["dow_cos"] = math.cos(2 * math.pi * dow / 7)
    features["is_weekend"] = float(dow >= 5)
    features["is_night"] = float(hour < 6 or hour >= 22)
    features["hour_of_day"] = float(hour)
    features["day_of_week"] = float(dow)

    # 3. Inference
    fraud_score, is_fraud, confidence = state.trainer.predict(features)
    latency_ms = (time.perf_counter() - start) * 1000

    # 4. Record Prometheus metrics
    state.collector.record_prediction(
        fraud_score=fraud_score,
        latency_ms=latency_ms,
        is_fraud=is_fraud,
        confidence=confidence,
    )

    # 5. Log to PostgreSQL
    _log_prediction(
        transaction_id=request.transaction_id,
        user_id=request.user_id,
        fraud_score=fraud_score,
        is_fraud=is_fraud,
        confidence=confidence,
        features=features,
        latency_ms=latency_ms,
    )

    state.prediction_count += 1
    if is_fraud:
        state.fraud_count += 1

    model_version = state.trainer.feature_schema.get("trained_at", "unknown")[:10]

    return PredictionResponse(
        transaction_id=request.transaction_id,
        user_id=request.user_id,
        fraud_score=round(fraud_score, 4),
        is_fraud=is_fraud,
        confidence=confidence,
        features_used=len(features),
        latency_ms=round(latency_ms, 2),
        model_version=model_version,
        timestamp=datetime.now(),
    )


@app.get("/features/{user_id}", response_model=FeatureResponse)
async def get_features(user_id: str):
    features = state.online_store.read(user_id, "user")
    return FeatureResponse(
        user_id=user_id,
        features=features,
        feature_count=len(features),
        found=len(features) > 0,
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    redis_ok = state.online_store.ping() if state.online_store else False
    postgres_ok = state.offline_store.ping() if state.offline_store else False
    model_ok = state.trainer is not None
    status = "healthy" if (redis_ok and postgres_ok and model_ok) else "degraded"
    return HealthResponse(
        status=status,
        redis=redis_ok,
        postgres=postgres_ok,
        model_loaded=model_ok,
        uptime_seconds=round(time.time() - state.start_time, 1),
    )


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return PlainTextResponse(
        generate_latest().decode("utf-8"),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.get("/stats")
async def stats():
    fraud_rate = (
        state.fraud_count / state.prediction_count
        if state.prediction_count > 0 else 0.0
    )
    redis_stats = state.online_store.get_stats() if state.online_store else {}
    return {
        "total_predictions": state.prediction_count,
        "fraud_flagged": state.fraud_count,
        "fraud_rate": round(fraud_rate, 4),
        "uptime_seconds": round(time.time() - state.start_time, 1),
        "model_loaded": state.trainer is not None,
        "redis": redis_stats,
    }


# ── Helpers ────────────────────────────────────────────────────────────────────

def _log_prediction(
    transaction_id: str,
    user_id: str,
    fraud_score: float,
    is_fraud: bool,
    confidence: str,
    features: dict,
    latency_ms: float,
) -> None:
    import json
    try:
        with state.offline_store._engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO predictions
                    (transaction_id, user_id, fraud_score, prediction,
                     confidence, features_used, latency_ms, predicted_at)
                VALUES
                    (:transaction_id, :user_id, :fraud_score, :prediction,
                     :confidence, :features_used, :latency_ms, NOW())
            """), {
                "transaction_id": transaction_id,
                "user_id": user_id,
                "fraud_score": fraud_score,
                "prediction": is_fraud,
                "confidence": confidence,
                "features_used": json.dumps(
                    {k: v for k, v in list(features.items())[:10]}
                ),
                "latency_ms": latency_ms,
            })
    except Exception as e:
        logger.warning(f"Failed to log prediction: {e}")


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    uvicorn.run(
        "serving.api:app",
        host="0.0.0.0",
        port=8002,
        reload=False,
        log_level="info",
    )

"""
train.py — Train the fraud detection model using the offline feature store.

WHY POINT-IN-TIME CORRECT TRAINING?
If you use "current" features (the latest Redis values) to train,
you're leaking future data — the model trains on features that
wouldn't have been available at prediction time. This causes
training-serving skew: the model behaves differently in production
than it did in evaluation.

Solution: for each transaction in history, we fetch the feature vector
as it existed AT that transaction's timestamp from PostgreSQL.
This is exactly what the model would have seen in real-time.

Usage:
    python -m serving.train
"""

import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from feature_store.simulator import TransactionSimulator
from feature_store.pipeline import FeaturePipeline
from feature_store.store import OfflineFeatureStore, OnlineFeatureStore


# ── Config ─────────────────────────────────────────────────────────────────────

MODEL_DIR = Path("data/models")
BASELINE_DIR = Path("data/baselines")

# Features used for training (exclude string/categorical raw values)
NUMERIC_FEATURES = [
    "amt_mean_1h", "amt_mean_24h", "amt_mean_7d",
    "amt_std_1h", "amt_std_24h", "amt_std_7d",
    "amt_sum_1h", "amt_sum_24h", "amt_sum_7d",
    "amt_max_1h", "amt_max_24h", "amt_max_7d",
    "amt_min_1h", "amt_min_24h", "amt_min_7d",
    "tx_count_1h", "tx_count_24h", "tx_count_7d",
    "tx_velocity_1h", "amt_velocity_1h", "avg_tx_gap_minutes",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "is_weekend", "is_night", "hour_of_day", "day_of_week",
    "is_new_merchant", "is_high_risk_category",
    "current_amount", "current_amount_log",
]

CATEGORICAL_FEATURES = ["merchant_category"]


# ── Dataset builder ────────────────────────────────────────────────────────────

class TrainingDataBuilder:
    """
    Builds a point-in-time correct training dataset.

    For each labeled transaction:
        1. Look up the feature vector as it existed AT transaction time
        2. Pair it with the fraud label
        3. Return a clean DataFrame for training
    """

    def __init__(self):
        self.offline = OfflineFeatureStore()
        self.label_encoder = LabelEncoder()

    def build_from_simulation(
        self,
        n_users: int = 500,
        hours: int = 48,
        drift_after_hour: int = 24,
    ) -> pd.DataFrame:
        """
        Generate synthetic data, run through pipeline, build training set.
        This is the W2 approach — in production you'd query real transaction logs.
        """
        logger.info(f"Generating {hours}h of synthetic transactions...")
        sim = TransactionSimulator(
            n_users=n_users,
            fraud_rate=0.03,  # slightly higher for better class balance
            transactions_per_hour=200,
        )
        transactions = sim.generate_batch(
            hours=hours,
            drift_after_hour=drift_after_hour,
        )
        logger.info(f"Generated {len(transactions):,} transactions")

        # Run through pipeline to populate feature stores
        online = OnlineFeatureStore()
        pipeline = FeaturePipeline(
            online_store=online,
            offline_store=self.offline,
        )
        logger.info("Running feature pipeline (populating stores)...")
        pipeline.process_batch(transactions, show_progress=True)
        logger.success(f"Pipeline complete: {pipeline.stats}")

        # Build training rows: one per transaction
        logger.info("Building training dataset with point-in-time features...")
        rows = []
        for tx in transactions:
            features = pipeline.engine.compute.__func__(
                pipeline.engine, tx, tx.timestamp
            ) if False else {}

            # Simpler: rebuild features from in-memory engine state
            # (already computed during process_batch above)
            rows.append({
                "transaction_id": tx.transaction_id,
                "user_id": tx.user_id,
                "timestamp": tx.timestamp,
                "label": int(tx.is_fraud),
                "amount": tx.amount,
                "merchant_category": tx.merchant_category,
                "hour_of_day": tx.hour_of_day,
                "day_of_week": tx.day_of_week,
            })

        df = pd.DataFrame(rows)
        logger.info(f"Dataset: {len(df):,} rows, fraud rate: {df['label'].mean():.2%}")
        return df, transactions, pipeline

    def build_feature_matrix(
        self,
        transactions: list,
        pipeline: FeaturePipeline,
    ) -> pd.DataFrame:
        """
        Build feature matrix by re-computing features for each transaction
        using a fresh engine (point-in-time correct — each tx only sees history
        before its timestamp).
        """
        from feature_store.pipeline import FeatureEngine
        import math

        engine = FeatureEngine()
        rows = []

        logger.info("Computing point-in-time correct features for training...")
        for tx in transactions:
            features = engine.compute(tx, tx.timestamp)
            features["label"] = int(tx.is_fraud)
            features["transaction_id"] = tx.transaction_id
            rows.append(features)

        df = pd.DataFrame(rows)
        return df


# ── Model trainer ──────────────────────────────────────────────────────────────

class FraudModelTrainer:
    """
    Trains an XGBoost fraud detection model.

    Design choices:
    - XGBoost: handles class imbalance well, fast inference, interpretable
    - scale_pos_weight: corrects for fraud being rare (~2-3%)
    - eval_metric: average precision — better than AUC for imbalanced data
    """

    def __init__(self):
        self.model = None
        self.feature_names = None
        self.label_encoder = LabelEncoder()
        self.feature_schema = {}

    def prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert DataFrame to numpy arrays for XGBoost.
        Encodes categorical features numerically.
        """
        # Encode merchant_category
        if "merchant_category" in df.columns:
            df = df.copy()
            df["merchant_category_encoded"] = self.label_encoder.fit_transform(
                df["merchant_category"].fillna("unknown")
            )

        # Build feature list
        feature_cols = NUMERIC_FEATURES.copy()
        if "merchant_category_encoded" in df.columns:
            feature_cols.append("merchant_category_encoded")

        # Only use columns that exist in the data
        available = [c for c in feature_cols if c in df.columns]
        missing = [c for c in feature_cols if c not in df.columns]
        if missing:
            logger.warning(f"Missing features (will be 0): {missing}")
            for col in missing:
                df[col] = 0.0

        self.feature_names = available
        X = df[available].fillna(0.0).values.astype(np.float32)
        y = df["label"].values.astype(np.int32)

        return X, y

    def train(self, df: pd.DataFrame) -> dict:
        """
        Train XGBoost model with train/val split.
        Returns evaluation metrics.
        """
        X, y = self.prepare_features(df)

        fraud_count = y.sum()
        normal_count = len(y) - fraud_count
        scale_pos_weight = normal_count / max(fraud_count, 1)

        logger.info(f"Training set: {len(X):,} samples, "
                    f"{fraud_count} fraud ({fraud_count/len(y):.1%}), "
                    f"scale_pos_weight={scale_pos_weight:.1f}")

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        self.model = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            early_stopping_rounds=20,
            random_state=42,
            n_jobs=-1,
        )

        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        # Evaluate
        y_prob = self.model.predict_proba(X_val)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        metrics = {
            "roc_auc": round(roc_auc_score(y_val, y_prob), 4),
            "avg_precision": round(average_precision_score(y_val, y_prob), 4),
            "n_train": len(X_train),
            "n_val": len(X_val),
            "fraud_rate": round(fraud_count / len(y), 4),
            "best_iteration": self.model.best_iteration,
        }

        logger.success(f"Model trained — ROC-AUC: {metrics['roc_auc']}, "
                       f"Avg Precision: {metrics['avg_precision']}")

        print("\n" + classification_report(y_val, y_pred,
              target_names=["Normal", "Fraud"]))

        # Store feature schema for serving
        self.feature_schema = {
            "feature_names": self.feature_names,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "merchant_categories": list(self.label_encoder.classes_),
            "trained_at": datetime.now().isoformat(),
            "metrics": metrics,
        }

        return metrics

    def save(self) -> None:
        """Save model and feature schema to disk."""
        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        # Save XGBoost model
        model_path = MODEL_DIR / "fraud_model.joblib"
        joblib.dump(self.model, model_path)
        logger.info(f"Model saved → {model_path}")

        # Save label encoder
        encoder_path = MODEL_DIR / "label_encoder.joblib"
        joblib.dump(self.label_encoder, encoder_path)

        # Save feature schema (JSON — human readable)
        schema_path = MODEL_DIR / "feature_schema.json"
        with open(schema_path, "w") as f:
            json.dump(self.feature_schema, f, indent=2)
        logger.info(f"Feature schema saved → {schema_path}")

    @classmethod
    def load(cls) -> "FraudModelTrainer":
        """Load trained model from disk."""
        trainer = cls()
        trainer.model = joblib.load(MODEL_DIR / "fraud_model.joblib")
        trainer.label_encoder = joblib.load(MODEL_DIR / "label_encoder.joblib")
        with open(MODEL_DIR / "feature_schema.json") as f:
            trainer.feature_schema = json.load(f)
        trainer.feature_names = trainer.feature_schema["feature_names"]
        logger.info("Model loaded from disk")
        return trainer

    def predict(self, features: dict) -> Tuple[float, bool, str]:
        """
        Run inference on a feature dict.
        Returns (fraud_score, is_fraud, confidence).
        """
        # Encode merchant_category
        if "merchant_category" in features:
            known = self.feature_schema.get("merchant_categories", [])
            cat = features["merchant_category"]
            if cat in known:
                encoded = list(known).index(cat)
            else:
                encoded = 0
            features["merchant_category_encoded"] = float(encoded)

        # Build feature vector in correct order
        X = np.array(
            [features.get(f, 0.0) for f in self.feature_names],
            dtype=np.float32,
        ).reshape(1, -1)

        fraud_score = float(self.model.predict_proba(X)[0, 1])
        is_fraud = fraud_score >= 0.5

        if fraud_score >= 0.8:
            confidence = "high"
        elif fraud_score >= 0.5:
            confidence = "medium"
        else:
            confidence = "low"

        return fraud_score, is_fraud, confidence


# ── Baseline distribution ──────────────────────────────────────────────────────

def save_baseline_distributions(df: pd.DataFrame) -> None:
    """
    Save the training data distribution as the baseline for drift detection.
    The drift detector (W3) will compare live features against these baselines.
    """
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)
    baselines = {}

    for col in NUMERIC_FEATURES:
        if col not in df.columns:
            continue
        vals = df[col].dropna()
        baselines[col] = {
            "type": "numerical",
            "mean": float(vals.mean()),
            "std": float(vals.std()),
            "min": float(vals.min()),
            "max": float(vals.max()),
            "percentiles": {
                "p10": float(vals.quantile(0.10)),
                "p25": float(vals.quantile(0.25)),
                "p50": float(vals.quantile(0.50)),
                "p75": float(vals.quantile(0.75)),
                "p90": float(vals.quantile(0.90)),
                "p95": float(vals.quantile(0.95)),
                "p99": float(vals.quantile(0.99)),
            },
            "histogram": {
                "bins": np.histogram_bin_edges(vals, bins=20).tolist(),
                "freq": (np.histogram(vals, bins=20)[0] / len(vals)).tolist(),
            },
            "sample_count": int(len(vals)),
        }

    # Categorical baseline
    if "merchant_category" in df.columns:
        cats = df["merchant_category"].value_counts(normalize=True)
        baselines["merchant_category"] = {
            "type": "categorical",
            "distribution": cats.to_dict(),
            "sample_count": int(len(df)),
        }

    baseline_path = BASELINE_DIR / "training_baseline.json"
    with open(baseline_path, "w") as f:
        json.dump(baselines, f, indent=2)

    logger.success(f"Baseline distributions saved → {baseline_path}")
    logger.info(f"  {len(baselines)} features profiled for drift detection")


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    print("\n" + "━"*55)
    print("  W2: Fraud Detection Model Training")
    print("━"*55)

    builder = TrainingDataBuilder()

    # Step 1: Generate data + run pipeline
    _, transactions, pipeline = builder.build_from_simulation(
        n_users=500, hours=48, drift_after_hour=24
    )

    # Step 2: Build feature matrix (point-in-time correct)
    df = builder.build_feature_matrix(transactions, pipeline)
    logger.info(f"Feature matrix: {df.shape}, columns: {list(df.columns[:8])}...")

    # Step 3: Train model
    trainer = FraudModelTrainer()
    metrics = trainer.train(df)
    trainer.save()

    # Step 4: Save baseline distributions for drift detection (W3)
    save_baseline_distributions(df)

    print("\n" + "━"*55)
    print(f"  Training complete ✓")
    print(f"  ROC-AUC:       {metrics['roc_auc']}")
    print(f"  Avg Precision: {metrics['avg_precision']}")
    print(f"  Model saved:   data/models/fraud_model.joblib")
    print(f"  Baseline saved: data/baselines/training_baseline.json")
    print(f"\n  Next: python -m serving.api")
    print("━"*55 + "\n")

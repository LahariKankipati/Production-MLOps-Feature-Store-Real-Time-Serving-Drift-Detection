-- ── Offline Feature Store Schema ──────────────────────────────────────────

-- Raw transactions table (source of truth)
CREATE TABLE IF NOT EXISTS transactions (
    id              SERIAL PRIMARY KEY,
    transaction_id  VARCHAR(64) UNIQUE NOT NULL,
    user_id         VARCHAR(64) NOT NULL,
    card_id         VARCHAR(64) NOT NULL,
    amount          FLOAT NOT NULL,
    merchant_id     VARCHAR(64),
    merchant_category VARCHAR(32),
    timestamp       TIMESTAMPTZ NOT NULL,
    is_fraud        BOOLEAN DEFAULT FALSE,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

-- Feature snapshots — point-in-time correct feature store
-- Every time features are computed, a snapshot is saved here.
-- Time-travel queries: "give me features for user X as of timestamp T"
-- This eliminates training-serving skew.
CREATE TABLE IF NOT EXISTS feature_snapshots (
    id              SERIAL PRIMARY KEY,
    entity_id       VARCHAR(64) NOT NULL,   -- user_id or card_id
    entity_type     VARCHAR(16) NOT NULL,   -- 'user' or 'card'
    feature_name    VARCHAR(64) NOT NULL,
    feature_value   FLOAT,
    feature_str     VARCHAR(256),           -- for categorical features
    computed_at     TIMESTAMPTZ NOT NULL,   -- when this was computed
    valid_from      TIMESTAMPTZ NOT NULL,   -- feature is valid from this time
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

-- Index for fast time-travel queries
CREATE INDEX idx_feature_snapshots_entity_time
    ON feature_snapshots (entity_id, entity_type, feature_name, valid_from DESC);

-- Drift scores — PSI and KL divergence per feature, per hour
CREATE TABLE IF NOT EXISTS drift_scores (
    id              SERIAL PRIMARY KEY,
    feature_name    VARCHAR(64) NOT NULL,
    drift_metric    VARCHAR(16) NOT NULL,   -- 'psi' or 'kl_divergence'
    score           FLOAT NOT NULL,
    threshold       FLOAT NOT NULL,         -- 0.1 = moderate, 0.2 = high
    is_alert        BOOLEAN DEFAULT FALSE,
    window_start    TIMESTAMPTZ NOT NULL,
    window_end      TIMESTAMPTZ NOT NULL,
    sample_count    INTEGER,
    computed_at     TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_drift_scores_feature_time
    ON drift_scores (feature_name, computed_at DESC);

-- Model predictions log — every prediction stored here
CREATE TABLE IF NOT EXISTS predictions (
    id              SERIAL PRIMARY KEY,
    transaction_id  VARCHAR(64),
    user_id         VARCHAR(64),
    fraud_score     FLOAT NOT NULL,         -- model output 0.0–1.0
    prediction      BOOLEAN NOT NULL,       -- threshold applied
    confidence      VARCHAR(16),            -- 'high' / 'medium' / 'low'
    features_used   JSONB,                  -- snapshot of features at prediction time
    latency_ms      FLOAT,
    predicted_at    TIMESTAMPTZ DEFAULT NOW()
);

-- Training baseline distributions — stored once after model training
-- Used by drift detector to compare current vs training distribution
CREATE TABLE IF NOT EXISTS feature_baselines (
    id              SERIAL PRIMARY KEY,
    feature_name    VARCHAR(64) UNIQUE NOT NULL,
    feature_type    VARCHAR(16) NOT NULL,   -- 'numerical' or 'categorical'
    mean            FLOAT,
    std             FLOAT,
    min_val         FLOAT,
    max_val         FLOAT,
    percentiles     JSONB,                  -- {p10, p25, p50, p75, p90, p95, p99}
    histogram_bins  JSONB,                  -- bin edges for PSI computation
    histogram_freq  JSONB,                  -- relative frequencies per bin
    category_dist   JSONB,                  -- {category: frequency} for categorical
    sample_count    INTEGER,
    computed_at     TIMESTAMPTZ DEFAULT NOW()
);

-- ── Useful views ─────────────────────────────────────────────────────────────

-- Latest drift scores per feature
CREATE OR REPLACE VIEW latest_drift AS
    SELECT DISTINCT ON (feature_name)
        feature_name, drift_metric, score, threshold, is_alert, computed_at
    FROM drift_scores
    ORDER BY feature_name, computed_at DESC;

-- Recent prediction stats
CREATE OR REPLACE VIEW prediction_stats AS
    SELECT
        DATE_TRUNC('hour', predicted_at) AS hour,
        COUNT(*) AS total_predictions,
        SUM(CASE WHEN prediction THEN 1 ELSE 0 END) AS fraud_count,
        AVG(fraud_score) AS avg_fraud_score,
        AVG(latency_ms) AS avg_latency_ms,
        PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY latency_ms) AS p99_latency_ms
    FROM predictions
    GROUP BY 1
    ORDER BY 1 DESC;

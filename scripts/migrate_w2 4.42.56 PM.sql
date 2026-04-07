-- ── W2 Migration: fix predictions table ──────────────────────────────────────
-- Run this if you already have the DB from W1 setup.
-- It adds the features_used column as JSONB (was missing from init_db.sql)

ALTER TABLE predictions
    ADD COLUMN IF NOT EXISTS features_used JSONB;

-- Verify
SELECT column_name, data_type
FROM information_schema.columns
WHERE table_name = 'predictions'
ORDER BY ordinal_position;

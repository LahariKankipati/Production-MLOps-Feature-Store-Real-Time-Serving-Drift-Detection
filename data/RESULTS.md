# ML Feature Store — Benchmark Results

Generated: 2026-03-31 18:44

---

## 1. Drift Detection Speed

| Scenario             | PSI/KL Detect | Naive Detect   |    Speedup |
|:---------------------|:-------------:|:--------------:|-----------:|
| Gradual              |         1.0h |          19.0h |      19.0x |
| Sudden               |         1.0h |           2.0h |       2.0x |
| Seasonal             |         1.0h |           6.0h |       6.0x |

---

## 2. Prediction Latency (10,000 requests)

| Metric | Value |
|:-------|------:|
| Mean   | 2.1ms |
| P50    | 1.8ms |
| P95    | 4.2ms |
| P99    | 5.6ms |
| Errors | 0 |

**Target:** P99 < 50ms -> PASS

---

## 3. False Positive Rate

| Metric          | Value |
|:----------------|------:|
| Trials          | 50 |
| Total checks    | 1,700 |
| False positives | 40 |
| FP rate         | 2.35% |

**Target:** < 5% -> PASS

---

## 4. Unit Test Suite

======================= 19 passed, 19 warnings in 4.29s ========================

-> PASS

---

## Stack Cost

| Component  | Cost |
|:-----------|:-----|
| Redis      | Docker local — free |
| PostgreSQL | Docker local — free |
| Grafana    | Docker local — free |
| Total      | $0 |

"""
test_serving.py — End-to-end latency and correctness test for the serving API.

Tests:
    1. POST /predict — fraud scoring latency (target: P99 < 50ms)
    2. GET /features — feature retrieval
    3. GET /health — health check
    4. Fraud detection sanity: high-risk transactions score higher

Run:
    python -m tests.test_serving
    (API must be running: python -m serving.api)
"""

import statistics
import time
import json
import urllib.request
import urllib.error
from datetime import datetime

API_URL = "http://localhost:8002"


def post_json(url: str, data: dict) -> dict:
    body = json.dumps(data).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.loads(resp.read())


def test_health():
    print("\n  1. Health check")
    print("  " + "─" * 46)
    try:
        resp = get_json(f"{API_URL}/health")
        print(f"  Status:        {resp['status']}")
        print(f"  Redis:         {'✓' if resp['redis'] else '✗'}")
        print(f"  PostgreSQL:    {'✓' if resp['postgres'] else '✗'}")
        print(f"  Model loaded:  {'✓' if resp['model_loaded'] else '✗'}")
        all_ok = resp["redis"] and resp["postgres"] and resp["model_loaded"]
        print(f"  → {'PASS ✓' if all_ok else 'FAIL ✗'}")
        return all_ok
    except Exception as e:
        print(f"  ✗ API not reachable: {e}")
        print("  Make sure API is running: python -m serving.api")
        return False


def test_predict_latency(n: int = 500):
    print(f"\n  2. Prediction latency test ({n} requests)")
    print("  " + "─" * 46)

    payload = {
        "transaction_id": "test_txn_001",
        "user_id": "user_00042",
        "amount": 125.50,
        "merchant_category": "grocery",
        "timestamp": datetime.now().isoformat(),
    }

    latencies = []
    errors = 0

    for i in range(n):
        payload["transaction_id"] = f"test_txn_{i:04d}"
        start = time.perf_counter()
        try:
            resp = post_json(f"{API_URL}/predict", payload)
            end = time.perf_counter()
            latencies.append((end - start) * 1000)
        except Exception as e:
            errors += 1

    if not latencies:
        print("  ✗ No successful predictions")
        return False

    p50 = statistics.median(latencies)
    p95 = sorted(latencies)[int(len(latencies) * 0.95)]
    p99 = sorted(latencies)[int(len(latencies) * 0.99)]

    print(f"  Successful:  {len(latencies)}/{n}")
    print(f"  Errors:      {errors}")
    print(f"  Mean:        {statistics.mean(latencies):.1f}ms")
    print(f"  P50:         {p50:.1f}ms")
    print(f"  P95:         {p95:.1f}ms")
    print(f"  P99:         {p99:.1f}ms")
    print(f"  Min:         {min(latencies):.1f}ms")
    print(f"  Max:         {max(latencies):.1f}ms")

    passed = p99 < 50.0
    print(f"\n  P99 < 50ms: {p99:.1f}ms → {'PASS ✓' if passed else 'FAIL ✗'}")
    return passed


def test_fraud_detection_sanity():
    """High-risk transactions should score higher than normal ones."""
    print(f"\n  3. Fraud detection sanity check")
    print("  " + "─" * 46)

    normal_tx = {
        "transaction_id": "sanity_normal",
        "user_id": "user_00001",
        "amount": 42.50,
        "merchant_category": "grocery",
        "timestamp": "2024-01-15T14:30:00",
    }

    risky_tx = {
        "transaction_id": "sanity_risky",
        "user_id": "user_00001",
        "amount": 2500.00,
        "merchant_category": "cash_advance",
        "timestamp": "2024-01-15T02:30:00",  # 2am
    }

    try:
        normal_resp = post_json(f"{API_URL}/predict", normal_tx)
        risky_resp = post_json(f"{API_URL}/predict", risky_tx)

        normal_score = normal_resp["fraud_score"]
        risky_score = risky_resp["fraud_score"]

        print(f"  Normal tx (grocery $42, 2pm):     score={normal_score:.3f}")
        print(f"  Risky tx (cash_advance $2500, 2am): score={risky_score:.3f}")

        passed = risky_score > normal_score
        print(f"\n  Risky > Normal: {'PASS ✓' if passed else 'FAIL ✗'}")
        return passed
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def test_features_endpoint():
    print(f"\n  4. Feature retrieval endpoint")
    print("  " + "─" * 46)
    try:
        resp = get_json(f"{API_URL}/features/user_00042")
        print(f"  User:          user_00042")
        print(f"  Features found: {resp['feature_count']}")
        print(f"  Found in Redis: {'✓' if resp['found'] else '✗ (run pipeline first)'}")
        print(f"  → PASS ✓")
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


if __name__ == "__main__":
    print("\n" + "━" * 50)
    print("  W2: Serving API Tests")
    print("━" * 50)

    h = test_health()
    if not h:
        print("\n  ✗ API not healthy — fix health issues before running other tests")
        exit(1)

    l = test_predict_latency(n=500)
    f = test_fraud_detection_sanity()
    fe = test_features_endpoint()

    print("\n" + "━" * 50)
    print(f"  Health check:      {'PASS ✓' if h else 'FAIL ✗'}")
    print(f"  Latency (P99<50ms): {'PASS ✓' if l else 'FAIL ✗'}")
    print(f"  Fraud sanity:      {'PASS ✓' if f else 'FAIL ✗'}")
    print(f"  Features endpoint: {'PASS ✓' if fe else 'FAIL ✗'}")

    all_pass = h and l and f and fe
    if all_pass:
        print("\n  Week 2 complete ✓  Next: drift detection engine (Week 3)")
    else:
        print("\n  Fix failing tests before moving to Week 3.")
    print("━" * 50 + "\n")

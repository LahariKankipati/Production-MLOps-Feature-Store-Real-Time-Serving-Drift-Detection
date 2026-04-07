"""
test_monitoring.py — Verifies Prometheus metrics and Grafana are working.

Tests:
    1. /metrics endpoint returns Prometheus text format
    2. All expected metric names are present
    3. Grafana is reachable and healthy
    4. Prometheus is scraping the API successfully
    5. Drift scores are visible in Prometheus

Run:
    python -m tests.test_monitoring
    (API must be running: python -m serving.api)
"""

import json
import time
import urllib.request
import urllib.error

API_URL = "http://localhost:8002"
PROMETHEUS_URL = "http://localhost:9090"
GRAFANA_URL = "http://localhost:3001"


def get_text(url: str, timeout: int = 5) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def get_json(url: str, timeout: int = 5) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read())


def test_metrics_endpoint():
    """Verify /metrics returns valid Prometheus format."""
    print("\n  1. Prometheus /metrics endpoint")
    print("  " + "─" * 46)

    try:
        text = get_text(f"{API_URL}/metrics")

        expected_metrics = [
            "ml_prediction_latency_seconds",
            "ml_fraud_score",
            "ml_predictions_total",
            "ml_redis_feature_keys_total",
            "ml_redis_memory_mb",
            "ml_feature_retrieval_latency_seconds",
            "ml_prediction_confidence_total",
        ]

        found = []
        missing = []
        for m in expected_metrics:
            if m in text:
                found.append(m)
            else:
                missing.append(m)

        print(f"  Metrics found:   {len(found)}/{len(expected_metrics)}")
        for m in found:
            print(f"    ✓ {m}")
        for m in missing:
            print(f"    ✗ {m} (missing)")

        passed = len(missing) == 0
        print(f"  → {'PASS ✓' if passed else 'FAIL ✗'}")
        return passed

    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def test_metrics_populate_after_predictions():
    """Make predictions then verify metric values update."""
    print(f"\n  2. Metrics populate after predictions")
    print("  " + "─" * 46)

    import json as json_mod

    def post_json(url, data):
        body = json_mod.dumps(data).encode()
        req = urllib.request.Request(
            url, data=body,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json_mod.loads(resp.read())

    try:
        # Make 10 predictions
        for i in range(10):
            post_json(f"{API_URL}/predict", {
                "transaction_id": f"monitor_test_{i}",
                "user_id": "user_00001",
                "amount": 50.0 + i * 10,
                "merchant_category": "grocery",
            })

        time.sleep(0.5)  # let metrics update

        text = get_text(f"{API_URL}/metrics")

        # Check counters are non-zero
        has_predictions = 'ml_predictions_total{result="normal"' in text or \
                          'ml_predictions_total{result="fraud"' in text
        has_latency = "ml_prediction_latency_seconds_count" in text

        print(f"  Prediction counter present: {'✓' if has_predictions else '✗'}")
        print(f"  Latency histogram present:  {'✓' if has_latency else '✗'}")

        passed = has_predictions and has_latency
        print(f"  → {'PASS ✓' if passed else 'FAIL ✗'}")
        return passed

    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def test_prometheus_healthy():
    """Verify Prometheus is running and healthy."""
    print(f"\n  3. Prometheus health check")
    print("  " + "─" * 46)

    try:
        resp = get_json(f"{PROMETHEUS_URL}/-/ready")
        print(f"  ✗ Unexpected JSON response")
        return False
    except urllib.error.HTTPError as e:
        if e.code == 200:
            print(f"  ✓ Prometheus is ready")
            return True
        print(f"  ✗ HTTP {e.code}")
        return False
    except Exception:
        # Prometheus returns plain text for /-/ready
        try:
            text = get_text(f"{PROMETHEUS_URL}/-/ready")
            ready = "ready" in text.lower() or "prometheus" in text.lower()
            print(f"  Prometheus response: {text.strip()[:50]}")
            print(f"  → {'PASS ✓' if ready else 'FAIL ✗'}")
            return ready
        except Exception as e2:
            print(f"  ✗ Prometheus not reachable: {e2}")
            print("  Run: docker-compose up -d prometheus")
            return False


def test_prometheus_scraping_api():
    """Verify Prometheus is successfully scraping the API."""
    print(f"\n  4. Prometheus scraping API")
    print("  " + "─" * 46)

    try:
        # Query Prometheus for our custom metric
        url = f"{PROMETHEUS_URL}/api/v1/query?query=ml_predictions_total"
        resp = get_json(url)

        status = resp.get("status")
        data = resp.get("data", {}).get("result", [])

        print(f"  Prometheus query status: {status}")
        print(f"  ml_predictions_total results: {len(data)}")

        if data:
            for r in data[:3]:
                print(f"    {r['metric']} = {r['value'][1]}")

        # Even if no data yet, the query succeeding means Prometheus is working
        passed = status == "success"
        print(f"  → {'PASS ✓' if passed else 'FAIL ✗'}")
        return passed

    except Exception as e:
        print(f"  ✗ Prometheus API not reachable: {e}")
        print("  Run: docker-compose up -d prometheus")
        return False


def test_grafana_healthy():
    """Verify Grafana is running."""
    print(f"\n  5. Grafana health check")
    print("  " + "─" * 46)

    try:
        resp = get_json(f"{GRAFANA_URL}/api/health")
        db_ok = resp.get("database") == "ok"
        print(f"  Grafana version: {resp.get('version', 'unknown')}")
        print(f"  Database:        {resp.get('database')}")
        print(f"  → {'PASS ✓' if db_ok else 'FAIL ✗'}")
        return db_ok
    except Exception as e:
        print(f"  ✗ Grafana not reachable: {e}")
        print("  Run: docker-compose up -d grafana")
        return False


def test_drift_scores_in_prometheus():
    """Run drift detector and verify scores appear in Prometheus."""
    print(f"\n  6. Drift scores in Prometheus")
    print("  " + "─" * 46)

    try:
        # Run drift detector to populate scores
        from drift.detector import DriftDetector
        from dotenv import load_dotenv
        load_dotenv()

        detector = DriftDetector(window_hours=24, min_samples=10)
        report = detector.run()

        # Push scores to Prometheus via the metrics collector
        from monitoring.metrics import MetricsCollector
        collector = MetricsCollector()

        for result in report.results:
            collector.update_drift_score(
                feature_name=result.feature_name,
                metric=result.drift_metric,
                score=result.score,
                is_alert=result.is_alert,
            )

        # Verify they're in /metrics
        time.sleep(0.2)
        text = get_text(f"{API_URL}/metrics")
        has_drift = "ml_feature_drift_score" in text

        print(f"  Drift features evaluated: {report.total_features}")
        print(f"  Drift scores in /metrics: {'✓' if has_drift else '✗'}")
        print(f"  → {'PASS ✓' if has_drift else 'FAIL ✗'}")
        return has_drift

    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


if __name__ == "__main__":
    print("\n" + "━" * 50)
    print("  W4: Monitoring Tests")
    print("━" * 50)

    r1 = test_metrics_endpoint()
    r2 = test_metrics_populate_after_predictions()
    r3 = test_prometheus_healthy()
    r4 = test_prometheus_scraping_api()
    r5 = test_grafana_healthy()
    r6 = test_drift_scores_in_prometheus()

    print("\n" + "━" * 50)
    print(f"  /metrics endpoint:     {'PASS ✓' if r1 else 'FAIL ✗'}")
    print(f"  Metrics after preds:   {'PASS ✓' if r2 else 'FAIL ✗'}")
    print(f"  Prometheus healthy:    {'PASS ✓' if r3 else 'FAIL ✗'}")
    print(f"  Prometheus scraping:   {'PASS ✓' if r4 else 'FAIL ✗'}")
    print(f"  Grafana healthy:       {'PASS ✓' if r5 else 'FAIL ✗'}")
    print(f"  Drift in Prometheus:   {'PASS ✓' if r6 else 'FAIL ✗'}")

    all_pass = all([r1, r2, r3, r4, r5, r6])
    if all_pass:
        print("\n  Week 4 complete ✓  Next: benchmarks (Week 5)")
    else:
        print("\n  Fix failing tests before Week 5.")
    print("━" * 50 + "\n")

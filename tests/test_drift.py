"""
test_drift.py — Tests for the drift detection engine.

Tests:
    1. PSI calculator correctness (known distributions)
    2. KL divergence calculator correctness
    3. Drift detector on real data (post-pipeline)
    4. Drift simulation: inject drift → verify detection fires
    5. Alert threshold verification

Run:
    python -m tests.test_drift
"""

import math
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()


def test_psi_no_drift():
    """PSI should be ~0 when distributions are identical."""
    from drift.calculator import PSICalculator

    print("\n  1. PSI — no drift (identical distributions)")
    print("  " + "─" * 46)

    calc = PSICalculator()
    baseline = {"grocery": 0.30, "restaurant": 0.25, "gas_station": 0.20,
                "retail": 0.15, "pharmacy": 0.10}
    # Current matches baseline exactly
    current = {"grocery": 300, "restaurant": 250, "gas_station": 200,
               "retail": 150, "pharmacy": 100}

    psi, alert = calc.compute(baseline, current)
    print(f"  PSI score: {psi:.6f} (expected ~0.0)")
    print(f"  Alert:     {alert} (expected: none)")

    passed = psi < 0.01 and alert == "none"
    print(f"  → {'PASS ✓' if passed else 'FAIL ✗'}")
    return passed


def test_psi_high_drift():
    """PSI should be high when distributions differ significantly."""
    from drift.calculator import PSICalculator

    print("\n  2. PSI — high drift (shifted distribution)")
    print("  " + "─" * 46)

    calc = PSICalculator()
    # Baseline: grocery-heavy
    baseline = {"grocery": 0.40, "restaurant": 0.25, "gas_station": 0.20,
                "retail": 0.10, "pharmacy": 0.05}
    # Current: online_retail dominates (post-holiday shift)
    current = {"online_retail": 400, "streaming": 200, "grocery": 50,
               "restaurant": 30, "gas_station": 20}

    psi, alert = calc.compute(baseline, current)
    print(f"  PSI score: {psi:.4f} (expected > 0.2)")
    print(f"  Alert:     {alert} (expected: high)")

    passed = psi > 0.2 and alert == "high"
    print(f"  → {'PASS ✓' if passed else 'FAIL ✗'}")
    return passed


def test_kl_no_drift():
    """KL divergence should be ~0 for identical distributions."""
    from drift.calculator import KLDivergenceCalculator
    import numpy as np

    print("\n  3. KL divergence — no drift")
    print("  " + "─" * 46)

    calc = KLDivergenceCalculator()

    # Create baseline from normal distribution
    reference_values = np.random.normal(100, 20, 5000)
    bins = list(np.histogram_bin_edges(reference_values, bins=20))
    freq = list(np.histogram(reference_values, bins=bins)[0] / 5000)

    # Current same distribution
    current = list(np.random.normal(100, 20, 1000))

    score, alert = calc.compute(bins, freq, current)
    print(f"  KL score: {score:.6f} (expected < 0.1)")
    print(f"  Alert:    {alert} (expected: none)")

    passed = score < 0.1 and alert == "none"
    print(f"  → {'PASS ✓' if passed else 'FAIL ✗'}")
    return passed


def test_kl_high_drift():
    """KL divergence should be high for very different distributions."""
    from drift.calculator import KLDivergenceCalculator
    import numpy as np

    print("\n  4. KL divergence — high drift (3x amount inflation)")
    print("  " + "─" * 46)

    calc = KLDivergenceCalculator()

    # Baseline: normal transactions ~$100
    reference_values = np.random.normal(100, 20, 5000)
    bins = list(np.histogram_bin_edges(reference_values, bins=20))
    freq = list(np.histogram(reference_values, bins=bins)[0] / 5000)

    # Current: inflated amounts ~$400 (drift)
    current = list(np.random.normal(400, 80, 1000))

    score, alert = calc.compute(bins, freq, current)
    print(f"  KL score: {score:.4f} (expected > 0.25)")
    print(f"  Alert:    {alert} (expected: high)")

    passed = score > 0.25 and alert == "high"
    print(f"  → {'PASS ✓' if passed else 'FAIL ✗'}")
    return passed


def test_detector_runs():
    """Drift detector should run without errors on real data."""
    from drift.detector import DriftDetector

    print("\n  5. Drift detector — end-to-end run")
    print("  " + "─" * 46)

    try:
        detector = DriftDetector(window_hours=24, min_samples=10)
        report = detector.run()

        print(f"  Features evaluated: {report.total_features}")
        print(f"  Features drifting:  {report.features_with_drift}")
        print(f"  High drift:         {report.high_drift_features or 'none'}")
        print(f"  Moderate drift:     {report.moderate_drift_features or 'none'}")

        passed = report.total_features >= 0  # just checking it ran
        print(f"  → {'PASS ✓' if passed else 'FAIL ✗'}")
        return passed
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def test_drift_injection_and_detection():
    """
    Full integration test:
    1. Inject drifted data into PostgreSQL
    2. Run drift detector
    3. Verify it fires an alert
    """
    from drift.detector import DriftDetector, DriftSimulator

    print("\n  6. Drift injection → detection (integration test)")
    print("  " + "─" * 46)

    try:
        sim = DriftSimulator()

        # Inject heavily drifted category data
        print("  Injecting drifted merchant_category distribution...")
        sim.inject_category_drift(n_snapshots=300)

        # Inject drifted amounts
        print("  Injecting drifted transaction amounts (3x inflation)...")
        sim.inject_amount_drift(n_snapshots=300, multiplier=3.0)

        # Run detector
        print("  Running drift detector...")
        detector = DriftDetector(window_hours=1, min_samples=20)
        report = detector.run()

        print(f"\n  Features evaluated: {report.total_features}")
        print(f"  Drifting features:  {report.features_with_drift}")
        print(f"  High drift:         {report.high_drift_features}")

        # We injected drift — detector should catch something
        detected = report.features_with_drift > 0
        print(f"\n  Drift detected: {'YES ✓' if detected else 'NO ✗'}")

        if report.results:
            print(f"\n  Top drifting features:")
            sorted_r = sorted(report.results, key=lambda r: r.score, reverse=True)[:5]
            for r in sorted_r:
                print(f"    {r.feature_name:<30} {r.drift_metric:<14} "
                      f"score={r.score:.4f}  [{r.alert_level}]")

        print(f"\n  → {'PASS ✓' if detected else 'FAIL ✗ (drift not detected)'}")
        return detected

    except Exception as e:
        print(f"  ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_alert_thresholds():
    """Verify alert levels fire at correct thresholds."""
    from drift.calculator import PSICalculator, KLDivergenceCalculator
    import numpy as np

    print("\n  7. Alert threshold verification")
    print("  " + "─" * 46)

    psi_calc = PSICalculator()
    kl_calc = KLDivergenceCalculator()

    # PSI thresholds
    base = {"a": 0.5, "b": 0.5}

    slight = {"a": 55, "b": 45}
    _, alert = psi_calc.compute(base, slight)
    t1 = alert == "none"
    print(f"  PSI slight shift → '{alert}' (expected: none): {'✓' if t1 else '✗'}")

    moderate = {"a": 70, "b": 30}
    _, alert = psi_calc.compute(base, moderate)
    t2 = alert in ("moderate", "high")
    print(f"  PSI moderate shift → '{alert}' (expected: moderate/high): {'✓' if t2 else '✗'}")

    heavy = {"a": 95, "b": 5}
    _, alert = psi_calc.compute(base, heavy)
    t3 = alert == "high"
    print(f"  PSI heavy shift → '{alert}' (expected: high): {'✓' if t3 else '✗'}")

    passed = t1 and t2 and t3
    print(f"  → {'PASS ✓' if passed else 'FAIL ✗'}")
    return passed


if __name__ == "__main__":
    print("\n" + "━" * 50)
    print("  W3: Drift Detection Tests")
    print("━" * 50)

    r1 = test_psi_no_drift()
    r2 = test_psi_high_drift()
    r3 = test_kl_no_drift()
    r4 = test_kl_high_drift()
    r5 = test_detector_runs()
    r6 = test_drift_injection_and_detection()
    r7 = test_alert_thresholds()

    print("\n" + "━" * 50)
    print(f"  PSI no drift:          {'PASS ✓' if r1 else 'FAIL ✗'}")
    print(f"  PSI high drift:        {'PASS ✓' if r2 else 'FAIL ✗'}")
    print(f"  KL no drift:           {'PASS ✓' if r3 else 'FAIL ✗'}")
    print(f"  KL high drift:         {'PASS ✓' if r4 else 'FAIL ✗'}")
    print(f"  Detector end-to-end:   {'PASS ✓' if r5 else 'FAIL ✗'}")
    print(f"  Inject + detect:       {'PASS ✓' if r6 else 'FAIL ✗'}")
    print(f"  Alert thresholds:      {'PASS ✓' if r7 else 'FAIL ✗'}")

    all_pass = all([r1, r2, r3, r4, r5, r6, r7])
    if all_pass:
        print("\n  Week 3 complete ✓  Next: Grafana dashboard (Week 4)")
    else:
        print("\n  Fix failing tests before moving to Week 4.")
    print("━" * 50 + "\n")

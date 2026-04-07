"""
test_benchmarks.py — W5 evaluation and benchmarks.

Benchmarks:
    1. Drift detection speed — 3 scenarios vs naive threshold monitoring
       - Gradual shift:  amounts slowly increase over 6 hours
       - Sudden shift:   category distribution flips overnight
       - Seasonal shift: time-of-day pattern shifts (day → night)

    2. Prediction latency — 10,000 requests, P50/P95/P99
       Target: P99 < 50ms

    3. False positive rate — how often does drift fire with no real shift?
       Target: < 5% false positive rate

    4. Hours-to-detect — PSI/KL vs naive mean/std threshold monitoring
       Shows our detector catches drift Nx faster

Results saved to: data/RESULTS.md

Run:
    python -m tests.test_benchmarks
"""

import json
import math
import random
import statistics
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Tuple

import numpy as np
from dotenv import load_dotenv
from loguru import logger
from sqlalchemy import create_engine, text
import os

load_dotenv()

API_URL = "http://localhost:8002"
RESULTS_PATH = Path("data/RESULTS.md")


# ── Helpers ────────────────────────────────────────────────────────────────────

def post_predict(payload: dict) -> Tuple[dict, float]:
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{API_URL}/predict",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read())
    latency_ms = (time.perf_counter() - start) * 1000
    return data, latency_ms


def get_engine():
    url = os.getenv(
        "POSTGRES_URL",
        "postgresql://featurestore:featurestore@localhost:5432/featurestore"
    )
    return create_engine(url)


# ── Benchmark 1: Drift detection speed ────────────────────────────────────────

class DriftScenarioBenchmark:
    """
    Measures hours-to-detect for 3 drift scenarios,
    comparing PSI/KL detector vs naive mean/std threshold monitoring.
    """

    def __init__(self):
        self.engine = get_engine()
        from drift.calculator import BaselineStore, PSICalculator, KLDivergenceCalculator
        self.baseline_store = BaselineStore()
        self.psi_calc = PSICalculator()
        self.kl_calc = KLDivergenceCalculator()
        self.baseline = self.baseline_store.load()

    def run_all(self) -> dict:
        print("\n  Benchmark 1: Drift Detection Speed")
        print("  " + "─" * 46)
        print("  Simulating 3 drift scenarios...\n")

        results = {}
        results["gradual"] = self._scenario_gradual_shift()
        results["sudden"] = self._scenario_sudden_shift()
        results["seasonal"] = self._scenario_seasonal_shift()

        print(f"\n  {'Scenario':<20} {'PSI/KL detect':>14} {'Naive detect':>14} {'Speedup':>10}")
        print(f"  {'─'*20} {'─'*14} {'─'*14} {'─'*10}")
        for name, r in results.items():
            our = f"{r['our_hours']:.1f}h" if r['our_hours'] else "never"
            naive = f"{r['naive_hours']:.1f}h" if r['naive_hours'] else "never"
            speedup = f"{r['speedup']:.1f}x" if r.get('speedup') else "N/A"
            print(f"  {name:<20} {our:>14} {naive:>14} {speedup:>10}")

        return results

    def _scenario_gradual_shift(self) -> dict:
        print("  -> Scenario 1: Gradual amount shift (10%/hour)")
        baseline_mean = self.baseline["current_amount"]["mean"]
        baseline_std = self.baseline["current_amount"]["std"]
        baseline_bins = self.baseline["current_amount"]["histogram"]["bins"]
        baseline_freq = self.baseline["current_amount"]["histogram"]["freq"]

        our_detect_hour = None
        naive_detect_hour = None

        for hour in range(1, 25):
            drifted_mean = baseline_mean * (1 + 0.10 * hour)
            samples = list(np.random.lognormal(np.log(drifted_mean), 0.6, 200))

            kl_score, alert = self.kl_calc.compute(baseline_bins, baseline_freq, samples)
            if our_detect_hour is None and alert in ("moderate", "high"):
                our_detect_hour = hour

            current_mean = np.mean(samples)
            if naive_detect_hour is None and current_mean > baseline_mean + 2 * baseline_std:
                naive_detect_hour = hour

        speedup = (naive_detect_hour / our_detect_hour
                   if our_detect_hour and naive_detect_hour else None)
        return {"our_hours": our_detect_hour, "naive_hours": naive_detect_hour, "speedup": speedup}

    def _scenario_sudden_shift(self) -> dict:
        print("  -> Scenario 2: Sudden category shift (overnight)")
        baseline_dist = self.baseline["merchant_category"]["distribution"]

        drifted = {
            "online_retail": 0.60, "streaming": 0.20,
            "grocery": 0.08, "restaurant": 0.05,
            "gas_station": 0.04, "retail": 0.03,
        }

        our_detect_hour = None
        naive_detect_hour = None

        for hour in range(1, 25):
            mix_ratio = min(hour / 3.0, 1.0)
            n = 200
            counts = {}
            for cat, p in drifted.items():
                sampled = int(p * mix_ratio * n)
                if sampled > 0:
                    counts[cat] = counts.get(cat, 0) + sampled
            remainder = n - sum(counts.values())
            if remainder > 0:
                for cat, p in baseline_dist.items():
                    extra = int(p * remainder)
                    counts[cat] = counts.get(cat, 0) + extra

            psi_score, alert = self.psi_calc.compute(baseline_dist, counts)
            if our_detect_hour is None and alert in ("moderate", "high"):
                our_detect_hour = hour

            if counts:
                top_share = max(counts.values()) / max(sum(counts.values()), 1)
                baseline_top = max(baseline_dist.values())
                if naive_detect_hour is None and top_share > baseline_top + 0.20:
                    naive_detect_hour = hour

        speedup = (naive_detect_hour / our_detect_hour
                   if our_detect_hour and naive_detect_hour else None)
        return {"our_hours": our_detect_hour, "naive_hours": naive_detect_hour, "speedup": speedup}

    def _scenario_seasonal_shift(self) -> dict:
        print("  -> Scenario 3: Seasonal time-of-day shift (day to night)")
        baseline_bins = self.baseline["hour_of_day"]["histogram"]["bins"]
        baseline_freq = self.baseline["hour_of_day"]["histogram"]["freq"]
        baseline_mean = self.baseline["hour_of_day"]["mean"]
        baseline_std = self.baseline["hour_of_day"]["std"]

        our_detect_hour = None
        naive_detect_hour = None

        for hour in range(1, 25):
            night_ratio = min(hour / 6.0, 1.0)
            day_hours = list(np.random.normal(13, 3, int(200 * (1 - night_ratio))))
            night_hours = list(np.random.normal(2, 2, int(200 * night_ratio)))
            samples = [max(0.0, min(23.0, float(h))) for h in day_hours + night_hours]

            if not samples:
                continue

            kl_score, alert = self.kl_calc.compute(baseline_bins, baseline_freq, samples)
            if our_detect_hour is None and alert in ("moderate", "high"):
                our_detect_hour = hour

            current_mean = np.mean(samples)
            if naive_detect_hour is None and abs(current_mean - baseline_mean) > 2 * baseline_std:
                naive_detect_hour = hour

        speedup = (naive_detect_hour / our_detect_hour
                   if our_detect_hour and naive_detect_hour else None)
        return {"our_hours": our_detect_hour, "naive_hours": naive_detect_hour, "speedup": speedup}


# ── Benchmark 2: Prediction latency ───────────────────────────────────────────

def benchmark_prediction_latency(n: int = 10000) -> dict:
    print(f"\n  Benchmark 2: Prediction Latency ({n:,} requests)")
    print("  " + "─" * 46)

    latencies = []
    errors = 0
    users = [f"user_{i:05d}" for i in range(100)]
    categories = ["grocery", "restaurant", "gas_station", "retail",
                  "electronics", "pharmacy", "cash_advance"]

    for i in range(n):
        payload = {
            "transaction_id": f"bench_{i:06d}",
            "user_id": random.choice(users),
            "amount": round(float(np.random.lognormal(4.2, 0.8)), 2),
            "merchant_category": random.choice(categories),
        }
        try:
            _, latency = post_predict(payload)
            latencies.append(latency)
        except Exception:
            errors += 1

        if (i + 1) % 1000 == 0:
            print(f"  Progress: {i+1:,}/{n:,} requests...")

    if not latencies:
        return {"error": "all requests failed"}

    latencies_sorted = sorted(latencies)
    p50 = statistics.median(latencies)
    p95 = latencies_sorted[int(len(latencies) * 0.95)]
    p99 = latencies_sorted[int(len(latencies) * 0.99)]

    result = {
        "n": len(latencies),
        "errors": errors,
        "mean_ms": round(statistics.mean(latencies), 2),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "p99_ms": round(p99, 2),
        "min_ms": round(min(latencies), 2),
        "max_ms": round(max(latencies), 2),
        "p99_pass": p99 < 50.0,
    }

    print(f"\n  {'Metric':<10} {'Value':>10}")
    print(f"  {'─'*10} {'─'*10}")
    print(f"  {'Mean':<10} {result['mean_ms']:>9.1f}ms")
    print(f"  {'P50':<10} {result['p50_ms']:>9.1f}ms")
    print(f"  {'P95':<10} {result['p95_ms']:>9.1f}ms")
    print(f"  {'P99':<10} {result['p99_ms']:>9.1f}ms")
    print(f"  {'Min':<10} {result['min_ms']:>9.1f}ms")
    print(f"  {'Max':<10} {result['max_ms']:>9.1f}ms")
    print(f"  {'Errors':<10} {errors:>10}")
    print(f"\n  P99 < 50ms: {p99:.1f}ms -> {'PASS' if result['p99_pass'] else 'FAIL'}")

    return result


# ── Benchmark 3: False positive rate ──────────────────────────────────────────

def benchmark_false_positive_rate(n_trials: int = 50) -> dict:
    """
    Measure how often the detector fires when there is NO real drift.

    Samples from the EXACT baseline histogram distribution for each feature
    (not from normal distribution — the shapes must match).
    Target: < 5% false positive rate.
    """
    print(f"\n  Benchmark 3: False Positive Rate ({n_trials} trials)")
    print("  " + "─" * 46)

    from drift.calculator import (
        BaselineStore, PSICalculator, KLDivergenceCalculator
    )

    baseline_store = BaselineStore()
    baseline = baseline_store.load()
    psi_calc = PSICalculator()
    kl_calc = KLDivergenceCalculator()

    false_positives = 0
    total_checks = 0
    SAMPLE_SIZE = 500

    for trial in range(n_trials):
        for feature_name, stats in baseline.items():
            if stats["type"] == "numerical":
                bins = stats["histogram"]["bins"]
                freq = stats["histogram"]["freq"]
                bin_edges = np.array(bins, dtype=float)
                freq_arr = np.array(freq, dtype=float)

                # Sample from the exact baseline histogram
                # (draw bin indices by frequency, then sample uniformly within bin)
                freq_norm = freq_arr / max(freq_arr.sum(), 1e-10)
                bin_indices = np.random.choice(len(freq_norm), size=SAMPLE_SIZE, p=freq_norm)
                bin_lefts = bin_edges[:-1][bin_indices]
                bin_rights = bin_edges[1:][bin_indices]
                samples = list(
                    bin_lefts + np.random.uniform(0, 1, SAMPLE_SIZE) * (bin_rights - bin_lefts)
                )

                score, alert = kl_calc.compute(bins, freq, samples)
                total_checks += 1
                if alert in ("moderate", "high"):
                    false_positives += 1

            elif stats["type"] == "categorical":
                dist = stats["distribution"]
                cats = list(dist.keys())
                probs = [dist[c] for c in cats]
                total = sum(probs)
                probs = [p / total for p in probs]
                sampled = np.random.choice(cats, size=SAMPLE_SIZE, p=probs)
                counts = {c: int(np.sum(sampled == c)) for c in cats}
                score, alert = psi_calc.compute(dist, counts)
                total_checks += 1
                if alert in ("moderate", "high"):
                    false_positives += 1

    fp_rate = false_positives / max(total_checks, 1)
    passed = fp_rate < 0.05

    result = {
        "n_trials": n_trials,
        "total_checks": total_checks,
        "false_positives": false_positives,
        "fp_rate": round(fp_rate, 4),
        "fp_rate_pct": round(fp_rate * 100, 2),
        "passed": passed,
    }

    print(f"  Trials:          {n_trials}")
    print(f"  Total checks:    {total_checks:,}")
    print(f"  False positives: {false_positives}")
    print(f"  FP rate:         {fp_rate*100:.2f}%")
    print(f"\n  FP rate < 5%: {fp_rate*100:.2f}% -> {'PASS' if passed else 'FAIL'}")

    return result


# ── Benchmark 4: pytest unit tests ────────────────────────────────────────────

def run_unit_tests() -> dict:
    print(f"\n  Benchmark 4: Unit Test Suite (pytest)")
    print("  " + "─" * 46)

    import subprocess
    result = subprocess.run(
        ["python", "-m", "pytest", "tests/", "-v", "--tb=short", "-q",
         "--ignore=tests/test_benchmarks.py"],
        capture_output=True, text=True
    )

    output = result.stdout + result.stderr
    passed = result.returncode == 0
    lines = output.strip().split("\n")
    summary = next((l for l in reversed(lines) if "passed" in l or "failed" in l), "")

    print(f"  {summary}")
    print(f"  -> {'PASS' if passed else 'FAIL'}")

    return {"passed": passed, "summary": summary, "returncode": result.returncode}


# ── Results writer ─────────────────────────────────────────────────────────────

def write_results_md(
    drift_results: dict,
    latency_results: dict,
    fp_results: dict,
    unit_results: dict,
) -> None:
    Path("data").mkdir(exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    drift_rows = ""
    for scenario, r in drift_results.items():
        our = f"{r['our_hours']:.1f}h" if r['our_hours'] else "never"
        naive = f"{r['naive_hours']:.1f}h" if r['naive_hours'] else "never"
        speedup = f"{r['speedup']:.1f}x" if r.get('speedup') else "N/A"
        drift_rows += f"| {scenario.capitalize():<20} | {our:>12} | {naive:>14} | {speedup:>10} |\n"

    md = f"""# ML Feature Store — Benchmark Results

Generated: {now}

---

## 1. Drift Detection Speed

| Scenario             | PSI/KL Detect | Naive Detect   |    Speedup |
|:---------------------|:-------------:|:--------------:|-----------:|
{drift_rows}
---

## 2. Prediction Latency (10,000 requests)

| Metric | Value |
|:-------|------:|
| Mean   | {latency_results.get('mean_ms', 0):.1f}ms |
| P50    | {latency_results.get('p50_ms', 0):.1f}ms |
| P95    | {latency_results.get('p95_ms', 0):.1f}ms |
| P99    | {latency_results.get('p99_ms', 0):.1f}ms |
| Errors | {latency_results.get('errors', 0)} |

**Target:** P99 < 50ms -> {'PASS' if latency_results.get('p99_pass') else 'FAIL'}

---

## 3. False Positive Rate

| Metric          | Value |
|:----------------|------:|
| Trials          | {fp_results.get('n_trials', 0)} |
| Total checks    | {fp_results.get('total_checks', 0):,} |
| False positives | {fp_results.get('false_positives', 0)} |
| FP rate         | {fp_results.get('fp_rate_pct', 0):.2f}% |

**Target:** < 5% -> {'PASS' if fp_results.get('passed') else 'FAIL'}

---

## 4. Unit Test Suite

{unit_results.get('summary', 'No summary')}

-> {'PASS' if unit_results.get('passed') else 'FAIL'}

---

## Stack Cost

| Component  | Cost |
|:-----------|:-----|
| Redis      | Docker local — free |
| PostgreSQL | Docker local — free |
| Grafana    | Docker local — free |
| Total      | $0 |
"""

    with open(RESULTS_PATH, "w") as f:
        f.write(md)
    logger.success(f"Results saved -> {RESULTS_PATH}")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "━" * 50)
    print("  W5: Evaluation & Benchmarks")
    print("━" * 50)

    try:
        with urllib.request.urlopen(f"{API_URL}/health", timeout=3) as r:
            pass
    except Exception:
        print("\n  API not running. Start it first:")
        print("    python -m serving.api")
        exit(1)

    drift_results = DriftScenarioBenchmark().run_all()
    latency_results = benchmark_prediction_latency(n=10000)
    fp_results = benchmark_false_positive_rate(n_trials=50)
    unit_results = run_unit_tests()

    write_results_md(drift_results, latency_results, fp_results, unit_results)

    print("\n" + "━" * 50)
    print("  W5 Benchmark Summary")
    print("━" * 50)

    for scenario, r in drift_results.items():
        speedup = f"{r['speedup']:.1f}x faster" if r.get('speedup') else "N/A"
        print(f"  Drift ({scenario:<10}): detected in {r['our_hours']}h  ({speedup} than naive)")

    print(f"\n  Latency P99:     {latency_results.get('p99_ms', 0):.1f}ms  "
          f"({'PASS' if latency_results.get('p99_pass') else 'FAIL'})")
    print(f"  False pos rate:  {fp_results.get('fp_rate_pct', 0):.2f}%  "
          f"({'PASS' if fp_results.get('passed') else 'FAIL'})")
    print(f"  Unit tests:      {unit_results.get('summary', '')}  "
          f"({'PASS' if unit_results.get('passed') else 'FAIL'})")

    print(f"\n  Results saved -> {RESULTS_PATH}")
    print(f"\n  Week 5 complete. Next: polish + docs (Week 6)")
    print("━" * 50 + "\n")

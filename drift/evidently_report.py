"""
evidently_report.py — Drift report generator.

Generates a rich HTML drift report using our own PSI/KL scores
stored in PostgreSQL. Evidently AI has a Python 3.13 incompatibility
(pydantic v1/v2 layout conflict), so we generate equivalent reports
directly — same information, full control over the output.

The report shows:
    - Per-feature drift scores (PSI / KL divergence)
    - Distribution comparison: baseline vs current
    - Alert levels (none / moderate / high)
    - Retraining recommendation

Usage:
    python -m drift.evidently_report
    open data/reports/drift_report_*.html
"""

import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger
from sqlalchemy import create_engine, text

from drift.calculator import BaselineStore, PSICalculator, KLDivergenceCalculator


REPORTS_DIR = Path("data/reports")


class DriftReporter:
    """
    Generates HTML drift reports from PSI/KL scores.
    Reads feature snapshots from PostgreSQL and compares
    against the training baseline.
    """

    def __init__(self, postgres_url: str = None):
        url = postgres_url or os.getenv(
            "POSTGRES_URL",
            "postgresql://featurestore:featurestore@localhost:5432/featurestore"
        )
        self.engine = create_engine(url)
        self.baseline_store = BaselineStore()
        self.psi_calc = PSICalculator()
        self.kl_calc = KLDivergenceCalculator()

    def fetch_current_data(self, hours: int = 24) -> dict:
        """
        Fetch recent feature snapshots from PostgreSQL.
        Returns {feature_name: [values...]} for numerical,
                {feature_name: {category: count}} for categorical.
        """
        since = datetime.now() - timedelta(hours=hours)

        with self.engine.connect() as conn:
            # Numerical features
            num_result = conn.execute(text("""
                SELECT feature_name, feature_value
                FROM feature_snapshots
                WHERE valid_from >= :since
                  AND feature_value IS NOT NULL
                ORDER BY feature_name
            """), {"since": since})
            num_rows = num_result.fetchall()

            # Categorical features
            cat_result = conn.execute(text("""
                SELECT feature_name, feature_str, COUNT(*) as cnt
                FROM feature_snapshots
                WHERE valid_from >= :since
                  AND feature_str IS NOT NULL
                GROUP BY feature_name, feature_str
            """), {"since": since})
            cat_rows = cat_result.fetchall()

        # Group numerical
        num_data = {}
        for row in num_rows:
            name, val = row[0], row[1]
            if name not in num_data:
                num_data[name] = []
            num_data[name].append(float(val))

        # Group categorical
        cat_data = {}
        for row in cat_rows:
            name, cat, cnt = row[0], row[1], int(row[2])
            if name not in cat_data:
                cat_data[name] = {}
            cat_data[name][cat] = cnt

        return num_data, cat_data

    def compute_scores(self, hours: int = 24) -> list:
        """
        Compute drift scores for all features.
        Returns list of result dicts sorted by score descending.
        """
        baseline = self.baseline_store.load()
        num_data, cat_data = self.fetch_current_data(hours=hours)
        results = []

        # Numerical features — KL divergence
        for feature_name, stats in baseline.items():
            if stats["type"] != "numerical":
                continue

            values = num_data.get(feature_name, [])
            if len(values) < 20:
                continue

            score, alert = self.kl_calc.compute(
                baseline_bins=stats["histogram"]["bins"],
                baseline_freq=stats["histogram"]["freq"],
                current_values=values,
            )

            # Build current histogram for visualization
            bins = np.array(stats["histogram"]["bins"])
            all_vals = np.concatenate([
                np.array(values),
                np.array([(bins[i] + bins[i+1])/2 for i in range(len(bins)-1)])
            ])
            unified_bins = np.linspace(all_vals.min(), all_vals.max(), 21)
            cur_counts, _ = np.histogram(values, bins=unified_bins)
            cur_freq = (cur_counts / max(cur_counts.sum(), 1)).tolist()

            results.append({
                "feature": feature_name,
                "metric": "KL Divergence",
                "score": score,
                "alert": alert,
                "sample_count": len(values),
                "baseline_mean": round(stats.get("mean", 0), 3),
                "baseline_std": round(stats.get("std", 0), 3),
                "current_mean": round(float(np.mean(values)), 3),
                "current_std": round(float(np.std(values)), 3),
                "type": "numerical",
                "baseline_hist": stats["histogram"]["freq"],
                "current_hist": cur_freq,
                "hist_bins": unified_bins.tolist(),
            })

        # Categorical features — PSI
        for feature_name, stats in baseline.items():
            if stats["type"] != "categorical":
                continue

            counts = cat_data.get(feature_name, {})
            total = sum(counts.values())
            if total < 20:
                continue

            score, alert = self.psi_calc.compute(
                baseline_dist=stats["distribution"],
                current_counts=counts,
            )

            # Build distributions for visualization
            all_cats = sorted(
                set(stats["distribution"].keys()) | set(counts.keys())
            )
            baseline_vals = [stats["distribution"].get(c, 0) for c in all_cats]
            current_vals = [counts.get(c, 0) / max(total, 1) for c in all_cats]

            results.append({
                "feature": feature_name,
                "metric": "PSI",
                "score": score,
                "alert": alert,
                "sample_count": total,
                "type": "categorical",
                "categories": all_cats,
                "baseline_dist": baseline_vals,
                "current_dist": current_vals,
            })

        return sorted(results, key=lambda x: x["score"], reverse=True)

    def generate_report(
        self,
        hours: int = 24,
        output_path: Optional[Path] = None,
    ) -> Path:
        """Generate the HTML drift report."""
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        if output_path is None:
            date_str = datetime.now().strftime("%Y-%m-%d_%H-%M")
            output_path = REPORTS_DIR / f"drift_report_{date_str}.html"

        logger.info(f"Computing drift scores (last {hours}h)...")
        results = self.compute_scores(hours=hours)

        if not results:
            logger.warning("No features had enough samples — run pipeline first")

        html = self._render_html(results, hours)

        with open(output_path, "w") as f:
            f.write(html)

        logger.success(f"Drift report saved → {output_path}")
        return output_path

    def _render_html(self, results: list, hours: int) -> str:
        """Render the full HTML report."""
        n_total = len(results)
        n_high = sum(1 for r in results if r["alert"] == "high")
        n_moderate = sum(1 for r in results if r["alert"] == "moderate")
        n_ok = n_total - n_high - n_moderate
        retrain = n_high > 0

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Build feature cards
        cards_html = ""
        for r in results:
            color = {"high": "#e74c3c", "moderate": "#f39c12", "none": "#2ecc71"}.get(r["alert"], "#999")
            badge = {"high": "⚠ HIGH DRIFT", "moderate": "~ MODERATE", "none": "✓ STABLE"}.get(r["alert"], "")

            if r["type"] == "numerical":
                detail = f"""
                <div class="stats-row">
                    <div class="stat"><span class="label">Baseline mean</span><span class="val">{r['baseline_mean']}</span></div>
                    <div class="stat"><span class="label">Current mean</span><span class="val">{r['current_mean']}</span></div>
                    <div class="stat"><span class="label">Baseline std</span><span class="val">{r['baseline_std']}</span></div>
                    <div class="stat"><span class="label">Current std</span><span class="val">{r['current_std']}</span></div>
                    <div class="stat"><span class="label">Samples</span><span class="val">{r['sample_count']:,}</span></div>
                </div>
                <div class="hist-container">
                    <div class="hist-label">Baseline distribution</div>
                    {self._bar_chart(r['baseline_hist'], '#3498db')}
                    <div class="hist-label" style="margin-top:0.5rem">Current distribution</div>
                    {self._bar_chart(r['current_hist'], color)}
                </div>"""
            else:
                detail = f"""
                <div class="stats-row">
                    <div class="stat"><span class="label">Samples</span><span class="val">{r['sample_count']:,}</span></div>
                    <div class="stat"><span class="label">Categories</span><span class="val">{len(r['categories'])}</span></div>
                </div>
                <div class="cat-chart">
                    {self._category_chart(r['categories'], r['baseline_dist'], r['current_dist'], color)}
                </div>"""

            cards_html += f"""
            <div class="card {'card-high' if r['alert'] == 'high' else 'card-mod' if r['alert'] == 'moderate' else ''}">
                <div class="card-header">
                    <div>
                        <span class="feature-name">{r['feature']}</span>
                        <span class="metric-tag">{r['metric']}</span>
                    </div>
                    <div class="score-block">
                        <span class="score" style="color:{color}">{r['score']:.4f}</span>
                        <span class="badge" style="background:{color}">{badge}</span>
                    </div>
                </div>
                {detail}
            </div>"""

        retrain_banner = f"""
        <div class="retrain-banner">
            ⚠ RETRAINING RECOMMENDED — {n_high} feature(s) show high drift
        </div>""" if retrain else ""

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Drift Report — {now}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'SF Mono', 'Fira Code', monospace; background: #0d1117; color: #c9d1d9; min-height: 100vh; padding: 2rem; }}
  h1 {{ font-size: 1.6rem; color: #58a6ff; margin-bottom: 0.25rem; letter-spacing: -0.5px; }}
  .subtitle {{ color: #8b949e; font-size: 0.85rem; margin-bottom: 2rem; }}
  .summary {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 2rem; }}
  .summary-card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 1.2rem; text-align: center; }}
  .summary-card .num {{ font-size: 2.2rem; font-weight: 700; }}
  .summary-card .lbl {{ font-size: 0.75rem; color: #8b949e; margin-top: 0.3rem; text-transform: uppercase; letter-spacing: 1px; }}
  .retrain-banner {{ background: #3d1f1f; border: 1px solid #e74c3c; border-radius: 8px; padding: 1rem 1.5rem; margin-bottom: 1.5rem; color: #e74c3c; font-weight: 600; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 1.25rem; margin-bottom: 1rem; }}
  .card-high {{ border-color: #e74c3c33; background: #1c1212; }}
  .card-mod {{ border-color: #f39c1233; background: #1c1810; }}
  .card-header {{ display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 1rem; }}
  .feature-name {{ font-size: 1rem; font-weight: 600; color: #e6edf3; }}
  .metric-tag {{ background: #21262d; border: 1px solid #30363d; border-radius: 4px; padding: 0.15rem 0.5rem; font-size: 0.7rem; color: #8b949e; margin-left: 0.5rem; vertical-align: middle; }}
  .score-block {{ text-align: right; }}
  .score {{ font-size: 1.5rem; font-weight: 700; display: block; }}
  .badge {{ font-size: 0.7rem; padding: 0.2rem 0.6rem; border-radius: 4px; color: #fff; display: inline-block; margin-top: 0.25rem; }}
  .stats-row {{ display: flex; gap: 1.5rem; flex-wrap: wrap; margin-bottom: 1rem; }}
  .stat {{ display: flex; flex-direction: column; }}
  .label {{ font-size: 0.7rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.5px; }}
  .val {{ font-size: 0.95rem; color: #e6edf3; font-weight: 600; }}
  .hist-container {{ margin-top: 0.5rem; }}
  .hist-label {{ font-size: 0.7rem; color: #8b949e; margin-bottom: 0.25rem; text-transform: uppercase; letter-spacing: 0.5px; }}
  .hist {{ display: flex; align-items: flex-end; height: 60px; gap: 2px; }}
  .hist-bar {{ flex: 1; border-radius: 2px 2px 0 0; min-height: 2px; transition: height 0.3s; }}
  .cat-row {{ display: flex; align-items: center; gap: 0.75rem; margin-bottom: 0.4rem; font-size: 0.8rem; }}
  .cat-name {{ width: 140px; color: #8b949e; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; flex-shrink: 0; }}
  .bar-wrap {{ flex: 1; display: flex; gap: 3px; align-items: center; }}
  .bar-base {{ height: 10px; background: #3498db; border-radius: 2px; min-width: 2px; }}
  .bar-cur {{ height: 10px; border-radius: 2px; min-width: 2px; }}
  .pct {{ width: 45px; font-size: 0.72rem; color: #8b949e; text-align: right; flex-shrink: 0; }}
  .legend {{ display: flex; gap: 1rem; margin-bottom: 0.75rem; font-size: 0.72rem; color: #8b949e; }}
  .legend-dot {{ width: 10px; height: 10px; border-radius: 2px; display: inline-block; margin-right: 4px; }}
  footer {{ text-align: center; color: #30363d; font-size: 0.75rem; margin-top: 3rem; }}
</style>
</head>
<body>
<h1>ML Feature Store — Drift Report</h1>
<p class="subtitle">Generated {now} &nbsp;·&nbsp; Window: last {hours}h &nbsp;·&nbsp; {n_total} features evaluated</p>

<div class="summary">
  <div class="summary-card"><div class="num" style="color:#58a6ff">{n_total}</div><div class="lbl">Features</div></div>
  <div class="summary-card"><div class="num" style="color:#e74c3c">{n_high}</div><div class="lbl">High Drift</div></div>
  <div class="summary-card"><div class="num" style="color:#f39c12">{n_moderate}</div><div class="lbl">Moderate</div></div>
  <div class="summary-card"><div class="num" style="color:#2ecc71">{n_ok}</div><div class="lbl">Stable</div></div>
</div>

{retrain_banner}

{cards_html if cards_html else '<div class="card"><p style="color:#8b949e">No features had enough samples. Run: python -m feature_store.pipeline</p></div>'}

<footer>ML Feature Store · PSI threshold: 0.2 · KL threshold: 0.25</footer>
</body>
</html>"""

    def _bar_chart(self, freqs: list, color: str) -> str:
        """Render a mini histogram as HTML bars."""
        if not freqs:
            return ""
        max_f = max(freqs) if max(freqs) > 0 else 1
        bars = ""
        for f in freqs:
            h = max(int((f / max_f) * 58), 2)
            bars += f'<div class="hist-bar" style="height:{h}px;background:{color};opacity:0.85"></div>'
        return f'<div class="hist">{bars}</div>'

    def _category_chart(
        self, categories: list,
        baseline: list, current: list, color: str
    ) -> str:
        """Render a horizontal bar comparison for categorical features."""
        max_val = max(max(baseline or [0]), max(current or [0]), 0.001)
        legend = f"""<div class="legend">
            <span><span class="legend-dot" style="background:#3498db"></span>Baseline</span>
            <span><span class="legend-dot" style="background:{color}"></span>Current</span>
        </div>"""
        rows = ""
        for cat, b, c in zip(categories[:12], baseline[:12], current[:12]):
            bw = max(int((b / max_val) * 180), 2)
            cw = max(int((c / max_val) * 180), 2)
            rows += f"""<div class="cat-row">
                <span class="cat-name">{cat}</span>
                <div class="bar-wrap">
                    <div class="bar-base" style="width:{bw}px"></div>
                    <div class="bar-cur" style="width:{cw}px;background:{color};opacity:0.85"></div>
                </div>
                <span class="pct">{c*100:.1f}%</span>
            </div>"""
        return legend + rows


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    reporter = DriftReporter()

    print("\n" + "━" * 55)
    print("  ML Feature Store — Drift Report Generator")
    print("━" * 55)

    path = reporter.generate_report(hours=24)

    print(f"\n  ✓ Report saved: {path}")
    print(f"  Open in browser: open {path}")
    print("━" * 55 + "\n")

"""
src/monitor_drift.py
--------------------
Detects feature drift between a reference dataset (training distribution)
and a simulated production dataset using Evidently.

Usage:
    python src/monitor_drift.py
    python src/monitor_drift.py --config configs/train_config.yaml
    python src/monitor_drift.py --threshold 0.2

Exit codes:
    0 — drift share is below threshold (healthy)
    1 — drift share exceeds threshold (investigate / retrain)
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import yaml
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_datasets(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load reference and production CSVs."""
    ref_path = cfg["data"]["reference_path"]
    prod_path = cfg["data"]["production_path"]

    if not os.path.exists(ref_path):
        raise FileNotFoundError(
            f"Reference data not found at {ref_path}. "
            "Run src/train.py first to generate the splits."
        )
    if not os.path.exists(prod_path):
        raise FileNotFoundError(
            f"Production data not found at {prod_path}. "
            "Run src/train.py first to generate the splits."
        )

    reference = pd.read_csv(ref_path)
    production = pd.read_csv(prod_path)
    return reference, production


def simulate_drift(production: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """
    Add artificial drift to the production DataFrame to simulate the kind of
    distribution shift that could happen after several months in production.

    We shift MedInc upward (income inflation) and AveOccup downward
    (changing household patterns).  We also add noise to Latitude/Longitude.
    """
    rng = np.random.default_rng(seed)
    drifted = production.copy()

    # Income creep: +15% on average
    drifted["MedInc"] = drifted["MedInc"] * 1.15 + rng.normal(0, 0.3, len(drifted))

    # Smaller households over time
    drifted["AveOccup"] = (drifted["AveOccup"] * 0.85).clip(lower=1.0)

    # Slight geographic noise (different reporting zones)
    drifted["Latitude"] += rng.normal(0, 0.05, len(drifted))
    drifted["Longitude"] += rng.normal(0, 0.05, len(drifted))

    return drifted


# ---------------------------------------------------------------------------
# Drift detection
# ---------------------------------------------------------------------------

def run_drift_detection(
    reference: pd.DataFrame,
    production: pd.DataFrame,
    cfg: dict,
) -> dict:
    """
    Run Evidently DataDriftPreset and return a summary dict.

    Returns
    -------
    {
        "drifted_features": [list of feature names],
        "drift_share": float,
        "report_path": str,
    }
    """
    numeric_cols = cfg["features"]["numeric"]
    categorical_cols = cfg["features"]["categorical"]
    target_col = cfg["features"]["target"]

    column_mapping = ColumnMapping(
        target=target_col,
        numerical_features=numeric_cols,
        categorical_features=categorical_cols,
    )

    report = Report(metrics=[DataDriftPreset()])
    report.run(
        reference_data=reference,
        current_data=production,
        column_mapping=column_mapping,
    )

    # Extract results from the Evidently report dict
    result = report.as_dict()
    drift_results = result["metrics"][0]["result"]

    drifted_features = []
    feature_details = []

    for col, info in drift_results.get("drift_by_columns", {}).items():
        drifted = info.get("drift_detected", False)
        p_val = info.get("drift_score", None)
        stat = info.get("stattest_name", "N/A")

        if drifted:
            drifted_features.append(col)

        feature_details.append({
            "feature": col,
            "drifted": drifted,
            "p_value_or_score": round(p_val, 4) if p_val is not None else None,
            "test": stat,
        })

    drift_share = drift_results.get("share_of_drifted_columns", 0.0)

    # Save HTML report
    report_path = cfg["drift"]["report_path"]
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    report.save_html(report_path)

    return {
        "drifted_features": drifted_features,
        "drift_share": drift_share,
        "feature_details": feature_details,
        "report_path": report_path,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def print_summary(summary: dict, threshold: float) -> None:
    """Print a human-readable drift report to stdout."""
    print("\n" + "═" * 60)
    print("  DRIFT MONITORING REPORT")
    print("═" * 60)

    print("\n  Feature-level results:")
    print(f"  {'Feature':<20} {'Drifted':<10} {'Score':<10} {'Test'}")
    print("  " + "-" * 55)
    for row in summary["feature_details"]:
        flag = "✗  DRIFT" if row["drifted"] else "✓  ok"
        print(
            f"  {row['feature']:<20} {flag:<10} "
            f"{str(row['p_value_or_score']):<10} {row['test']}"
        )

    drift_pct = summary["drift_share"] * 100
    print(f"\n  Overall drift share : {drift_pct:.1f}%  (threshold: {threshold*100:.0f}%)")
    print(f"  Drifted features    : {summary['drifted_features'] or 'none'}")
    print(f"\n  HTML report saved   : {summary['report_path']}")
    print("═" * 60 + "\n")


def main(config_path: str = "configs/train_config.yaml", threshold_override: float | None = None) -> None:
    cfg = load_config(config_path)
    threshold = threshold_override if threshold_override is not None else cfg["drift"]["threshold"]

    print("Loading datasets…")
    reference, production = load_datasets(cfg)
    print(f"  Reference : {len(reference):,} rows")
    print(f"  Production: {len(production):,} rows  (with simulated drift)")

    # Simulate realistic drift on the production slice
    production = simulate_drift(production)

    print("\nRunning Evidently drift detection…")
    summary = run_drift_detection(reference, production, cfg)

    print_summary(summary, threshold)

    # Exit code 1 if drift exceeds threshold
    if summary["drift_share"] > threshold:
        print(
            f"ALERT: Drift share {summary['drift_share']:.2%} exceeds "
            f"threshold {threshold:.2%}.  Recommend investigation / retraining."
        )
        sys.exit(1)
    else:
        print("Drift within acceptable range. Continue monitoring.")
        sys.exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Monitor feature drift with Evidently")
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override drift threshold from config")
    args = parser.parse_args()

    main(config_path=args.config, threshold_override=args.threshold)

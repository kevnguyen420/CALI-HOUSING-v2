"""
src/evaluation.py
-----------------
Model evaluation utilities.

Keeping evaluation logic separate from training means:
  - We can import it in tests without importing the heavy training script
  - The same metrics are used in training, CI/CD threshold checks, and reports
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute regression evaluation metrics.

    Returns
    -------
    dict with keys: rmse, mae, r2
    """
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    return {"rmse": rmse, "mae": mae, "r2": r2}


def check_thresholds(metrics: dict, rmse_threshold: float, r2_threshold: float) -> bool:
    """
    Return True if all metrics pass the configured thresholds.

    Used by the CI/CD training job to decide whether to exit with code 1.
    """
    rmse_ok = metrics["rmse"] <= rmse_threshold
    r2_ok = metrics["r2"] >= r2_threshold

    if not rmse_ok:
        print(f"  FAIL: RMSE {metrics['rmse']:.4f} exceeds threshold {rmse_threshold}")
    if not r2_ok:
        print(f"  FAIL: R²   {metrics['r2']:.4f} below threshold   {r2_threshold}")

    return rmse_ok and r2_ok


def print_metrics(metrics: dict, label: str = "Evaluation") -> None:
    """Pretty-print metrics to stdout."""
    print(f"\n{'─'*40}")
    print(f"  {label}")
    print(f"{'─'*40}")
    print(f"  RMSE : {metrics['rmse']:.4f}")
    print(f"  MAE  : {metrics['mae']:.4f}")
    print(f"  R²   : {metrics['r2']:.4f}")
    print(f"{'─'*40}\n")

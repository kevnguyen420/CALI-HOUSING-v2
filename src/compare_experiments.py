"""
src/compare_experiments.py
--------------------------
Uses the MLflow Python API to query all runs in the experiment, rank them
by RMSE, and print a leaderboard.

Usage:
    python src/compare_experiments.py
    python src/compare_experiments.py --experiment california_housing --metric rmse
"""

from __future__ import annotations

import argparse

import mlflow
import pandas as pd
import yaml


def load_config(path: str = "configs/train_config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def compare_experiments(
    experiment_name: str,
    tracking_uri: str,
    primary_metric: str = "rmse",
    ascending: bool = True,          # lower RMSE is better
) -> pd.DataFrame:
    """
    Query all MLflow runs for the experiment and return a ranked DataFrame.

    ascending=True  → sort lowest-first (RMSE, MAE)
    ascending=False → sort highest-first (R²)
    """
    mlflow.set_tracking_uri(tracking_uri)

    runs = mlflow.search_runs(
        experiment_names=[experiment_name],
        order_by=[f"metrics.{primary_metric} {'ASC' if ascending else 'DESC'}"],
    )

    if runs.empty:
        print(f"No runs found in experiment '{experiment_name}'.")
        print("Make sure you have run src/train.py at least once.")
        return runs

    # Select the most useful columns
    display_cols = ["run_id", "start_time", "status"]
    metric_cols = [c for c in runs.columns if c.startswith("metrics.")]
    param_cols = [c for c in runs.columns if c.startswith("params.model_type")]
    param_cols += [c for c in runs.columns if c.startswith("params.n_estimators")]
    param_cols += [c for c in runs.columns if c.startswith("params.max_depth")]
    param_cols += [c for c in runs.columns if c.startswith("params.data_version")]

    keep = display_cols + metric_cols + param_cols
    keep = [c for c in keep if c in runs.columns]

    leaderboard = runs[keep].copy()
    leaderboard["run_id"] = leaderboard["run_id"].str[:8]   # shorten for display

    return leaderboard


def print_leaderboard(df: pd.DataFrame, primary_metric: str) -> None:
    """Pretty-print the leaderboard and highlight the best run."""
    if df.empty:
        return

    metric_col = f"metrics.{primary_metric}"
    best_idx = df[metric_col].idxmin() if "rmse" in primary_metric or "mae" in primary_metric else df[metric_col].idxmax()

    print("\n" + "═" * 80)
    print(f"  Experiment Leaderboard  (ranked by {primary_metric})")
    print("═" * 80)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    pd.set_option("display.float_format", "{:.4f}".format)
    print(df.to_string(index=True))

    best_row = df.loc[best_idx]
    print("\n" + "─" * 80)
    print(f"  Best run: {best_row['run_id']}  |  "
          f"{primary_metric.upper()} = {best_row[metric_col]:.4f}  |  "
          f"Model = {best_row.get('params.model_type', 'N/A')}")
    print("─" * 80 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare MLflow experiment runs")
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--experiment", default=None, help="Override experiment name")
    parser.add_argument("--metric", default=None, help="Override primary metric")
    args = parser.parse_args()

    cfg = load_config(args.config)
    experiment = args.experiment or cfg["mlflow"]["experiment_name"]
    metric = args.metric or cfg["evaluation"]["primary_metric"]
    tracking_uri = cfg["mlflow"]["tracking_uri"]

    ascending = metric in ("rmse", "mae")   # lower is better for error metrics

    leaderboard = compare_experiments(experiment, tracking_uri, metric, ascending)
    print_leaderboard(leaderboard, metric)

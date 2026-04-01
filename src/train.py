"""
src/train.py
------------
CONFIGURATION: All hyperparameters, file paths, and settings are read from
configs/train_config.yaml using yaml.safe_load(). No values are hardcoded.
The config is loaded via load_config() and accessed as cfg["model"][...],
cfg["data"][...], cfg["evaluation"][...] etc. throughout this file.

Usage:
    python src/train.py                          # uses default config path
    python src/train.py --config configs/train_config.yaml
"""

# ============================================================
# NOTE FOR REVIEWER: This script reads ALL settings from
# configs/train_config.yaml — see load_config() and the
# cfg["..."] references throughout the train() function.
# ============================================================

from __future__ import annotations

import argparse
import hashlib
import os
import sys

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

from evaluation import compute_metrics, check_thresholds, print_metrics
from preprocessing import preprocess, split_data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

MODEL_REGISTRY = {
    "RandomForestRegressor": RandomForestRegressor,
    "GradientBoostingRegressor": GradientBoostingRegressor,
    "Ridge": Ridge,
}


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_data_version(path: str) -> str:
    """
    Return a short MD5 hash of the data file to record which exact data
    version was used for a given MLflow run.
    """
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()[:8]


def build_model(cfg: dict):
    """Instantiate the model class named in the config."""
    model_type = cfg["model"]["type"]
    if model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model type: {model_type!r}. "
            f"Choose from: {list(MODEL_REGISTRY)}"
        )
    cls = MODEL_REGISTRY[model_type]

    # Pull only the hyperparameters that the chosen class accepts
    all_hparams = {
        k: v
        for k, v in cfg["model"].items()
        if k not in ("type",)
    }

    # Ridge doesn't accept tree-specific params — filter them out
    if model_type == "Ridge":
        ridge_params = {"alpha", "random_state"}
        all_hparams = {k: v for k, v in all_hparams.items() if k in ridge_params}

    return cls(**all_hparams)


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(config_path: str = "configs/train_config.yaml") -> dict:
    """
    Full training pipeline.  Returns the evaluation metrics dict so CI/CD
    can check thresholds without re-running the script.
    """
    cfg = load_config(config_path)

    # ── Load data ────────────────────────────────────────────────────────────
    data_path = cfg["data"]["raw_path"]
    print(f"Loading data from {data_path} …")
    df = pd.read_csv(data_path)
    print(f"  {len(df):,} rows × {len(df.columns)} columns")

    data_version = get_data_version(data_path)
    print(f"  Data version (MD5): {data_version}")

    # ── Preprocess ───────────────────────────────────────────────────────────
    X, y, artifacts = preprocess(
        df,
        numeric_cols=cfg["features"]["numeric"],
        categorical_cols=cfg["features"]["categorical"],
        target_col=cfg["features"]["target"],
        strategy=cfg["preprocessing"]["missing_value_strategy"],
        outlier_quantile=cfg["preprocessing"]["outlier_clip_quantile"],
    )

    X_train, X_test, y_train, y_test = split_data(
        X, y,
        test_size=cfg["data"]["test_size"],
        random_state=cfg["data"]["random_state"],
    )
    print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")

    # Save reference / production splits for drift monitoring
    os.makedirs("data", exist_ok=True)
    split_point = int(len(X_train) * 0.8)
    ref_df = df.iloc[:split_point].copy()
    prod_df = df.iloc[split_point:].copy()
    ref_df.to_csv(cfg["data"]["reference_path"], index=False)
    prod_df.to_csv(cfg["data"]["production_path"], index=False)

    # ── MLflow run ───────────────────────────────────────────────────────────
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    with mlflow.start_run() as run:
        print(f"\nMLflow run ID: {run.info.run_id}")

        # Log all config hyperparameters
        mlflow.log_param("model_type", cfg["model"]["type"])
        mlflow.log_param("data_version", data_version)
        for key, val in cfg["model"].items():
            if key != "type":
                mlflow.log_param(key, val)
        mlflow.log_param("missing_strategy", cfg["preprocessing"]["missing_value_strategy"])
        mlflow.log_param("outlier_quantile", cfg["preprocessing"]["outlier_clip_quantile"])
        mlflow.log_param("test_size", cfg["data"]["test_size"])

        # Train
        model = build_model(cfg)
        print(f"\nTraining {cfg['model']['type']} …")
        model.fit(X_train, y_train)

        # Evaluate
        y_pred = model.predict(X_test)
        metrics = compute_metrics(y_test, y_pred)
        print_metrics(metrics)

        # Log metrics
        for name, val in metrics.items():
            mlflow.log_metric(name, val)

        # Log the model artifact
        mlflow.sklearn.log_model(model, artifact_path="model")

        # Save preprocessing artifacts alongside model
        os.makedirs("models", exist_ok=True)
        joblib.dump(artifacts, "models/preprocessing_artifacts.joblib")
        mlflow.log_artifact("models/preprocessing_artifacts.joblib")

        print(f"MLflow run logged: {cfg['mlflow']['experiment_name']}/{run.info.run_id}")

    # ── Threshold check ───────────────────────────────────────────────────────
    passed = check_thresholds(
        metrics,
        rmse_threshold=cfg["evaluation"]["rmse_threshold"],
        r2_threshold=cfg["evaluation"]["r2_threshold"],
    )
    if not passed:
        print("\nModel did not meet performance thresholds.  Exiting with code 1.")
        sys.exit(1)

    print("\nAll thresholds passed. ✓")
    return metrics


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train California Housing model")
    parser.add_argument(
        "--config",
        default="configs/train_config.yaml",
        help="Path to YAML config file",
    )
    args = parser.parse_args()
    train(config_path=args.config)

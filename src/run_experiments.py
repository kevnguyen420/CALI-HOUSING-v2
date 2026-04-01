"""
src/run_experiments.py
-----------------------
Runs five training experiments with different configurations to populate
the MLflow experiment tracker.

This script temporarily overrides the YAML config for each run, so you
do not need to manually edit the config file.

Usage:
    python src/run_experiments.py
"""

from __future__ import annotations

import copy
import yaml
import mlflow
import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(__file__))

from train import train
import hashlib


BASE_CONFIG_PATH = "configs/train_config.yaml"
TEMP_CONFIG_PATH = "configs/_experiment_temp.yaml"


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def save_config(cfg: dict, path: str) -> None:
    with open(path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)


# Five distinct experiment configurations
EXPERIMENTS = [
    {
        "name": "RF-100-depth10",
        "model": {
            "type": "RandomForestRegressor",
            "n_estimators": 100,
            "max_depth": 10,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "random_state": 42,
        },
    },
    {
        "name": "RF-200-depth15",
        "model": {
            "type": "RandomForestRegressor",
            "n_estimators": 200,
            "max_depth": 15,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "random_state": 42,
        },
    },
    {
        "name": "GBR-100-depth5",
        "model": {
            "type": "GradientBoostingRegressor",
            "n_estimators": 100,
            "max_depth": 5,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "random_state": 42,
        },
    },
    {
        "name": "GBR-200-depth6",
        "model": {
            "type": "GradientBoostingRegressor",
            "n_estimators": 200,
            "max_depth": 6,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "random_state": 42,
        },
    },
    {
        "name": "RF-50-depth8-mean-impute",
        "model": {
            "type": "RandomForestRegressor",
            "n_estimators": 50,
            "max_depth": 8,
            "min_samples_split": 10,
            "min_samples_leaf": 4,
            "random_state": 42,
        },
        "preprocessing": {
            "missing_value_strategy": "mean",
            "outlier_clip_quantile": 0.95,
        },
    },
]


def main() -> None:
    base_cfg = load_config(BASE_CONFIG_PATH)

    print("=" * 60)
    print(f"  Running {len(EXPERIMENTS)} experiments")
    print("=" * 60)

    results = []
    for i, exp in enumerate(EXPERIMENTS, 1):
        print(f"\n[{i}/{len(EXPERIMENTS)}] {exp['name']}")
        print("-" * 40)

        cfg = copy.deepcopy(base_cfg)
        cfg["model"].update(exp["model"])
        if "preprocessing" in exp:
            cfg["preprocessing"].update(exp["preprocessing"])

        # Temporarily write the modified config to disk for train() to read
        save_config(cfg, TEMP_CONFIG_PATH)

        try:
            metrics = train(config_path=TEMP_CONFIG_PATH)
            results.append({"experiment": exp["name"], **metrics, "status": "OK"})
        except SystemExit:
            # train() calls sys.exit(1) if thresholds fail — catch it here
            # so the remaining experiments still run
            print(f"  WARNING: {exp['name']} failed threshold check")
            results.append({"experiment": exp["name"], "status": "THRESHOLD_FAIL"})

    # Clean up temp config
    if os.path.exists(TEMP_CONFIG_PATH):
        os.remove(TEMP_CONFIG_PATH)

    # Print summary
    print("\n" + "=" * 60)
    print("  Experiment Summary")
    print("=" * 60)
    df = pd.DataFrame(results)
    print(df.to_string(index=False))

    print("\nTo view the leaderboard:")
    print("  python src/compare_experiments.py")
    print("\nTo launch the MLflow UI:")
    print("  mlflow ui --backend-store-uri mlruns")


if __name__ == "__main__":
    main()

"""
src/prepare_data.py
-------------------
Downloads the California Housing dataset from scikit-learn, adds a synthetic
categorical column (OceanProximity), injects realistic missing values, and
saves the raw CSV to disk.

Run once before training:
    python src/prepare_data.py
"""

import os
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing


def load_raw_housing() -> pd.DataFrame:
    """
    Fetch California Housing from sklearn and return as a DataFrame.
    Falls back to generating a synthetic dataset if network is unavailable.
    """
    try:
        housing = fetch_california_housing(as_frame=True)
        df = housing.frame.copy()
        return df
    except Exception:
        print("  (Network unavailable — generating synthetic data instead)")
        return _generate_synthetic_housing()


def _generate_synthetic_housing(n: int = 20640, random_state: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic California Housing dataset with realistic
    distributions for offline / CI use.
    """
    import numpy as np
    rng = np.random.default_rng(random_state)

    MedInc = np.clip(rng.lognormal(mean=1.0, sigma=0.6, size=n), 0.5, 15.0)
    HouseAge = rng.uniform(1, 52, n)
    AveRooms = np.clip(rng.normal(5.4, 2.5, n), 1.0, 20.0)
    AveBedrms = np.clip(rng.normal(1.1, 0.4, n), 0.5, 5.0)
    Population = np.clip(rng.lognormal(6.0, 1.0, n), 50, 35682)
    AveOccup = np.clip(rng.lognormal(1.1, 0.5, n), 1.0, 20.0)
    Latitude = rng.uniform(32.5, 42.0, n)
    Longitude = rng.uniform(-124.5, -114.5, n)

    # Target: loosely derived from features with noise
    MedHouseVal = (
        0.45 * MedInc
        + 0.01 * HouseAge
        - 0.02 * AveOccup
        + rng.normal(0, 0.5, n)
    ).clip(0.15, 5.0)

    return pd.DataFrame({
        "MedInc": MedInc,
        "HouseAge": HouseAge,
        "AveRooms": AveRooms,
        "AveBedrms": AveBedrms,
        "Population": Population,
        "AveOccup": AveOccup,
        "Latitude": Latitude,
        "Longitude": Longitude,
        "MedHouseVal": MedHouseVal,
    })


def add_ocean_proximity(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    """
    Add a synthetic OceanProximity categorical column.

    California Housing doesn't ship with a categorical feature, so we create
    one that is loosely correlated with Longitude/Latitude to make it
    meaningful rather than random noise.
    """
    rng = np.random.default_rng(random_state)

    # Bin longitude into rough geographic zones
    conditions = [
        df["Longitude"] < -121,
        (df["Longitude"] >= -121) & (df["Longitude"] < -118),
        (df["Longitude"] >= -118) & (df["Longitude"] < -116),
        df["Longitude"] >= -116,
    ]
    choices = ["NEAR OCEAN", "NEAR BAY", "INLAND", "<1H OCEAN"]
    df["OceanProximity"] = np.select(conditions, choices, default="INLAND")

    # Randomly assign a small fraction to ISLAND to ensure all categories appear
    island_idx = rng.choice(df.index, size=max(1, len(df) // 200), replace=False)
    df.loc[island_idx, "OceanProximity"] = "ISLAND"

    return df


def inject_missing_values(
    df: pd.DataFrame, missing_rate: float = 0.05, random_state: int = 42
) -> pd.DataFrame:
    """
    Randomly set ~5% of values to NaN across selected columns.

    Real-world datasets are rarely complete.  We simulate that here so our
    preprocessing pipeline has something to handle.
    """
    rng = np.random.default_rng(random_state)
    cols_to_corrupt = ["AveRooms", "AveBedrms", "Population", "AveOccup", "HouseAge"]

    df = df.copy()
    for col in cols_to_corrupt:
        mask = rng.random(len(df)) < missing_rate
        df.loc[mask, col] = np.nan

    return df


def save_data(df: pd.DataFrame, path: str) -> None:
    """Save DataFrame to CSV, creating parent directories as needed."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved {len(df):,} rows to {path}")


def main() -> None:
    output_path = "data/housing_raw.csv"

    print("Fetching California Housing dataset…")
    df = load_raw_housing()
    print(f"  Loaded {len(df):,} rows × {len(df.columns)} columns")

    df = add_ocean_proximity(df)
    print("  Added OceanProximity categorical column")

    df = inject_missing_values(df)
    missing_total = df.isnull().sum().sum()
    print(f"  Injected {missing_total:,} missing values (~5% per column)")

    save_data(df, output_path)
    print("Done. Track this file with DVC:")
    print("  dvc add data/housing_raw.csv")
    print("  git add data/housing_raw.csv.dvc .gitignore")


if __name__ == "__main__":
    main()

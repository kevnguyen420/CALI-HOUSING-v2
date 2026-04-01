"""
src/preprocessing.py
--------------------
Pure functions for data cleaning, feature engineering, and train/test splitting.

Keeping preprocessing separate from training lets us:
  - Unit-test each transformation in isolation
  - Reuse the same logic in both training and serving
  - Swap strategies (e.g. median vs mean imputation) via config
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder


# ---------------------------------------------------------------------------
# Missing-value handling
# ---------------------------------------------------------------------------

def impute_numeric(
    df: pd.DataFrame,
    numeric_cols: list[str],
    strategy: str = "median",
    fill_values: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Fill NaN in numeric columns using the requested strategy.

    Parameters
    ----------
    df            : Input DataFrame (not modified in-place).
    numeric_cols  : Which columns to impute.
    strategy      : "median" | "mean" | "drop" — how to compute fill values.
    fill_values   : Pre-computed fill values (used at inference time so we
                    don't refit on test data).  If None, we compute them from df.

    Returns
    -------
    df_out       : Copy of df with NaN replaced.
    fill_values  : Mapping {col: fill_value} so callers can reuse at inference.
    """
    if strategy not in ("median", "mean", "drop"):
        raise ValueError(f"Unknown imputation strategy: {strategy!r}")

    df_out = df.copy()

    if strategy == "drop":
        df_out = df_out.dropna(subset=numeric_cols)
        return df_out, {}

    # Compute fill values from the data if not provided
    if fill_values is None:
        fill_values = {}
        for col in numeric_cols:
            if col not in df_out.columns:
                raise KeyError(f"Column {col!r} not found in DataFrame")
            if strategy == "median":
                fill_values[col] = df_out[col].median()
            else:  # mean
                fill_values[col] = df_out[col].mean()

    for col, val in fill_values.items():
        if col in df_out.columns:
            df_out[col] = df_out[col].fillna(val)

    return df_out, fill_values


# ---------------------------------------------------------------------------
# Outlier clipping
# ---------------------------------------------------------------------------

def clip_outliers(
    df: pd.DataFrame,
    numeric_cols: list[str],
    quantile: float = 0.99,
    clip_bounds: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Clip extreme values in numeric columns to [0, q] quantile bounds.

    Returns df_out and a bounds dict that can be reused at inference.
    """
    if not 0 < quantile < 1:
        raise ValueError(f"quantile must be between 0 and 1, got {quantile}")

    df_out = df.copy()

    if clip_bounds is None:
        clip_bounds = {}
        for col in numeric_cols:
            if col in df_out.columns:
                clip_bounds[col] = (0, df_out[col].quantile(quantile))

    for col, (lo, hi) in clip_bounds.items():
        if col in df_out.columns:
            df_out[col] = df_out[col].clip(lower=lo, upper=hi)

    return df_out, clip_bounds


# ---------------------------------------------------------------------------
# Categorical encoding
# ---------------------------------------------------------------------------

def encode_categoricals(
    df: pd.DataFrame,
    categorical_cols: list[str],
    encoder: OrdinalEncoder | None = None,
) -> tuple[pd.DataFrame, OrdinalEncoder]:
    """
    Ordinal-encode categorical columns.

    If ``encoder`` is None we fit a new OrdinalEncoder; otherwise we
    transform with the provided encoder (for inference consistency).

    Returns the transformed DataFrame and the fitted encoder.
    """
    df_out = df.copy()

    # Ensure all categorical columns are string type before encoding
    for col in categorical_cols:
        if col not in df_out.columns:
            raise KeyError(f"Column {col!r} not found in DataFrame")
        df_out[col] = df_out[col].astype(str)

    if encoder is None:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        df_out[categorical_cols] = encoder.fit_transform(df_out[categorical_cols])
    else:
        df_out[categorical_cols] = encoder.transform(df_out[categorical_cols])

    return df_out, encoder


# ---------------------------------------------------------------------------
# Full preprocessing pipeline
# ---------------------------------------------------------------------------

def preprocess(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    target_col: str,
    strategy: str = "median",
    outlier_quantile: float = 0.99,
    artifacts: dict | None = None,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """
    Run the full preprocessing pipeline.

    Parameters
    ----------
    df               : Raw DataFrame (not modified).
    numeric_cols     : Numeric feature columns.
    categorical_cols : Categorical feature columns.
    target_col       : Name of the target column.
    strategy         : Imputation strategy.
    outlier_quantile : Quantile for outlier clipping.
    artifacts        : Pre-fitted artifacts (fill_values, clip_bounds, encoder).
                       Pass None to fit from scratch (training time).
                       Pass the dict from training to reuse at inference.

    Returns
    -------
    X       : Feature DataFrame, fully preprocessed.
    y       : Target Series.
    artifacts : Dict containing fill_values, clip_bounds, and encoder so
                callers can apply identical transforms to new data.
    """
    if artifacts is None:
        artifacts = {}

    df_work = df.copy()

    # 1. Impute missing values
    df_work, fill_values = impute_numeric(
        df_work, numeric_cols, strategy=strategy,
        fill_values=artifacts.get("fill_values"),
    )
    artifacts["fill_values"] = fill_values

    # 2. Clip outliers
    df_work, clip_bounds = clip_outliers(
        df_work, numeric_cols, quantile=outlier_quantile,
        clip_bounds=artifacts.get("clip_bounds"),
    )
    artifacts["clip_bounds"] = clip_bounds

    # 3. Encode categoricals
    df_work, encoder = encode_categoricals(
        df_work, categorical_cols,
        encoder=artifacts.get("encoder"),
    )
    artifacts["encoder"] = encoder

    # 4. Split features and target
    feature_cols = numeric_cols + categorical_cols
    X = df_work[feature_cols]
    y = df_work[target_col]

    return X, y, artifacts


# ---------------------------------------------------------------------------
# Train / test split helper
# ---------------------------------------------------------------------------

def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Wrapper around sklearn's train_test_split for consistent splits."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

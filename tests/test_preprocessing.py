"""
tests/test_preprocessing.py
----------------------------
Unit tests for src/preprocessing.py.

These tests are entirely self-contained — they do not read from disk and
do not require a trained model.  Each test creates a minimal DataFrame,
calls one preprocessing function, and asserts the expected behavior.
"""

import numpy as np
import pandas as pd
import pytest

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from preprocessing import (
    clip_outliers,
    encode_categoricals,
    impute_numeric,
    preprocess,
    split_data,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Small DataFrame with missing values and a categorical column."""
    return pd.DataFrame(
        {
            "MedInc": [1.0, 2.0, np.nan, 4.0, 5.0],
            "HouseAge": [10.0, np.nan, 30.0, 40.0, 50.0],
            "AveRooms": [3.0, 4.0, 5.0, np.nan, 7.0],
            "OceanProximity": ["NEAR BAY", "INLAND", "NEAR OCEAN", "INLAND", "ISLAND"],
            "MedHouseVal": [1.5, 2.5, 3.5, 4.5, 5.5],
        }
    )


# ─────────────────────────────────────────────────────────────────────────────
# impute_numeric tests
# ─────────────────────────────────────────────────────────────────────────────

class TestImputeNumeric:
    """Tests for the impute_numeric function."""

    def test_median_imputation_fills_nans(self, sample_df):
        """Median strategy must replace all NaN values."""
        df_out, _ = impute_numeric(sample_df, ["MedInc", "HouseAge", "AveRooms"])
        assert df_out[["MedInc", "HouseAge", "AveRooms"]].isnull().sum().sum() == 0

    def test_median_imputation_uses_correct_value(self, sample_df):
        """The fill value for MedInc should equal its median (excluding NaN)."""
        df_out, fill_values = impute_numeric(sample_df, ["MedInc"])
        expected_median = sample_df["MedInc"].median()
        assert fill_values["MedInc"] == expected_median
        # The NaN row (index 2) should be filled with that median
        assert df_out.loc[2, "MedInc"] == expected_median

    def test_does_not_modify_original_dataframe(self, sample_df):
        """impute_numeric must return a copy, never mutate the input."""
        original_nan_count = sample_df.isnull().sum().sum()
        _ = impute_numeric(sample_df, ["MedInc", "HouseAge"])
        # Original should still have the same number of NaNs
        assert sample_df.isnull().sum().sum() == original_nan_count

    def test_mean_imputation_strategy(self, sample_df):
        """Mean strategy should fill with the column mean."""
        df_out, fill_values = impute_numeric(sample_df, ["MedInc"], strategy="mean")
        expected_mean = sample_df["MedInc"].mean()
        assert abs(fill_values["MedInc"] - expected_mean) < 1e-6

    def test_invalid_strategy_raises_value_error(self, sample_df):
        """Passing an unknown strategy should raise ValueError, not silently fail."""
        with pytest.raises(ValueError, match="Unknown imputation strategy"):
            impute_numeric(sample_df, ["MedInc"], strategy="garbage")

    def test_reuses_precomputed_fill_values(self, sample_df):
        """
        If fill_values is provided, impute_numeric must use them rather than
        recomputing from the data (critical for consistent inference-time behavior).
        """
        precomputed = {"MedInc": 99.0}
        df_out, _ = impute_numeric(sample_df, ["MedInc"], fill_values=precomputed)
        assert df_out.loc[2, "MedInc"] == 99.0

    def test_missing_column_raises_key_error(self, sample_df):
        """Requesting a column that doesn't exist must raise KeyError."""
        with pytest.raises(KeyError):
            impute_numeric(sample_df, ["NonExistentColumn"])


# ─────────────────────────────────────────────────────────────────────────────
# encode_categoricals tests
# ─────────────────────────────────────────────────────────────────────────────

class TestEncodeCategoricals:
    """Tests for the encode_categoricals function."""

    def test_encodes_to_numeric(self, sample_df):
        """After encoding, the categorical column must be numeric."""
        df_out, _ = encode_categoricals(sample_df, ["OceanProximity"])
        assert pd.api.types.is_numeric_dtype(df_out["OceanProximity"])

    def test_does_not_modify_original_dataframe(self, sample_df):
        """encode_categoricals must not mutate the input DataFrame."""
        original_dtype = sample_df["OceanProximity"].dtype
        _ = encode_categoricals(sample_df, ["OceanProximity"])
        assert sample_df["OceanProximity"].dtype == original_dtype

    def test_missing_column_raises_key_error(self, sample_df):
        """Requesting a column that doesn't exist must raise KeyError."""
        with pytest.raises(KeyError):
            encode_categoricals(sample_df, ["NoSuchColumn"])

    def test_encoder_reuse_gives_consistent_encoding(self, sample_df):
        """
        Encoding a second dataset with the saved encoder must produce the same
        integer codes for the same category labels.
        """
        df_out1, encoder = encode_categoricals(sample_df, ["OceanProximity"])
        df_out2, _ = encode_categoricals(sample_df.copy(), ["OceanProximity"], encoder=encoder)
        pd.testing.assert_series_equal(
            df_out1["OceanProximity"].reset_index(drop=True),
            df_out2["OceanProximity"].reset_index(drop=True),
        )


# ─────────────────────────────────────────────────────────────────────────────
# clip_outliers tests
# ─────────────────────────────────────────────────────────────────────────────

class TestClipOutliers:
    """Tests for the clip_outliers function."""

    def test_clips_values_above_quantile(self):
        """Values above the 90th percentile should be clipped down."""
        df = pd.DataFrame({"x": list(range(100)) + [9999]})
        df_out, bounds = clip_outliers(df, ["x"], quantile=0.90)
        upper = bounds["x"][1]
        assert df_out["x"].max() <= upper

    def test_invalid_quantile_raises(self):
        """Quantile must be strictly between 0 and 1."""
        df = pd.DataFrame({"x": [1, 2, 3]})
        with pytest.raises(ValueError):
            clip_outliers(df, ["x"], quantile=1.5)

    def test_does_not_modify_original(self):
        """clip_outliers must return a copy."""
        df = pd.DataFrame({"x": [1, 2, 9999]})
        _ = clip_outliers(df, ["x"], quantile=0.9)
        assert df["x"].max() == 9999  # original unchanged


# ─────────────────────────────────────────────────────────────────────────────
# Full pipeline test
# ─────────────────────────────────────────────────────────────────────────────

class TestPreprocess:
    """Integration-style unit test for the full preprocess() pipeline."""

    def test_preprocess_removes_all_nans(self, sample_df):
        """After preprocess(), X must have no NaN values."""
        X, y, _ = preprocess(
            sample_df,
            numeric_cols=["MedInc", "HouseAge", "AveRooms"],
            categorical_cols=["OceanProximity"],
            target_col="MedHouseVal",
        )
        assert X.isnull().sum().sum() == 0

    def test_preprocess_returns_correct_shapes(self, sample_df):
        """X and y must have the same number of rows as the input."""
        X, y, _ = preprocess(
            sample_df,
            numeric_cols=["MedInc", "HouseAge", "AveRooms"],
            categorical_cols=["OceanProximity"],
            target_col="MedHouseVal",
        )
        assert len(X) == len(sample_df)
        assert len(y) == len(sample_df)

    def test_artifacts_can_be_reused(self, sample_df):
        """Artifacts from training must be usable to transform new data without errors."""
        _, _, artifacts = preprocess(
            sample_df,
            numeric_cols=["MedInc", "HouseAge", "AveRooms"],
            categorical_cols=["OceanProximity"],
            target_col="MedHouseVal",
        )
        # Apply the same artifacts to a copy — should not raise
        X_new, y_new, _ = preprocess(
            sample_df.copy(),
            numeric_cols=["MedInc", "HouseAge", "AveRooms"],
            categorical_cols=["OceanProximity"],
            target_col="MedHouseVal",
            artifacts=artifacts,
        )
        assert X_new.isnull().sum().sum() == 0

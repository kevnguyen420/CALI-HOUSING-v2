"""
tests/test_data_validation.py
------------------------------
Data validation tests — these load the actual dataset from disk and verify
that it meets our schema and quality expectations.

These tests are meant to catch:
  - Accidental data corruption
  - Schema drift between data versions
  - Unexpected target values or ranges

Skip gracefully if the data file hasn't been generated yet (CI will generate
it before running tests, but local development may not have it).
"""

import os

import numpy as np
import pandas as pd
import pytest

DATA_PATH = "data/housing_raw.csv"

# If the dataset doesn't exist yet, skip all tests in this module
pytestmark = pytest.mark.skipif(
    not os.path.exists(DATA_PATH),
    reason=f"Dataset not found at {DATA_PATH}. Run: python src/prepare_data.py",
)


@pytest.fixture(scope="module")
def housing_df() -> pd.DataFrame:
    """Load the dataset once per test module (not once per test)."""
    return pd.read_csv(DATA_PATH)


# ─────────────────────────────────────────────────────────────────────────────
# Schema tests
# ─────────────────────────────────────────────────────────────────────────────

class TestSchemaValidation:

    EXPECTED_COLUMNS = [
        "MedInc", "HouseAge", "AveRooms", "AveBedrms",
        "Population", "AveOccup", "Latitude", "Longitude",
        "OceanProximity", "MedHouseVal",
    ]

    def test_all_expected_columns_present(self, housing_df):
        """Every column the model expects must be present in the raw data."""
        for col in self.EXPECTED_COLUMNS:
            assert col in housing_df.columns, f"Column {col!r} is missing from dataset"

    def test_minimum_row_count(self, housing_df):
        """The dataset must have at least 1,000 rows per project requirements."""
        assert len(housing_df) >= 1_000, (
            f"Dataset has only {len(housing_df)} rows; minimum is 1,000"
        )

    def test_dataset_has_at_least_8_features(self, housing_df):
        """Project requirements: at least 8 feature columns (excluding target)."""
        feature_cols = [c for c in housing_df.columns if c != "MedHouseVal"]
        assert len(feature_cols) >= 8, (
            f"Only {len(feature_cols)} feature columns found; need at least 8"
        )

    def test_has_both_numeric_and_categorical_columns(self, housing_df):
        """Dataset must include a mix of types as required."""
        numeric_count = housing_df.select_dtypes(include=[np.number]).shape[1]
        # OceanProximity is stored as object/string
        cat_count = housing_df.select_dtypes(include=["object"]).shape[1]
        assert numeric_count >= 1, "Expected at least one numeric column"
        assert cat_count >= 1, "Expected at least one categorical column (OceanProximity)"


# ─────────────────────────────────────────────────────────────────────────────
# Missing value tests
# ─────────────────────────────────────────────────────────────────────────────

class TestMissingValues:

    def test_dataset_contains_some_missing_values(self, housing_df):
        """We deliberately inject missing values; verify they are present."""
        total_missing = housing_df.isnull().sum().sum()
        assert total_missing > 0, (
            "Dataset has no missing values. "
            "Run prepare_data.py to inject them."
        )

    def test_target_column_has_no_missing_values(self, housing_df):
        """The target variable must never be NaN — we can't train on unknown targets."""
        assert housing_df["MedHouseVal"].isnull().sum() == 0


# ─────────────────────────────────────────────────────────────────────────────
# Target variable tests
# ─────────────────────────────────────────────────────────────────────────────

class TestTargetVariable:

    def test_target_is_positive(self, housing_df):
        """House prices cannot be negative."""
        assert (housing_df["MedHouseVal"] > 0).all(), (
            "Found non-positive values in MedHouseVal"
        )

    def test_target_within_realistic_range(self, housing_df):
        """
        California Housing prices are in units of $100,000 and should
        fall roughly between $0.15 (15k) and $5.01 (501k cap in original data).
        """
        assert housing_df["MedHouseVal"].min() >= 0.1
        assert housing_df["MedHouseVal"].max() <= 6.0, (
            f"Max target value {housing_df['MedHouseVal'].max():.2f} "
            "seems unrealistically high"
        )

    def test_target_has_meaningful_variance(self, housing_df):
        """If the target has no variance, the model has nothing to learn."""
        assert housing_df["MedHouseVal"].std() > 0.1


# ─────────────────────────────────────────────────────────────────────────────
# Feature range tests
# ─────────────────────────────────────────────────────────────────────────────

class TestFeatureRanges:

    def test_latitude_in_california_range(self, housing_df):
        """California latitudes are between roughly 32°N and 42°N."""
        assert housing_df["Latitude"].between(32, 42).all(), (
            "Some Latitude values are outside California's geographic bounds"
        )

    def test_longitude_in_california_range(self, housing_df):
        """California longitudes are between roughly -125° and -114°."""
        assert housing_df["Longitude"].between(-126, -113).all(), (
            "Some Longitude values are outside California's geographic bounds"
        )

    def test_house_age_non_negative(self, housing_df):
        """House age cannot be negative."""
        non_null_ages = housing_df["HouseAge"].dropna()
        assert (non_null_ages >= 0).all()

    def test_ocean_proximity_known_categories(self, housing_df):
        """OceanProximity must only contain the five known categories."""
        valid_categories = {"NEAR BAY", "NEAR OCEAN", "INLAND", "<1H OCEAN", "ISLAND"}
        actual = set(housing_df["OceanProximity"].dropna().unique())
        unexpected = actual - valid_categories
        assert not unexpected, (
            f"Unexpected OceanProximity values: {unexpected}"
        )

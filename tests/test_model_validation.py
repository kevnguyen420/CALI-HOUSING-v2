"""
tests/test_model_validation.py
-------------------------------
Model validation tests.  These train a lightweight model on a tiny sample
to verify that the model integration works correctly — not to benchmark
full performance (that's what the training job does).

Using a small sample keeps the test suite fast (< 5 seconds total).
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from preprocessing import preprocess, split_data
from evaluation import compute_metrics


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def tiny_dataset() -> pd.DataFrame:
    """
    200-row synthetic dataset with the same schema as California Housing.
    Using synthetic data (not the real file) keeps this test self-contained
    and runnable even if data/housing_raw.csv hasn't been generated yet.
    """
    rng = np.random.default_rng(42)
    n = 200

    df = pd.DataFrame(
        {
            "MedInc": rng.uniform(0.5, 15.0, n),
            "HouseAge": rng.uniform(1, 52, n),
            "AveRooms": rng.uniform(2, 10, n),
            "AveBedrms": rng.uniform(0.5, 3.0, n),
            "Population": rng.uniform(100, 5000, n),
            "AveOccup": rng.uniform(1, 6, n),
            "Latitude": rng.uniform(32, 42, n),
            "Longitude": rng.uniform(-125, -114, n),
            "OceanProximity": rng.choice(
                ["NEAR BAY", "INLAND", "NEAR OCEAN", "<1H OCEAN", "ISLAND"], n
            ),
        }
    )

    # Target: loosely correlated with MedInc so R² won't be zero
    df["MedHouseVal"] = 0.5 * df["MedInc"] + rng.uniform(0, 1, n)

    # Inject some missing values to exercise preprocessing
    for col in ["AveRooms", "AveBedrms", "HouseAge"]:
        mask = rng.random(n) < 0.05
        df.loc[mask, col] = np.nan

    return df


@pytest.fixture(scope="module")
def trained_model_and_test_data(tiny_dataset):
    """Train a quick RF model and return (model, X_test, y_test)."""
    numeric_cols = [
        "MedInc", "HouseAge", "AveRooms", "AveBedrms",
        "Population", "AveOccup", "Latitude", "Longitude",
    ]
    categorical_cols = ["OceanProximity"]

    X, y, _ = preprocess(
        tiny_dataset,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        target_col="MedHouseVal",
    )
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=10, random_state=42)
    model.fit(X_train, y_train)

    return model, X_test, y_test


# ─────────────────────────────────────────────────────────────────────────────
# Prediction shape and type tests
# ─────────────────────────────────────────────────────────────────────────────

class TestPredictionContract:
    """Verify the model honors its output contract."""

    def test_predictions_are_numpy_array(self, trained_model_and_test_data):
        """model.predict() must return a numpy array."""
        model, X_test, _ = trained_model_and_test_data
        preds = model.predict(X_test)
        assert isinstance(preds, np.ndarray), (
            f"Expected np.ndarray, got {type(preds)}"
        )

    def test_predictions_length_matches_input(self, trained_model_and_test_data):
        """One prediction per input row."""
        model, X_test, _ = trained_model_and_test_data
        preds = model.predict(X_test)
        assert len(preds) == len(X_test), (
            f"Got {len(preds)} predictions for {len(X_test)} rows"
        )

    def test_predictions_are_1d(self, trained_model_and_test_data):
        """Regression output should be a flat 1-D array."""
        model, X_test, _ = trained_model_and_test_data
        preds = model.predict(X_test)
        assert preds.ndim == 1, f"Expected 1-D array, got shape {preds.shape}"

    def test_predictions_are_finite(self, trained_model_and_test_data):
        """No NaN or Inf in predictions."""
        model, X_test, _ = trained_model_and_test_data
        preds = model.predict(X_test)
        assert np.isfinite(preds).all(), "Predictions contain NaN or Inf"

    def test_predictions_are_positive(self, trained_model_and_test_data):
        """House prices must be positive."""
        model, X_test, _ = trained_model_and_test_data
        preds = model.predict(X_test)
        assert (preds > 0).all(), "Some predicted house prices are non-positive"


# ─────────────────────────────────────────────────────────────────────────────
# Minimum performance threshold tests
# ─────────────────────────────────────────────────────────────────────────────

class TestMinimumPerformance:
    """
    Sanity-check that the model learns something from the data.

    We use very lenient thresholds here because the tiny 200-row synthetic
    dataset is not the real dataset.  The strict production thresholds live
    in the training script.
    """

    MIN_R2 = 0.1          # just needs to be better than predicting the mean
    MAX_RMSE = 5.0        # very generous for synthetic data on [0, ~8] scale

    def test_r2_above_minimum(self, trained_model_and_test_data):
        """R² must be positive — the model must beat a baseline mean predictor."""
        model, X_test, y_test = trained_model_and_test_data
        preds = model.predict(X_test)
        metrics = compute_metrics(y_test, preds)
        assert metrics["r2"] >= self.MIN_R2, (
            f"R² = {metrics['r2']:.4f} is below minimum {self.MIN_R2}. "
            "Model may not be learning from the data."
        )

    def test_rmse_below_maximum(self, trained_model_and_test_data):
        """RMSE should be well below the target range variance."""
        model, X_test, y_test = trained_model_and_test_data
        preds = model.predict(X_test)
        metrics = compute_metrics(y_test, preds)
        assert metrics["rmse"] <= self.MAX_RMSE, (
            f"RMSE = {metrics['rmse']:.4f} exceeds maximum {self.MAX_RMSE}."
        )

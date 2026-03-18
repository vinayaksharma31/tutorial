"""Tests for the feature engineering module."""

import pandas as pd
import pytest

from tutorial.models.features import (
    add_calendar_features, create_design_matrices, create_prediction_matrix,
    split_by_date,
)


class TestAddCalendarFeatures:
    """Test calendar feature extraction."""

    def test_add_calendar_features_basic(self):
        """Test that calendar features are correctly extracted."""
        df = pd.DataFrame({
            "datetime": pd.to_datetime([
                "2024-01-15 14:00",  # Jan, Monday, 2 PM
                "2024-12-25 00:00",  # Dec, Wednesday, midnight
            ]),
            "load_mw": [1000, 2000],
        })

        result = add_calendar_features(df)

        assert "month" in result.columns
        assert "hour" in result.columns
        assert "weekday" in result.columns
        assert "is_weekend" in result.columns

        # Jan 15, 2024 is a Monday
        assert result["month"].iloc[0] == 1
        assert result["hour"].iloc[0] == 14
        assert result["weekday"].iloc[0] == 0  # Monday
        assert result["is_weekend"].iloc[0] == 0

    def test_add_calendar_features_weekend(self):
        """Test that weekend detection works."""
        df = pd.DataFrame({
            "datetime": pd.to_datetime([
                "2024-01-13 00:00",  # Saturday
                "2024-01-14 00:00",  # Sunday
                "2024-01-15 00:00",  # Monday
            ]),
            "load_mw": [1000, 1100, 1200],
        })

        result = add_calendar_features(df)

        assert result["is_weekend"].iloc[0] == 1  # Saturday
        assert result["is_weekend"].iloc[1] == 1  # Sunday
        assert result["is_weekend"].iloc[2] == 0  # Monday


class TestCreateDesignMatrices:
    """Test design matrix creation."""

    def test_create_design_matrices_basic(self):
        """Test basic design matrix creation."""
        df = pd.DataFrame({
            "load_mw": [1000, 1100, 1200],
            "temperature_f": [30, 35, 40],
        })

        y, X = create_design_matrices(df, "load_mw ~ temperature_f")

        assert y.shape == (3, 1)
        assert X.shape == (3, 2)  # Intercept + temperature
        assert "Intercept" in X.columns
        assert "temperature_f" in X.columns

    def test_create_design_matrices_quadratic(self):
        """Test design matrix with quadratic term."""
        df = pd.DataFrame({
            "load_mw": [1000, 1100, 1200],
            "temperature_f": [30, 35, 40],
        })

        y, X = create_design_matrices(
            df, "load_mw ~ temperature_f + I(temperature_f ** 2)"
        )

        assert X.shape == (3, 3)  # Intercept + temp + temp²
        assert "I(temperature_f ** 2)" in X.columns


    def test_create_prediction_matrix_no_response(self):
        """Test that prediction matrix works without response variable."""
        df = pd.DataFrame({
            "temperature_f": [30, 35, 40],
        })

        X = create_prediction_matrix(df)

        assert X.shape == (3, 3)  # Intercept + temperature + temperature²
        assert "Intercept" in X.columns
        assert "temperature_f" in X.columns
        assert "I(temperature_f ** 2)" in X.columns

class TestSplitByDate:
    """Test date-based train/test splitting."""

    def test_split_by_date_basic(self):
        """Test that split correctly divides data by date."""
        df = pd.DataFrame({
            "datetime": pd.date_range("2024-01-01", periods=10, freq="h"),
            "load_mw": range(1000, 1010),
        })

        y = pd.DataFrame({"load_mw": range(1000, 1010)})
        X = pd.DataFrame({"feature": range(10)})

        splits = split_by_date(
            df, y, X,
            train_start="2024-01-01", train_end="2024-01-01 05:00",
            test_start="2024-01-01 06:00", test_end="2024-01-01 23:00",
        )

        assert len(splits["X_train"]) == 6  # 00:00 to 05:00
        assert len(splits["X_test"]) == 4   # 06:00 to 09:00
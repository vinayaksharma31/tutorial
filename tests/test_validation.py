"""Tests for the data validation module."""

import pandas as pd
import pytest

from tutorial.data.validation import (
    validate_columns, validate_no_nulls, validate_load_range,
    validate_temp_range, validate_data, clean_data,
)


class TestValidateColumns:
    """Test column validation."""

    def test_validate_columns_pass(self):
        """Test that validation passes when all required columns exist."""
        df = pd.DataFrame({
            "datetime": [1],
            "load_mw": [100],
            "temperature_f": [30.0],
        })

        # Should not raise
        validate_columns(df, required=["datetime", "load_mw"])

    def test_validate_columns_fail(self):
        """Test that validation fails when required columns are missing."""
        df = pd.DataFrame({"datetime": [1]})

        with pytest.raises(ValueError, match="Missing required columns"):
            validate_columns(df, required=["datetime", "load_mw"])


class TestValidateNoNulls:
    """Test null value detection."""

    def test_validate_no_nulls_pass(self):
        """Test that validation passes when no nulls exist."""
        df = pd.DataFrame({
            "load_mw": [100, 200, 300],
            "temperature_f": [30.0, 35.0, 40.0],
        })

        # Should not raise
        validate_no_nulls(df, columns=["load_mw", "temperature_f"])

    def test_validate_no_nulls_fail(self):
        """Test that validation fails when nulls exist."""
        df = pd.DataFrame({
            "load_mw": [100, None, 300],
            "temperature_f": [30.0, 35.0, 40.0],
        })

        with pytest.raises(ValueError, match="Null values found"):
            validate_no_nulls(df, columns=["load_mw"])


class TestValidateLoadRange:
    """Test load value bounds checking."""

    def test_validate_load_range_pass(self):
        """Test that validation passes for reasonable load values."""
        df = pd.DataFrame({"load_mw": [5000, 15000, 25000]})

        # Should not raise
        validate_load_range(df)

    def test_validate_load_range_fail_negative(self):
        """Test that validation fails for negative load."""
        df = pd.DataFrame({"load_mw": [5000, -100, 15000]})

        with pytest.raises(ValueError, match="Load out of range"):
            validate_load_range(df)

    def test_validate_load_range_fail_too_high(self):
        """Test that validation fails for unreasonably high load."""
        df = pd.DataFrame({"load_mw": [5000, 100000, 15000]})

        with pytest.raises(ValueError, match="Load out of range"):
            validate_load_range(df)


class TestValidateTempRange:
    """Test temperature bounds checking."""

    def test_validate_temp_range_pass(self):
        """Test that validation passes for reasonable temperatures."""
        df = pd.DataFrame({"temperature_f": [0, 50, 90]})

        # Should not raise
        validate_temp_range(df)

    def test_validate_temp_range_missing_column(self):
        """Test that validation gracefully skips if temp column is missing."""
        df = pd.DataFrame({"load_mw": [1000, 2000]})

        # Should not raise — just skips
        validate_temp_range(df)

    def test_validate_temp_range_fail(self):
        """Test that validation fails for out-of-range temperatures."""
        df = pd.DataFrame({"temperature_f": [30, 200]})

        with pytest.raises(ValueError, match="Temperature out of range"):
            validate_temp_range(df)


class TestCleanData:
    """Test data cleaning."""

    def test_clean_data_removes_null_load(self):
        """Test that clean_data removes rows with null load."""
        df = pd.DataFrame({
            "datetime": pd.date_range("2024-01-01", periods=5, freq="h"),
            "load_mw": [1000, None, 1200, 1300, None],
            "temperature_f": [30, 31, 32, 33, 34],
        })

        cleaned = clean_data(df)

        assert len(cleaned) == 3, "Should have 3 rows after removing nulls"
        assert cleaned["load_mw"].isnull().sum() == 0

    def test_clean_data_removes_duplicates(self):
        """Test that clean_data removes duplicate timestamps."""
        df = pd.DataFrame({
            "datetime": ["2024-01-01 00:00", "2024-01-01 00:00", "2024-01-01 01:00"],
            "load_mw": [1000, 1050, 1100],
            "temperature_f": [30, 31, 32],
        })
        df["datetime"] = pd.to_datetime(df["datetime"])

        cleaned = clean_data(df)

        assert len(cleaned) == 2, "Should have 2 rows after removing duplicates"
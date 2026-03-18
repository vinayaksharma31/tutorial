"""Tests for the data ingestion module."""

import pandas as pd
import pytest

from tutorial.data.ingestion import load_csv, merge_load_and_weather


class TestLoadCSV:
    """Test loading CSV files."""

    def test_load_csv_basic(self):
        """Test that load_csv reads a valid CSV correctly."""
        df = load_csv("data/sample_load_data.csv")

        assert len(df) == 24, "Should have 24 rows"
        assert list(df.columns) == ["datetime", "load_mw", "temperature_f"]
        assert df["datetime"].dtype == "datetime64[ns]"
        assert df["load_mw"].dtype == "int64"

    def test_load_csv_missing_file(self):
        """Test that load_csv raises error for missing file."""
        with pytest.raises(FileNotFoundError):
            load_csv("nonexistent_file.csv")

    def test_load_csv_datetime_parsing(self):
        """Test that datetime column is properly parsed."""
        df = load_csv("data/sample_load_data.csv")

        # First row should be 2024-01-01 00:00:00
        assert df["datetime"].iloc[0] == pd.Timestamp("2024-01-01 00:00:00")


class TestMergeLoadAndWeather:
    """Test merging load and weather DataFrames."""

    def test_merge_inner_join(self):
        """Test that merge uses inner join (only matching timestamps)."""
        load_df = pd.DataFrame({
            "datetime": pd.date_range("2024-01-01", periods=10, freq="h"),
            "load_mw": range(1000, 1010),
        })

        weather_df = pd.DataFrame({
            "datetime": pd.date_range("2024-01-01 01:00", periods=10, freq="h"),
            "temperature_f": range(30, 40),
        })

        from tutorial.data.ingestion import merge_load_and_weather
        merged = merge_load_and_weather(load_df, weather_df)

        # Inner join: only hours 01:00–09:00 match (9 rows)
        assert len(merged) == 9, f"Expected 9 rows, got {len(merged)}"

    def test_merge_preserves_columns(self):
        """Test that merge preserves all columns."""
        load_df = pd.DataFrame({
            "datetime": pd.date_range("2024-01-01", periods=5, freq="h"),
            "load_mw": [1000, 1100, 1200, 1300, 1400],
        })

        weather_df = pd.DataFrame({
            "datetime": pd.date_range("2024-01-01", periods=5, freq="h"),
            "temperature_f": [30, 32, 34, 36, 38],
        })

        from tutorial.data.ingestion import merge_load_and_weather
        merged = merge_load_and_weather(load_df, weather_df)

        assert "load_mw" in merged.columns
        assert "temperature_f" in merged.columns
        assert "datetime" in merged.columns
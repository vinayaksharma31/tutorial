"""Data validation module for checking energy data quality."""

import logging

import pandas as pd

logger = logging.getLogger(__name__)

# Constants: reasonable bounds for energy data
LOAD_MIN_MW = 0
LOAD_MAX_MW = 50_000  # ISO-NE peak is ~28,000 MW; 50k gives headroom
TEMP_MIN_F = -40
TEMP_MAX_F = 130

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean common data issues before validation.

    Handles:
    - Drops rows with null load_mw values (can't interpolate load reliably)
    - Interpolates small temperature gaps (1-2 hours)
    - Removes duplicate timestamps

    Parameters
    ----------
    df : pd.DataFrame
        Raw merged DataFrame.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with issues resolved.
    """
    original_len = len(df)

    # Remove duplicate timestamps
    if df["datetime"].duplicated().any():
        n_dupes = df["datetime"].duplicated().sum()
        df = df.drop_duplicates(subset="datetime", keep="first")
        logger.warning("Removed %d duplicate timestamps.", n_dupes)

    # Drop rows where load is null (can't guess load values)
    null_load = df["load_mw"].isnull().sum()
    if null_load > 0:
        df = df.dropna(subset=["load_mw"])
        logger.warning("Dropped %d rows with null load_mw.", null_load)

    # Interpolate small temperature gaps (if column exists)
    if "temperature_f" in df.columns:
        null_temp = df["temperature_f"].isnull().sum()
        if null_temp > 0:
            df["temperature_f"] = df["temperature_f"].interpolate(method="linear")
            logger.warning(
                "Interpolated %d null temperature values.", null_temp
            )

    df = df.reset_index(drop=True)

    logger.info(
        "Cleaning done: %d → %d rows (%d removed).",
        original_len,
        len(df),
        original_len - len(df),
    )

    return df

def validate_columns(df: pd.DataFrame, required: list[str]) -> None:
    """Check that all required columns are present.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to validate.
    required : list of str
        Column names that must be present.

    Raises
    ------
    ValueError
        If any required column is missing.
    """
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    logger.info("Column check passed: %s", required)


def validate_no_nulls(df: pd.DataFrame, columns: list[str]) -> None:
    """Check for missing values in specific columns.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to validate.
    columns : list of str
        Column names to check for nulls.

    Raises
    ------
    ValueError
        If any null values are found.
    """
    null_counts = df[columns].isnull().sum()
    has_nulls = null_counts[null_counts > 0]

    if len(has_nulls) > 0:
        raise ValueError(f"Null values found:\n{has_nulls}")

    logger.info("Null check passed.")


def validate_load_range(df: pd.DataFrame) -> None:
    """Check that load values are within reasonable bounds.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'load_mw' column.

    Raises
    ------
    ValueError
        If any load values fall outside expected range.
    """
    out_of_range = df[
        (df["load_mw"] < LOAD_MIN_MW) | (df["load_mw"] > LOAD_MAX_MW)
    ]

    if len(out_of_range) > 0:
        raise ValueError(
            f"Load out of range [{LOAD_MIN_MW}, {LOAD_MAX_MW}]: "
            f"{len(out_of_range)} rows. "
            f"Min={df['load_mw'].min()}, Max={df['load_mw'].max()}"
        )

    logger.info(
        "Load range check passed (%.0f – %.0f MW).",
        df["load_mw"].min(),
        df["load_mw"].max(),
    )


def validate_temp_range(df: pd.DataFrame) -> None:
    """Check that temperature values are within reasonable bounds.

    Only runs if 'temperature_f' column exists in the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Optionally contains 'temperature_f' column.

    Raises
    ------
    ValueError
        If any temperature values fall outside expected range.
    """
    if "temperature_f" not in df.columns:
        logger.info("No temperature column — skipping temp range check.")
        return

    out_of_range = df[
        (df["temperature_f"] < TEMP_MIN_F) | (df["temperature_f"] > TEMP_MAX_F)
    ]

    if len(out_of_range) > 0:
        raise ValueError(
            f"Temperature out of range [{TEMP_MIN_F}, {TEMP_MAX_F}]: "
            f"{len(out_of_range)} rows. "
            f"Min={df['temperature_f'].min()}, Max={df['temperature_f'].max()}"
        )

    logger.info(
        "Temp range check passed (%.1f – %.1f °F).",
        df["temperature_f"].min(),
        df["temperature_f"].max(),
    )


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Run all validation checks on the data.

    This is the main entry point. It automatically detects
    which columns are present and runs the appropriate checks.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to validate. Must have at least
        'datetime' and 'load_mw' columns.

    Returns
    -------
    pd.DataFrame
        The same DataFrame, unchanged, if all checks pass.
    """
    logger.info("Starting data validation (%d rows)...", len(df))

    # These columns are always required
    validate_columns(df, required=["datetime", "load_mw"])

    # Check nulls in all numeric columns that exist
    check_cols = ["datetime", "load_mw"]
    optional_cols = [
        "temperature_f", "humidity_pct", "wind_speed_mph",
        "solar_radiation_wm2", "dni_wm2", "cloud_cover_pct",
    ]
    for col in optional_cols:
        if col in df.columns:
            check_cols.append(col)

    validate_no_nulls(df, columns=check_cols)
    validate_load_range(df)
    validate_temp_range(df)

    logger.info("All validation checks passed.")

    return df
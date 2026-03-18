"""Feature engineering module using patsy for design matrices."""

import logging

import pandas as pd
from patsy import dmatrix, dmatrices

logger = logging.getLogger(__name__)

# Default model formula
DEFAULT_FORMULA = "load_mw ~ temperature_f + I(temperature_f ** 2)"


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract calendar features from the datetime column.

    Adds columns that can be used in patsy formulas with C() for
    categorical treatment (e.g., C(month), C(hour), C(weekday)).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a 'datetime' column.

    Returns
    -------
    pd.DataFrame
        Copy of df with added columns:
        - month (1–12)
        - hour (0–23)
        - weekday (0=Monday, 6=Sunday)
        - is_weekend (0 or 1)
    """
    df = df.copy()

    dt = df["datetime"]
    df["month"] = dt.dt.month
    df["hour"] = dt.dt.hour
    df["weekday"] = dt.dt.weekday
    df["is_weekend"] = (dt.dt.weekday >= 5).astype(int)

    logger.info(
        "Added calendar features: month, hour, weekday, is_weekend"
    )

    return df


def create_design_matrices(
    df: pd.DataFrame,
    formula: str = DEFAULT_FORMULA,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create response (y) and predictor (X) design matrices using patsy.

    Takes any DataFrame and any patsy formula, and returns the
    corresponding y and X matrices. This is a general-purpose
    function — change the formula to change the model.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain all variables referenced in the formula.
    formula : str, optional
        Patsy formula string (e.g., 'y ~ x1 + x2 + I(x1 ** 2)').

    Returns
    -------
    tuple of (y, X)
        y : pd.DataFrame — the response variable(s).
        X : pd.DataFrame — the predictor matrix (includes intercept).

    Example
    -------
    >>> y, X = create_design_matrices(df, "load_mw ~ temperature_f")
    >>> print(X.columns.tolist())
    ['Intercept', 'temperature_f']
    """
    logger.info("Creating design matrices with formula: %s", formula)

    y, X = dmatrices(formula, data=df, return_type="dataframe")

    logger.info(
        "y %s, X %s — columns: %s",
        y.shape,
        X.shape,
        X.columns.tolist(),
    )

    return y, X


def split_by_date(
    df: pd.DataFrame,
    y: pd.DataFrame,
    X: pd.DataFrame,
    train_start: str,
    train_end: str,
    test_start: str,
    test_end: str,
) -> dict[str, pd.DataFrame]:
    """Split y and X into train/test sets based on date ranges.

    Uses the 'datetime' column in df to determine which rows
    belong to the training set and which to the test set.

    Parameters
    ----------
    df : pd.DataFrame
        The original DataFrame, must have a 'datetime' column.
        Used only for date filtering — not modified.
    y : pd.DataFrame
        Response matrix (from create_design_matrices).
    X : pd.DataFrame
        Predictor matrix (from create_design_matrices).
    train_start : str
        Training period start (e.g., '2024-07-01').
    train_end : str
        Training period end (inclusive).
    test_start : str
        Test period start.
    test_end : str
        Test period end (inclusive).

    Returns
    -------
    dict with keys:
        'X_train', 'X_test', 'y_train', 'y_test',
        'df_train', 'df_test'
        Each is a pd.DataFrame.
    """
    dt = df["datetime"]

    train_mask = (dt >= pd.Timestamp(train_start)) & (dt <= pd.Timestamp(train_end))
    test_mask = (dt >= pd.Timestamp(test_start)) & (dt <= pd.Timestamp(test_end))

    result = {
        "X_train": X.loc[train_mask],
        "X_test": X.loc[test_mask],
        "y_train": y.loc[train_mask],
        "y_test": y.loc[test_mask],
        "df_train": df.loc[train_mask],
        "df_test": df.loc[test_mask],
    }

    logger.info(
        "Split: train=%d rows (%s to %s), test=%d rows (%s to %s)",
        len(result["X_train"]),
        train_start,
        train_end,
        len(result["X_test"]),
        test_start,
        test_end,
    )

    return result

from patsy import dmatrix  # add this to the existing patsy import at the top


def create_prediction_matrix(
    df: pd.DataFrame,
    formula: str = DEFAULT_FORMULA,
) -> pd.DataFrame:
    """Create a predictor matrix for forecasting (no response variable needed).

    Use this when you have future weather data (from a forecast)
    but no load values yet — that's what you're predicting.

    Only the right-hand side of the formula is used, so the
    DataFrame does NOT need to contain the response variable (load_mw).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain all predictor variables referenced in the formula
        (e.g., 'temperature_f'). Does NOT need 'load_mw'.
    formula : str, optional
        Patsy formula string. Only the right-hand side (after ~) is used.

    Returns
    -------
    pd.DataFrame
        Design matrix with the same columns as training X.

    Example
    -------
    >>> future_weather = pd.DataFrame({'temperature_f': [30.0, 60.0, 90.0]})
    >>> X_forecast = create_prediction_matrix(future_weather)
    >>> # X_forecast has columns: Intercept, temperature_f, I(temperature_f ** 2)
    """
    # Extract right-hand side of formula (everything after ~)
    rhs = formula.split("~")[1].strip()

    logger.info("Creating prediction matrix with features: %s", rhs)

    X = dmatrix(rhs, data=df, return_type="dataframe")

    logger.info("Created prediction matrix %s", X.shape)

    return X
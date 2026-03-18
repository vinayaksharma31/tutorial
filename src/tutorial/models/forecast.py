"""Forecasting module using scikit-learn linear regression."""

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score

logger = logging.getLogger(__name__)


def fit_model(X_train: pd.DataFrame, y_train: pd.DataFrame) -> LinearRegression:
    """Fit a linear regression model.

    Parameters
    ----------
    X_train : pd.DataFrame
        Predictor matrix (from create_design_matrices).
    y_train : pd.DataFrame
        Response matrix (single column).

    Returns
    -------
    LinearRegression
        The fitted model object.
    """
    model = LinearRegression(fit_intercept=False)
    model.fit(X_train, y_train.values.ravel())

    logger.info("Model fitted with %d features on %d rows.", X_train.shape[1], X_train.shape[0])

    # Log coefficients for inspection
    for name, coef in zip(X_train.columns, model.coef_):
        logger.info("  %-35s  %12.4f", name, coef)

    return model


def predict(model: LinearRegression, X: pd.DataFrame) -> np.ndarray:
    """Generate predictions from a fitted model.

    Parameters
    ----------
    model : LinearRegression
        A fitted model (from fit_model).
    X : pd.DataFrame
        Predictor matrix — must have the same columns as training X.

    Returns
    -------
    np.ndarray
        Predicted values, shape (n,).
    """
    y_pred = model.predict(X)

    logger.info("Generated %d predictions.", len(y_pred))

    return y_pred


def evaluate(
    y_actual: np.ndarray | pd.DataFrame,
    y_predicted: np.ndarray,
) -> dict[str, float]:
    """Compute forecast accuracy metrics.

    Parameters
    ----------
    y_actual : array-like
        Actual observed values.
    y_predicted : array-like
        Model predictions.

    Returns
    -------
    dict
        Dictionary with keys:
        - 'mae': Mean Absolute Error (in MW)
        - 'mape': Mean Absolute Percentage Error (0–1 scale)
        - 'r2': R-squared (1.0 = perfect fit)
    """
    # Flatten in case y_actual is a DataFrame
    y_actual = np.asarray(y_actual).ravel()
    y_predicted = np.asarray(y_predicted).ravel()

    metrics = {
        "mae": mean_absolute_error(y_actual, y_predicted),
        "mape": mean_absolute_percentage_error(y_actual, y_predicted),
        "r2": r2_score(y_actual, y_predicted),
    }

    logger.info(
        "Metrics — MAE: %.0f MW, MAPE: %.2f%%, R²: %.4f",
        metrics["mae"],
        metrics["mape"] * 100,
        metrics["r2"],
    )

    return metrics
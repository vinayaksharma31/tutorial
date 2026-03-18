"""Plotting module using Plotly for interactive energy visualizations."""

import logging

import numpy as np
import pandas as pd
import plotly.graph_objects as go

logger = logging.getLogger(__name__)


def plot_load_profile(
    df: pd.DataFrame,
    title: str = "Load Profile",
) -> go.Figure:
    """Plot electricity load over time.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'datetime' and 'load_mw' columns.
    title : str, optional
        Chart title.

    Returns
    -------
    go.Figure
        Plotly figure object (can be displayed or added to Streamlit).
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["datetime"],
        y=df["load_mw"],
        mode="lines",
        name="Load (MW)",
        line=dict(color="#1f77b4", width=2),
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Datetime",
        yaxis_title="Load (MW)",
        template="plotly_white",
        hovermode="x unified",
    )

    logger.info("Created load profile plot with %d points.", len(df))

    return fig


def plot_actual_vs_predicted(
    df: pd.DataFrame,
    y_actual: np.ndarray | pd.DataFrame,
    y_predicted: np.ndarray,
    title: str = "Actual vs Predicted Load",
) -> go.Figure:
    """Plot actual load against model predictions.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'datetime' column for the x-axis.
    y_actual : array-like
        Observed load values.
    y_predicted : array-like
        Model-predicted load values.
    title : str, optional
        Chart title.

    Returns
    -------
    go.Figure
    """
    y_actual = np.asarray(y_actual).ravel()
    y_predicted = np.asarray(y_predicted).ravel()

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["datetime"],
        y=y_actual,
        mode="lines",
        name="Actual",
        line=dict(color="#1f77b4", width=2),
    ))

    fig.add_trace(go.Scatter(
        x=df["datetime"],
        y=y_predicted,
        mode="lines",
        name="Predicted",
        line=dict(color="#ff7f0e", width=2, dash="dash"),
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Datetime",
        yaxis_title="Load (MW)",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )

    logger.info("Created actual vs predicted plot with %d points.", len(df))

    return fig


def plot_scatter_temp_vs_load(
    df: pd.DataFrame,
    title: str = "Temperature vs Load",
) -> go.Figure:
    """Scatter plot of temperature vs load to visualize the relationship.

    This is the key diagnostic plot — you should see the U-shaped
    (or in summer, upward-sloping) curve that our quadratic model captures.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'temperature_f' and 'load_mw' columns.
    title : str, optional
        Chart title.

    Returns
    -------
    go.Figure
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["temperature_f"],
        y=df["load_mw"],
        mode="markers",
        name="Observed",
        marker=dict(color="#1f77b4", size=5, opacity=0.6),
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Temperature (°F)",
        yaxis_title="Load (MW)",
        template="plotly_white",
    )

    logger.info("Created scatter plot with %d points.", len(df))

    return fig


def plot_forecast(
    df_forecast: pd.DataFrame,
    title: str = "Load Forecast",
) -> go.Figure:
    """Plot a forward-looking load forecast.

    Parameters
    ----------
    df_forecast : pd.DataFrame
        Must contain 'datetime' and 'predicted_load_mw' columns.
        Optionally contains 'temperature_f' for a secondary axis.
    title : str, optional
        Chart title.

    Returns
    -------
    go.Figure
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df_forecast["datetime"],
        y=df_forecast["predicted_load_mw"],
        mode="lines+markers",
        name="Predicted Load (MW)",
        line=dict(color="#ff7f0e", width=2),
        marker=dict(size=4),
    ))

    # Add temperature on secondary y-axis if available
    if "temperature_f" in df_forecast.columns:
        fig.add_trace(go.Scatter(
            x=df_forecast["datetime"],
            y=df_forecast["temperature_f"],
            mode="lines",
            name="Temperature (°F)",
            line=dict(color="#2ca02c", width=1, dash="dot"),
            yaxis="y2",
        ))

        fig.update_layout(
            yaxis2=dict(
                title="Temperature (°F)",
                overlaying="y",
                side="right",
                showgrid=False,
            ),
        )

    fig.update_layout(
        title=title,
        xaxis_title="Datetime",
        yaxis_title="Load (MW)",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )

    logger.info("Created forecast plot with %d points.", len(df_forecast))

    return fig
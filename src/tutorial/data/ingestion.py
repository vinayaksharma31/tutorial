"""Data ingestion module for loading energy data from CSV, EIA API, and Open-Meteo."""

import logging
import os
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

# Boston, MA — representative weather station for ISO-NE
DEFAULT_LATITUDE = 42.36
DEFAULT_LONGITUDE = -71.06


def load_csv(filepath: str | Path) -> pd.DataFrame:
    """Load energy data from a CSV file.

    Parameters
    ----------
    filepath : str or Path
        Path to the CSV file. Must contain columns:
        'datetime', 'load_mw', 'temperature_f'

    Returns
    -------
    pd.DataFrame
        DataFrame with parsed datetime column.

    Raises
    ------
    FileNotFoundError
        If the file doesn't exist.
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")

    logger.info("Loading data from %s", filepath)

    df = pd.read_csv(
        filepath,
        parse_dates=["datetime"],
    )

    logger.info("Loaded %d rows from %s", len(df), filepath.name)

    return df


# ---------------------------------------------------------------------------
# EIA API — Hourly electricity demand
# ---------------------------------------------------------------------------

def fetch_eia_demand(
    start: str,
    end: str,
    respondent: str = "ISNE",
    api_key: str | None = None,
) -> pd.DataFrame:
    """Fetch hourly demand data from the EIA API.

    Parameters
    ----------
    start : str
        Start datetime in format 'YYYY-MM-DDTHH' (e.g., '2024-01-01T00').
    end : str
        End datetime in same format.
    respondent : str, optional
        ISO/RTO code. Default is 'ISNE' (ISO New England).
        Other options: 'NYIS', 'PJM', 'CISO', 'MISO', 'ERCO', 'SWPP'.
    api_key : str or None, optional
        EIA API key. If None, reads from EIA_API_KEY environment variable.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: 'datetime', 'load_mw', 'respondent'.

    Raises
    ------
    ValueError
        If no API key is provided or found in environment.
    requests.exceptions.HTTPError
        If the API returns an error status code.
    """
    if api_key is None:
        api_key = os.environ.get("EIA_API_KEY")
    if api_key is None:
        raise ValueError(
            "No API key provided. Either pass api_key parameter "
            "or set the EIA_API_KEY environment variable."
        )

    url = "https://api.eia.gov/v2/electricity/rto/region-data/data/"

    params = {
        "api_key": api_key,
        "frequency": "hourly",
        "data[0]": "value",
        "facets[respondent][]": respondent,
        "facets[type][]": "D",
        "start": start,
        "end": end,
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "length": 5000,
    }

    logger.info("Fetching EIA demand data: %s, %s to %s", respondent, start, end)

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()
    rows = data["response"]["data"]

    if not rows:
        logger.warning("API returned 0 rows for the given parameters.")
        return pd.DataFrame(columns=["datetime", "load_mw", "respondent"])

    df = pd.DataFrame(rows)

    df = df.rename(columns={
        "period": "datetime",
        "value": "load_mw",
        "respondent": "respondent",
    })

    df = df[["datetime", "load_mw", "respondent"]].copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["load_mw"] = pd.to_numeric(df["load_mw"], errors="coerce")

    logger.info("Fetched %d rows from EIA API.", len(df))

    return df


# ---------------------------------------------------------------------------
# Open-Meteo — Weather data (historical + forecast)
# ---------------------------------------------------------------------------

# Weather variables we fetch from Open-Meteo
WEATHER_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "shortwave_radiation",       # solar irradiance (W/m²)
    "direct_normal_irradiance",  # DNI for solar energy
    "cloud_cover",
]


def fetch_weather_history(
    start_date: str,
    end_date: str,
    latitude: float = DEFAULT_LATITUDE,
    longitude: float = DEFAULT_LONGITUDE,
) -> pd.DataFrame:
    """Fetch historical hourly weather from Open-Meteo.

    Parameters
    ----------
    start_date : str
        Start date in 'YYYY-MM-DD' format.
    end_date : str
        End date in 'YYYY-MM-DD' format.
    latitude : float, optional
        Weather station latitude. Default is Boston, MA.
    longitude : float, optional
        Weather station longitude. Default is Boston, MA.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: 'datetime', 'temperature_f',
        'humidity_pct', 'wind_speed_mph', 'solar_radiation_wm2',
        'dni_wm2', 'cloud_cover_pct'.
    """
    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(WEATHER_VARIABLES),
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "start_date": start_date,
        "end_date": end_date,
        "timezone": "America/New_York",
    }

    logger.info("Fetching historical weather: %s to %s", start_date, end_date)

    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()

    data = response.json()
    hourly = data["hourly"]

    df = pd.DataFrame({
        "datetime": pd.to_datetime(hourly["time"]),
        "temperature_f": hourly["temperature_2m"],
        "humidity_pct": hourly["relative_humidity_2m"],
        "wind_speed_mph": hourly["wind_speed_10m"],
        "solar_radiation_wm2": hourly["shortwave_radiation"],
        "dni_wm2": hourly["direct_normal_irradiance"],
        "cloud_cover_pct": hourly["cloud_cover"],
    })

    logger.info("Fetched %d weather rows with %d features.", len(df), len(df.columns) - 1)

    return df


def fetch_weather_forecast(
    forecast_days: int = 7,
    latitude: float = DEFAULT_LATITUDE,
    longitude: float = DEFAULT_LONGITUDE,
) -> pd.DataFrame:
    """Fetch hourly weather forecast from Open-Meteo.

    Parameters
    ----------
    forecast_days : int, optional
        Number of days to forecast (1-16). Default is 7.
    latitude : float, optional
        Weather station latitude. Default is Boston, MA.
    longitude : float, optional
        Weather station longitude. Default is Boston, MA.

    Returns
    -------
    pd.DataFrame
        DataFrame with same columns as fetch_weather_history.
    """
    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(WEATHER_VARIABLES),
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "timezone": "America/New_York",
        "forecast_days": forecast_days,
    }

    logger.info("Fetching weather forecast: %d days ahead", forecast_days)

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()
    hourly = data["hourly"]

    df = pd.DataFrame({
        "datetime": pd.to_datetime(hourly["time"]),
        "temperature_f": hourly["temperature_2m"],
        "humidity_pct": hourly["relative_humidity_2m"],
        "wind_speed_mph": hourly["wind_speed_10m"],
        "solar_radiation_wm2": hourly["shortwave_radiation"],
        "dni_wm2": hourly["direct_normal_irradiance"],
        "cloud_cover_pct": hourly["cloud_cover"],
    })

    logger.info("Fetched %d forecast rows.", len(df))

    return df


# ---------------------------------------------------------------------------
# Merge load + weather into a single DataFrame
# ---------------------------------------------------------------------------

def merge_load_and_weather(
    load_df: pd.DataFrame,
    weather_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge load and weather DataFrames on datetime.

    Both DataFrames must have a 'datetime' column. The merge uses
    an inner join, so only hours present in BOTH datasets are kept.

    Parameters
    ----------
    load_df : pd.DataFrame
        Must contain 'datetime' and 'load_mw' columns.
    weather_df : pd.DataFrame
        Must contain 'datetime' and 'temperature_f' columns.

    Returns
    -------
    pd.DataFrame
        Merged DataFrame with columns:
        'datetime', 'load_mw', 'temperature_f' (and any others).
    """
    # Ensure both are rounded to the hour for clean matching
    load_df = load_df.copy()
    weather_df = weather_df.copy()
    load_df["datetime"] = load_df["datetime"].dt.floor("h")
    weather_df["datetime"] = weather_df["datetime"].dt.floor("h")

    merged = pd.merge(load_df, weather_df, on="datetime", how="inner")

    logger.info(
        "Merged load (%d rows) + weather (%d rows) → %d rows.",
        len(load_df),
        len(weather_df),
        len(merged),
    )

    return merged
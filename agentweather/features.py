"""Hourly alignment, imputation, feature engineering, and target creation."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


METRIC_COLUMNS = [
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "precipitation_probability_pct",
    "humidity_pct",
    "uv_index",
    "wind_speed_mps",
    "wind_direction_deg",
]


def align_hourly(weather: pd.DataFrame, air_quality: pd.DataFrame) -> pd.DataFrame:
    """Outer-join source frames onto a continuous UTC hourly timeline."""

    weather = weather.copy()
    air_quality = air_quality.copy()
    for frame, label in ((weather, "weather"), (air_quality, "air quality")):
        if "timestamp_utc" not in frame:
            raise ValueError(f"{label} frame is missing timestamp_utc")
        frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
        frame.drop_duplicates("timestamp_utc", keep="last", inplace=True)
        frame.set_index("timestamp_utc", inplace=True)

    combined = weather.join(air_quality, how="outer").sort_index()
    if combined.empty:
        raise ValueError("No historical observations were returned")

    timeline = pd.date_range(combined.index.min(), combined.index.max(), freq="h", tz="UTC")
    combined = combined.reindex(timeline)
    combined.index.name = "timestamp_utc"
    return combined.reset_index()


def impute_hourly(frame: pd.DataFrame, interpolation_limit: int = 6) -> pd.DataFrame:
    """Fill gaps using past-only carry-forward and expanding medians; retain flags."""

    result = frame.copy()
    result["timestamp_utc"] = pd.to_datetime(result["timestamp_utc"], utc=True)
    numeric_columns = [
        column
        for column in result.columns
        if column != "timestamp_utc" and pd.api.types.is_numeric_dtype(result[column])
    ]

    hour = result["timestamp_utc"].dt.hour
    for column in numeric_columns:
        result[f"{column}_was_missing"] = result[column].isna().astype("int8")
        # Only information already available at the row's timestamp is allowed.
        values = result[column].astype(float).ffill(limit=interpolation_limit)
        hourly_median = values.groupby(hour).transform(lambda s: s.expanding().median())
        values = values.fillna(hourly_median)
        values = values.fillna(values.expanding().median())
        result[column] = values

    if result[METRIC_COLUMNS].isna().any().any():
        missing = result[METRIC_COLUMNS].columns[result[METRIC_COLUMNS].isna().any()].tolist()
        raise ValueError(f"Unable to impute required metrics: {missing}")

    return result


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create time, lag, rolling, rate-of-change, and circular wind features."""

    result = frame.copy().sort_values("timestamp_utc").reset_index(drop=True)
    timestamps = pd.to_datetime(result["timestamp_utc"], utc=True)
    result["hour"] = timestamps.dt.hour.astype("int8")
    result["day_of_week"] = timestamps.dt.dayofweek.astype("int8")
    result["month"] = timestamps.dt.month.astype("int8")
    result["day_of_year"] = timestamps.dt.dayofyear.astype("int16")

    result["hour_sin"] = np.sin(2 * math.pi * result["hour"] / 24)
    result["hour_cos"] = np.cos(2 * math.pi * result["hour"] / 24)
    result["day_of_year_sin"] = np.sin(2 * math.pi * result["day_of_year"] / 365.25)
    result["day_of_year_cos"] = np.cos(2 * math.pi * result["day_of_year"] / 365.25)
    wind_radians = np.deg2rad(result["wind_direction_deg"])
    result["wind_direction_sin"] = np.sin(wind_radians)
    result["wind_direction_cos"] = np.cos(wind_radians)
    result["rain_occurrence"] = (result["precipitation_mm"] > 0).astype("int8")

    for column in METRIC_COLUMNS:
        for lag in (1, 3, 6, 24):
            result[f"{column}_lag_{lag}h"] = result[column].shift(lag)
        for window in (3, 6, 24):
            if column == "wind_direction_deg":
                angle = np.deg2rad(result[column])
                result[f"{column}_rolling_mean_{window}h"] = np.rad2deg(np.arctan2(
                    np.sin(angle).rolling(window, min_periods=1).mean(),
                    np.cos(angle).rolling(window, min_periods=1).mean(),
                )) % 360
            else:
                result[f"{column}_rolling_mean_{window}h"] = result[column].rolling(
                    window=window, min_periods=1,
                ).mean()
        result[f"{column}_change_1h"] = result[column].diff(1)
        result[f"{column}_change_24h"] = result[column].diff(24)
        if column == "wind_direction_deg":
            for lag in (1, 24):
                result[f"{column}_change_{lag}h"] = (result[f"{column}_change_{lag}h"] + 180) % 360 - 180
        result[f"target_{column}_t_plus_24h"] = result[column].shift(-24)

    return result


def split_training_and_forecast(
    featured: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return rows with complete 24-hour targets and the newest 24 forecast rows."""

    target_columns = [f"target_{column}_t_plus_24h" for column in METRIC_COLUMNS]
    lag_columns = [f"{column}_lag_24h" for column in METRIC_COLUMNS]
    training = featured.dropna(subset=target_columns + lag_columns).reset_index(drop=True)
    forecast_input = featured.tail(24).drop(columns=target_columns).reset_index(drop=True)
    return training, forecast_input


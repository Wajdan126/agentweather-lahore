"""Historical data backfill using Open-Meteo archives for Lahore."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from .config import Settings
from .features import (
    align_hourly,
    engineer_features,
    impute_hourly,
    split_training_and_forecast,
)
from .ingestion import IngestionError, _get_json


WEATHER_ARCHIVE_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
AIR_QUALITY_ARCHIVE_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER_VARIABLES = {
    "temperature_2m": "temperature_c",
    "relative_humidity_2m": "humidity_pct",
    "precipitation": "precipitation_mm",
    "precipitation_probability": "precipitation_probability_pct",
    "uv_index": "uv_index",
    "wind_speed_10m": "wind_speed_mps",
    "wind_direction_10m": "wind_direction_deg",
}

AIR_QUALITY_VARIABLES = {
    "us_aqi": "aqi",
    "pm2_5": "pm25_ug_m3",
    "pm10": "pm10_ug_m3",
    "ozone": "ozone_ug_m3",
    "nitrogen_dioxide": "nitrogen_dioxide_ug_m3",
    "sulphur_dioxide": "sulphur_dioxide_ug_m3",
    "carbon_monoxide": "carbon_monoxide_ug_m3",
}


@dataclass(frozen=True)
class BackfillArtifacts:
    raw_path: Path
    featured_path: Path
    training_path: Path
    forecast_path: Path
    metadata_path: Path
    raw_rows: int
    training_rows: int
    forecast_rows: int


def default_date_range(days: int = 90) -> tuple[date, date]:
    end = date.today() - timedelta(days=1)
    start = end - timedelta(days=days - 1)
    return start, end


def _hourly_frame(payload: dict[str, Any], mapping: dict[str, str]) -> pd.DataFrame:
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        reason = payload.get("reason", "hourly data missing")
        raise IngestionError(f"Historical API response is invalid: {reason}")

    expected_length = len(hourly["time"])
    data: dict[str, Any] = {"timestamp_utc": hourly["time"]}
    for source_name, destination_name in mapping.items():
        values = hourly.get(source_name)
        if values is None or len(values) != expected_length:
            raise IngestionError(f"Historical API is missing {source_name}")
        data[destination_name] = values
    return pd.DataFrame(data)


def fetch_historical_weather(
    settings: Settings,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    try:
        payload = _get_json(
            WEATHER_ARCHIVE_URL,
            {
                "latitude": settings.latitude,
                "longitude": settings.longitude,
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "hourly": ",".join(WEATHER_VARIABLES),
                "timezone": "UTC",
                "wind_speed_unit": "ms",
            },
            timeout=60,
        )
    except IngestionError as exc:
        raise IngestionError(f"Historical weather request failed: {exc}") from exc
    return _hourly_frame(payload, WEATHER_VARIABLES)


def fetch_historical_air_quality(
    settings: Settings,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    try:
        payload = _get_json(
            AIR_QUALITY_ARCHIVE_URL,
            {
                "latitude": settings.latitude,
                "longitude": settings.longitude,
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "hourly": ",".join(AIR_QUALITY_VARIABLES),
                "timezone": "UTC",
                "domains": "cams_global",
            },
            timeout=60,
        )
    except IngestionError as exc:
        raise IngestionError(f"Historical air-quality request failed: {exc}") from exc
    return _hourly_frame(payload, AIR_QUALITY_VARIABLES)


def run_backfill(
    settings: Settings,
    start_date: date,
    end_date: date,
    output_dir: str | Path = "data",
    history_frame: pd.DataFrame | None = None,
) -> BackfillArtifacts:
    if start_date > end_date:
        raise ValueError("start_date must be on or before end_date")

    output_root = Path(output_dir)
    raw_dir = output_root / "raw"
    processed_dir = output_root / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Reuse only a complete persisted prefix. A missing/gapped cache performs
    # the normal full bootstrap instead of silently shortening training history.
    fetch_start=max(start_date,end_date-timedelta(days=2))
    columns=[*WEATHER_VARIABLES.values(),*AIR_QUALITY_VARIABLES.values()]
    prefix=pd.DataFrame()
    if history_frame is not None and {'timestamp_utc',*columns}.issubset(history_frame):
        cached=history_frame.copy()
        cached['timestamp_utc']=pd.to_datetime(cached.timestamp_utc,utc=True).astype('datetime64[ns, UTC]')
        begin=pd.Timestamp(start_date,tz='UTC'); boundary=pd.Timestamp(fetch_start,tz='UTC')
        cached=cached.loc[cached.timestamp_utc.between(begin,boundary,inclusive='left')]
        cached=cached.sort_values('timestamp_utc').drop_duplicates('timestamp_utc',keep='last')
        expected=pd.date_range(begin,boundary,freq='h',inclusive='left')
        if not expected.empty and pd.DatetimeIndex(cached.timestamp_utc).equals(expected):
            prefix=cached
    if prefix.empty:
        fetch_start=start_date
    weather = fetch_historical_weather(settings, fetch_start, end_date)
    air_quality = fetch_historical_air_quality(settings, fetch_start, end_date)
    aligned = align_hourly(weather, air_quality)
    if not prefix.empty:
        aligned=pd.concat([prefix[['timestamp_utc',*columns]],aligned],ignore_index=True)
    imputed = impute_hourly(aligned)
    if not prefix.empty:
        # Cached values were already causally imputed; retain their original
        # missingness evidence rather than relabelling them as observations.
        flags=[c for c in prefix if c.endswith('_was_missing')]
        saved=prefix.set_index('timestamp_utc')
        for flag in flags:
            if flag in imputed:
                imputed.loc[:len(prefix)-1,flag]=saved[flag].to_numpy(dtype='int8')
    featured = engineer_features(imputed)
    training, forecast_input = split_training_and_forecast(featured)

    date_tag = f"{start_date.isoformat()}_{end_date.isoformat()}"
    raw_path = raw_dir / f"lahore_hourly_{date_tag}.csv"
    featured_path = processed_dir / f"lahore_features_{date_tag}.csv"
    training_path = processed_dir / "training.csv"
    forecast_path = processed_dir / "forecast_input.csv"
    metadata_path = processed_dir / "backfill_metadata.json"

    imputed.to_csv(raw_path, index=False)
    featured.to_csv(featured_path, index=False)
    training.to_csv(training_path, index=False)
    forecast_input.to_csv(forecast_path, index=False)

    metadata = {
        "city": settings.city_name,
        "latitude": settings.latitude,
        "longitude": settings.longitude,
        "timezone": settings.timezone,
        "period": {"start": start_date.isoformat(), "end": end_date.isoformat()},
        "frequency": "hourly",
        "historical_refresh": {"fetched_start":fetch_start.isoformat(),"cached_prefix_rows":len(prefix),
            "cache_source":"Hopsworks persisted observations" if not prefix.empty else "full bootstrap"},
        "live_sources": ["OpenWeather", "AQICN station A541198"],
        "historical_sources": [
            "Open-Meteo Historical Forecast API",
            "Open-Meteo Air Quality API (CAMS Global)",
        ],
        "historical_source_reason": (
            "The configured AQICN feed supplies current readings, not the hourly station "
            "history needed here. Open-Meteo/CAMS model estimates supply the initial backfill."
        ),
        "imputation": (
            "Past-only forward fill for gaps up to 6 hours, then expanding hour-of-day median, "
            "then expanding overall median. Missingness flags are retained."
        ),
        "target_definition": "Each target is the observed metric 24 hours ahead.",
        "rows": {
            "raw": len(imputed),
            "featured": len(featured),
            "training": len(training),
            "forecast_input": len(forecast_input),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return BackfillArtifacts(
        raw_path=raw_path,
        featured_path=featured_path,
        training_path=training_path,
        forecast_path=forecast_path,
        metadata_path=metadata_path,
        raw_rows=len(imputed),
        training_rows=len(training),
        forecast_rows=len(forecast_input),
    )


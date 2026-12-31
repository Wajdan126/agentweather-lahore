"""Current weather and air-quality ingestion for the first project milestone."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .config import Settings


OPENWEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"
AQICN_URL_TEMPLATE = "https://api.waqi.info/feed/{station_id}/"


class IngestionError(RuntimeError):
    """Raised when a source cannot provide a valid observation."""


def _get_json(url: str, params: dict[str, Any], timeout: int = 20) -> dict[str, Any]:
    request_url = f"{url}?{urlencode(params)}"
    request = Request(request_url, headers={"User-Agent": "AgentWeather/0.1"})
    for attempt in range(3):
        delay=2**(attempt+1)
        try:
            with urlopen(request, timeout=timeout) as response:
                payload=json.loads(response.read().decode("utf-8"))
                if not isinstance(payload,dict):
                    raise IngestionError('API returned a non-object JSON response.')
                return payload
        except HTTPError as exc:
            if attempt==2 or exc.code not in (408,429,500,502,503,504):
                raise IngestionError(f"API request failed with HTTP {exc.code}.") from exc
            try:
                delay=max(delay,min(30,float(exc.headers.get('Retry-After',delay))))
            except (AttributeError,ValueError,TypeError):
                pass
        except URLError as exc:
            if attempt==2:
                raise IngestionError(f"API request failed: {exc.reason}") from exc
        except OSError as exc:
            if attempt==2:
                raise IngestionError(f"API connection failed: {type(exc).__name__}") from exc
        except json.JSONDecodeError as exc:
            raise IngestionError("API returned invalid JSON.") from exc
        time.sleep(delay)


def _iso_utc(unix_seconds: int | float) -> str:
    return datetime.fromtimestamp(unix_seconds, tz=timezone.utc).isoformat()


def fetch_openweather(settings: Settings) -> dict[str, Any]:
    try:
        payload = _get_json(
            OPENWEATHER_URL,
            {
                "lat": settings.latitude,
                "lon": settings.longitude,
                "appid": settings.openweather_api_key,
                "units": "metric",
            },
        )
    except IngestionError as exc:
        raise IngestionError(f"OpenWeather request failed: {exc}") from exc

    try:
        return {
            "source": "openweather",
            "source_timestamp_utc": _iso_utc(payload["dt"]),
            "temperature_c": float(payload["main"]["temp"]),
            "humidity_pct": float(payload["main"]["humidity"]),
            "wind_speed_mps": float(payload["wind"]["speed"]),
            "wind_direction_deg": float(payload["wind"].get("deg", 0.0)),
            "precipitation_mm_1h": float(
                payload.get("rain", {}).get("1h", payload.get("snow", {}).get("1h", 0.0))
            ),
            "weather_description": payload["weather"][0]["description"],
        }
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise IngestionError("OpenWeather response is missing required fields.") from exc


def fetch_aqicn(settings: Settings) -> dict[str, Any]:
    url = AQICN_URL_TEMPLATE.format(
        station_id=settings.aqicn_station_id,
    )
    try:
        payload = _get_json(url, {"token": settings.aqicn_api_token})
    except IngestionError as exc:
        raise IngestionError(f"AQICN request failed: {exc}") from exc
    if payload.get("status") != "ok":
        raise IngestionError(f"AQICN returned status: {payload.get('status', 'unknown')}")

    data=None
    try:
        data = payload["data"]
        iaqi = data.get("iaqi", {})

        def pollutant(name: str) -> float | None:
            value = iaqi.get(name, {}).get("v")
            return None if value is None else float(value)

        return {
            "source": "aqicn",
            "source_timestamp_local": data["time"]["iso"],
            "aqi": float(data["aqi"]),
            "pm25": pollutant("pm25"),
            "pm10": pollutant("pm10"),
            "o3": pollutant("o3"),
            "no2": pollutant("no2"),
            "so2": pollutant("so2"),
            "co": pollutant("co"),
            "station_name": data.get("city", {}).get("name"),
        }
    except (KeyError, TypeError, ValueError) as exc:
        data_fields = sorted(data.keys()) if isinstance(data, dict) else []
        aqi_value = data.get("aqi") if isinstance(data, dict) else None
        raise IngestionError(
            "AQICN response is missing required fields "
            f"(available fields: {data_fields}, aqi: {aqi_value!r})."
        ) from exc


def collect_current_record(
    settings: Settings,
    collected_at: datetime | None = None,
) -> dict[str, Any]:
    """Fetch both sources and combine them into one UTC hourly record."""

    collection_time = collected_at or datetime.now(timezone.utc)
    collection_time = collection_time.astimezone(timezone.utc)
    ingestion_hour = collection_time.replace(minute=0, second=0, microsecond=0)

    weather = fetch_openweather(settings)
    air_quality = fetch_aqicn(settings)
    return {
        "city": settings.city_name,
        "latitude": settings.latitude,
        "longitude": settings.longitude,
        "timezone": settings.timezone,
        "ingestion_hour_utc": ingestion_hour.isoformat(),
        "collected_at_utc": collection_time.isoformat(),
        "weather": weather,
        "air_quality": air_quality,
    }


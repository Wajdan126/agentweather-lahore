"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PLACEHOLDER_PREFIXES = ("replace_", "your_")


def load_dotenv(path: str | Path = ".env") -> None:
    """Load simple KEY=VALUE entries without overwriting existing variables."""

    env_path = Path(path)
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value or value.lower().startswith(PLACEHOLDER_PREFIXES):
        raise ValueError(
            f"{name} is missing. Copy .env.example to .env and add the real value."
        )
    return value


@dataclass(frozen=True)
class Settings:
    city_name: str
    latitude: float
    longitude: float
    timezone: str
    aqicn_station_id: str
    openweather_api_key: str
    aqicn_api_token: str

    @classmethod
    def from_env(cls, env_path: str | Path = ".env") -> "Settings":
        load_dotenv(env_path)
        return cls(
            city_name=os.getenv("CITY_NAME", "Lahore"),
            latitude=float(os.getenv("LATITUDE", "31.5204")),
            longitude=float(os.getenv("LONGITUDE", "74.3587")),
            timezone=os.getenv("TIMEZONE", "Asia/Karachi"),
            aqicn_station_id=os.getenv("AQICN_STATION_ID", "A541198"),
            openweather_api_key=_required("OPENWEATHER_API_KEY"),
            aqicn_api_token=_required("AQICN_API_TOKEN"),
        )


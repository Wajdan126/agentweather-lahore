"""Hopsworks Feature Store integration for AgentWeather."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .config import load_dotenv


@dataclass(frozen=True)
class HopsworksConfig:
    project: str
    api_key: str = field(repr=False)
    host: str | None = None

    @classmethod
    def from_env(cls, env_path: str | Path = ".env") -> "HopsworksConfig":
        load_dotenv(env_path)
        project = os.getenv("HOPSWORKS_PROJECT", "").strip()
        api_key = os.getenv("HOPSWORKS_API_KEY", "").strip()
        host = os.getenv("HOPSWORKS_HOST", "").strip() or None
        if not project:
            raise ValueError("HOPSWORKS_PROJECT is missing from .env")
        if not api_key:
            raise ValueError("HOPSWORKS_API_KEY is missing from .env")
        return cls(project=project, api_key=api_key, host=host)


@dataclass(frozen=True)
class FeatureGroupUpload:
    name: str
    version: int
    description: str
    frame: pd.DataFrame
    online_enabled: bool


@dataclass(frozen=True)
class UploadSummary:
    project: str
    groups: dict[str, int]
    manifest_path: Path


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required Step 2 output is missing: {path}")
    frame = pd.read_csv(path)
    if "timestamp_utc" not in frame:
        raise ValueError(f"{path.name} does not contain timestamp_utc")
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
    city = pd.DataFrame({"city": ["Lahore"] * len(frame)})
    return pd.concat([city, frame], axis=1).copy()


def prepare_feature_groups(data_dir: str | Path = "data") -> list[FeatureGroupUpload]:
    """Load and validate Step 2 outputs for three Feature Store groups."""

    root = Path(data_dir)
    raw_files = sorted((root / "raw").glob("lahore_hourly_*.csv"))
    feature_files = sorted((root / "processed").glob("lahore_features_*.csv"))
    if not raw_files or not feature_files:
        raise FileNotFoundError("Run scripts/backfill_features.py before the Hopsworks upload")

    observations = _read_csv(raw_files[-1])
    featured = _read_csv(feature_files[-1])
    training = _read_csv(root / "processed" / "training.csv")
    target_columns = [column for column in featured.columns if column.startswith("target_")]
    engineered = featured.drop(columns=target_columns).dropna().reset_index(drop=True)

    for name, frame in (
        ("observations", observations),
        ("engineered features", engineered),
        ("training features", training),
    ):
        if frame.empty:
            raise ValueError(f"{name} frame is empty")
        if frame[["city", "timestamp_utc"]].duplicated().any():
            raise ValueError(f"{name} contains duplicate city/timestamp rows")
        if frame.isna().any().any():
            missing = frame.columns[frame.isna().any()].tolist()
            raise ValueError(f"{name} contains missing values in {missing}")

    return [
        FeatureGroupUpload(
            name="lahore_observations",
            version=1,
            description="Aligned and imputed hourly Lahore weather and air-quality observations.",
            frame=observations,
            online_enabled=True,
        ),
        FeatureGroupUpload(
            name="lahore_engineered_features",
            version=1,
            description="Hourly Lahore time, lag, rolling, change, and missingness features.",
            frame=engineered,
            online_enabled=True,
        ),
        FeatureGroupUpload(
            name="lahore_training_features",
            version=1,
            description="Model-ready Lahore features with 24-hour-ahead labels.",
            frame=training,
            online_enabled=False,
        ),
    ]


def write_manifest(
    uploads: list[FeatureGroupUpload],
    output_path: str | Path = "data/processed/hopsworks_manifest.json",
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "feature_groups": [
            {
                "name": upload.name,
                "version": upload.version,
                "description": upload.description,
                "rows": len(upload.frame),
                "features": len(upload.frame.columns),
                "primary_key": ["city"],
                "event_time": "timestamp_utc",
                "online_enabled": upload.online_enabled,
            }
            for upload in uploads
        ]
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def upload_to_hopsworks(
    config: HopsworksConfig,
    data_dir: str | Path = "data",
    hopsworks_module: Any | None = None,
) -> UploadSummary:
    """Create/upsert feature groups and upload Step 2 data to Hopsworks."""

    uploads = prepare_feature_groups(data_dir)
    manifest_path = write_manifest(uploads, Path(data_dir) / "processed" / "hopsworks_manifest.json")

    if hopsworks_module is None:
        try:
            import hopsworks as hopsworks_module
        except ImportError as exc:
            raise RuntimeError(
                "Hopsworks SDK is not installed. Run: pip install 'hopsworks[python]'"
            ) from exc

    login_kwargs: dict[str, Any] = {
        "project": config.project,
        "api_key_value": config.api_key,
        "engine": "python",
    }
    if config.host:
        login_kwargs["host"] = config.host

    project = hopsworks_module.login(**login_kwargs)
    feature_store = project.get_feature_store()
    row_counts: dict[str, int] = {}

    for upload in uploads:
        feature_group = feature_store.get_or_create_feature_group(
            name=upload.name,
            version=upload.version,
            description=upload.description,
            primary_key=["city"],
            event_time="timestamp_utc",
            online_enabled=upload.online_enabled,
            # Hudi is supported by the Python engine without requiring the
            # optional local Delta Lake wheel.
            time_travel_format="HUDI",
            statistics_config=True,
        )
        feature_group.insert(upload.frame, operation="upsert")
        row_counts[upload.name] = len(upload.frame)

    return UploadSummary(
        project=config.project,
        groups=row_counts,
        manifest_path=manifest_path,
    )


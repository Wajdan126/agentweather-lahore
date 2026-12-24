"""Hopsworks Model Registry integration for the AgentWeather champion bundle."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentweather.hopsworks_store import HopsworksConfig


@dataclass(frozen=True)
class RegistryBundle:
    path: Path
    manifest: dict[str, Any]
    files: tuple[str, ...]
    metrics: dict[str, float]


@dataclass(frozen=True)
class RegistrySummary:
    project: str
    model_name: str
    version: int | None
    artifact_count: int


def _ensure_models_dataset(project: Any) -> None:
    """Create Hopsworks' model-artifact dataset when it is missing.

    Serverless projects can be created without the ``Models`` dataset. The
    model registry client expects that dataset to exist before
    ``get_model_registry`` is called, so create it explicitly when needed.
    """

    try:
        dataset_api = project.get_dataset_api()
    except AttributeError:
        # Keep lightweight test doubles and older client shims compatible.
        return
    if not dataset_api.path_exists("Models"):
        dataset_api.mkdir("Models")


def validate_registry_bundle(
    bundle_dir: str | Path = "artifacts/production/agentweather_champions",
) -> RegistryBundle:
    """Validate the champion artifact directory before any network operation."""

    path = Path(bundle_dir)
    manifest_path = path / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Champion manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    required = {
        "feature_scaler.joblib",
        "ridge_multioutput.joblib",
        "best_models_by_metric.csv",
        "model_metrics.csv",
        "manifest.json",
        "summary.json",
    }
    required.update(
        details["artifact"] for details in manifest.get("sarimax", {}).values()
    )
    missing = sorted(name for name in required if not (path / name).is_file())
    if missing:
        raise FileNotFoundError(f"Champion bundle is missing artifacts: {missing}")

    metrics = {
        f"rmse_{row['metric']}": float(row["rmse"])
        for row in manifest["validation_metrics"]
    }
    files = tuple(sorted(item.name for item in path.iterdir() if item.is_file()))
    return RegistryBundle(path=path, manifest=manifest, files=files, metrics=metrics)


def register_champion_bundle(
    config: HopsworksConfig,
    bundle_dir: str | Path = "artifacts/production/agentweather_champions",
    hopsworks_module: Any | None = None,
) -> RegistrySummary:
    """Upload the validated champion bundle to Hopsworks Model Registry."""

    bundle = validate_registry_bundle(bundle_dir)
    if hopsworks_module is None:
        import hopsworks as hopsworks_module

    login_kwargs: dict[str, Any] = {
        "project": config.project,
        "api_key_value": config.api_key,
        "engine": "python",
    }
    if config.host:
        login_kwargs["host"] = config.host

    project = hopsworks_module.login(**login_kwargs)
    _ensure_models_dataset(project)
    registry = project.get_model_registry()
    model = registry.python.create_model(
        name="agentweather_champions",
        metrics=bundle.metrics,
        description=(
            "Lahore 24-hour forecast champion bundle: seasonal-naive, Ridge, "
            "and SARIMAX models selected by chronological validation RMSE."
        ),
    )
    registered = model.save(str(bundle.path), keep_original_files=True)
    return RegistrySummary(
        project=config.project,
        model_name=getattr(registered, "name", "agentweather_champions"),
        version=getattr(registered, "version", None),
        artifact_count=len(bundle.files),
    )


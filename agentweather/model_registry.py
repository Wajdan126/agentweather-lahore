"""Hopsworks Model Registry integration for the AgentWeather champion bundle."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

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
    promoted: bool = True
    validation_rmse: float | None = None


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
    if manifest.get('schema_version',1)>=2:
        required.update({'random_forest.joblib','lstm.keras','target_scaler.joblib','training_reference.csv'})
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
    candidate_rmse = _mean_rmse(bundle.metrics)
    existing = _latest_registered_model(registry)
    if existing is not None:
        existing_metrics = _model_metrics(existing)
        existing_rmse = _mean_rmse(existing_metrics)
        gate = bundle.manifest.get('promotion_gate')
        eligible = gate.get('eligible',False) if gate else (candidate_rmse is not None and existing_rmse is not None and candidate_rmse<existing_rmse)
        if not eligible:
            return RegistrySummary(
                project=config.project,
                model_name=getattr(existing, "name", "agentweather_champions"),
                version=getattr(existing, "version", None),
                artifact_count=0,
                promoted=False,
                validation_rmse=candidate_rmse,
            )
    model = registry.python.create_model(
        name="agentweather_champions",
        metrics=bundle.metrics,
        description=(
            "Lahore 24-hour bundle: persistence, Ridge, Random Forest, SARIMAX and LSTM "
            "evaluated with purged chronological windows; promotion uses a matched incumbent comparison."
        ),
    )
    registered = model.save(str(bundle.path), keep_original_files=True)
    return RegistrySummary(
        project=config.project,
        model_name=getattr(registered, "name", "agentweather_champions"),
        version=getattr(registered, "version", None),
        artifact_count=len(bundle.files),
        promoted=True,
        validation_rmse=candidate_rmse,
    )


def _mean_rmse(metrics: Mapping[str, Any]) -> float | None:
    values = [
        float(value)
        for key, value in metrics.items()
        if str(key).startswith("rmse_") and value is not None
    ]
    return sum(values) / len(values) if values else None


def _model_metrics(model: Any) -> dict[str, Any]:
    metrics = getattr(model, "metrics", None)
    if metrics is None and hasattr(model, "get_metrics"):
        metrics = model.get_metrics()
    return dict(metrics) if isinstance(metrics, Mapping) else {}


def _latest_registered_model(registry: Any) -> Any | None:
    if hasattr(registry, 'get_models'):
        models = registry.get_models('agentweather_champions')
        return max(models, key=lambda model: model.version) if models else None
    getter = getattr(registry, "get_model", None)
    if getter is None:
        return None
    try:
        return getter("agentweather_champions")
    except Exception as exc:
        message = str(exc).lower()
        if "not found" in message or "does not exist" in message or "no model" in message:
            return None
        raise


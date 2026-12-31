"""Prepare and upload AgentWeather audit logs as Hopsworks Feature Groups."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .hopsworks_store import HopsworksConfig, disable_background_statistics, disable_hudi_metadata_index, HUDI_WRITE_OPTIONS


LOG_SPECS = {
    "forecast_ledger": {
        "file": "forecast_ledger.jsonl",
        "group": "lahore_forecast_ledger",
        "columns": ["timestamp_utc", "issued_at_utc", "metric", "forecast", "state_snapshot",
                    "run_id", "recorded_at_utc", "lead_hours", "model_bundle_id", "model_version",
                    "model_family", "validation_rmse"],
    },
    "agent_calls": {
        "file": "agent_calls.jsonl",
        "group": "lahore_agent_calls",
        "columns": ["timestamp_utc", "agent", "status", "latency_ms", "prompt", "response", "error", "provider", "model", "llm_status"],
    },
    "alerts": {
        "file": "alerts.json",
        "group": "lahore_alerts",
        "columns": ["timestamp_utc", "metric", "severity", "threshold", "value", "audiences", "message", "advice_general_public", "advice_sensitive_groups", "advice_outdoor_workers"],
    },
    "drift_log": {
        "file": "drift_log.jsonl",
        "group": "lahore_drift_log",
        "columns": ["timestamp_utc", "metric", "drift_type", "score", "threshold", "action_taken"],
    },
    "failure_log": {
        "file": "failure_log.jsonl",
        "group": "lahore_failure_log",
        "columns": [
            "timestamp_utc",
            "agent",
            "provider",
            "model",
            "status",
            "latency_ms",
            "prompt",
            "error",
        ],
    },
}

NUMERIC_LOG_COLUMNS = {"forecast", "latency_ms", "threshold", "value", "score", "lead_hours", "validation_rmse"}
ONLINE_STRING_LIMIT = 100


@dataclass(frozen=True)
class LogGroupUpload:
    name: str
    frame: pd.DataFrame
    description: str


@dataclass(frozen=True)
class LogUploadSummary:
    project: str
    groups: dict[str, int]
    manifest_path: Path


def _event_id(kind: str, row: dict[str, Any]) -> str:
    payload = json.dumps({"kind": kind, **row}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    if path.suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, list) else []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _serialize_optional(value: Any) -> str:
    """Convert optional structured log values to a stable Hopsworks string."""

    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, sort_keys=True)
    return str(value)


def prepare_log_groups(log_dir: str | Path = "artifacts/agent_logs") -> list[LogGroupUpload]:
    """Load local audit files and normalize them for Hopsworks ingestion."""
    root = Path(log_dir)
    groups: list[LogGroupUpload] = []
    descriptions = {
        "forecast_ledger": "Every Lahore model forecast issued by the Forecast Agent.",
        "agent_calls": "Status, latency, and failure details for every agent call.",
        "alerts": "Fixed-rule hazard alerts produced for Lahore audiences.",
        "drift_log": "Data and model drift events with thresholds and actions.",
        "failure_log": "Failed LLM and agent calls with errors and fallback actions.",
    }
    for kind, spec in LOG_SPECS.items():
        source = root / spec["file"]
        # Early pipeline failures may occur before some streams have any events.
        rows = _read_rows(source)
        normalized: list[dict[str, Any]] = []
        for row in rows:
            item = {column: row.get(column) for column in spec["columns"]}
            if item["timestamp_utc"] is None:
                raise ValueError(f"{kind} contains a row without timestamp_utc")
            # Version 2 uses offline storage so full audit strings are retained.
            item["city"] = "Lahore"
            item["event_id"] = _event_id(kind, item)
            normalized.append(item)
        frame = pd.DataFrame(normalized, columns=[*spec["columns"], "city", "event_id"])
        frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
        for column in frame.columns:
            if column in {"timestamp_utc", *NUMERIC_LOG_COLUMNS}:
                continue
            frame[column] = frame[column].map(_serialize_optional).astype(str)
        for column in NUMERIC_LOG_COLUMNS.intersection(frame.columns):
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
        frame=frame.drop_duplicates(['city','event_id'],keep='last').reset_index(drop=True)
        groups.append(LogGroupUpload(spec["group"], frame, descriptions[kind]))
    return groups


def write_log_manifest(groups: list[LogGroupUpload], output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "feature_groups": [
            {
                "name": group.name,
                "version": 3 if group.name=='lahore_forecast_ledger' else 2,
                "storage_format": "HUDI",
                "rows": len(group.frame),
                "features": len(group.frame.columns),
                "primary_key": ["city", "event_id"],
                "event_time": "timestamp_utc",
                "online_enabled": False,
            }
            for group in groups
        ]
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def upload_agent_logs(
    config: HopsworksConfig,
    log_dir: str | Path = "artifacts/agent_logs",
    manifest_path: str | Path = "data/processed/agent_logs_manifest.json",
    hopsworks_module: Any | None = None,
    only_group: str | None = None,
) -> LogUploadSummary:
    """Create/upsert the five audit Feature Groups in Hopsworks."""
    groups = prepare_log_groups(log_dir)
    manifest = write_log_manifest(groups, manifest_path)
    if only_group:
        groups=[group for group in groups if group.name==only_group]
        if not groups:
            raise ValueError(f'Unknown audit group: {only_group}')
    if hopsworks_module is None:
        try:
            import hopsworks as hopsworks_module
        except ImportError as exc:
            raise RuntimeError("Install hopsworks before uploading agent logs") from exc
    kwargs: dict[str, Any] = {
        "project": config.project,
        "api_key_value": config.api_key,
        "engine": "python",
    }
    if config.host:
        kwargs["host"] = config.host
    project = hopsworks_module.login(**kwargs)
    feature_store = project.get_feature_store()
    counts: dict[str, int] = {}
    for group in groups:
        if group.frame.empty:
            # Do not ask Hopsworks to infer a schema from an empty frame. The
            # group is created automatically on the first recorded failure.
            counts[group.name] = 0
            continue
        feature_group = feature_store.get_or_create_feature_group(
            name=group.name,
            version=3 if group.name == 'lahore_forecast_ledger' else 2,
            description=group.description,
            primary_key=["city", "event_id"],
            event_time="timestamp_utc",
            online_enabled=False,
            # Hudi is supported by the Python engine without requiring the
            # optional local Delta Lake wheel.
            time_travel_format="HUDI",
            statistics_config=False,
        )
        if not group.frame.empty:
            disable_background_statistics(feature_group)
            disable_hudi_metadata_index(project,feature_group,config.project)
            feature_group.insert(group.frame, operation="upsert", wait=True,write_options=dict(HUDI_WRITE_OPTIONS))
        counts[group.name] = len(group.frame)
    return LogUploadSummary(config.project, counts, manifest)

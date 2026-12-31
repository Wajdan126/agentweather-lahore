from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd

from agentweather.hopsworks_store import HopsworksConfig
from agentweather.observability import prepare_log_groups, upload_agent_logs


def _logs(root):
    (root / "forecast_ledger.jsonl").write_text(
        json.dumps({"timestamp_utc": "2026-12-22T00:00:00Z", "issued_at_utc": "2026-12-21T00:00:00Z", "metric": "aqi", "forecast": 180}) + "\n",
        encoding="utf-8",
    )
    (root / "agent_calls.jsonl").write_text(
        json.dumps({
            "timestamp_utc": "2026-12-22T00:00:00Z",
            "agent": "forecast",
            "status": "success",
            "latency_ms": 1.2,
            "prompt": "p" * 120,
            "response": "r" * 120,
        }) + "\n",
        encoding="utf-8",
    )
    (root / "alerts.json").write_text(
        json.dumps([{"timestamp_utc": "2026-12-22T00:00:00Z", "metric": "aqi", "severity": "high", "threshold": 150, "value": 180}]),
        encoding="utf-8",
    )
    (root / "drift_log.jsonl").write_text(
        json.dumps({"timestamp_utc": "2026-12-22T00:00:00Z", "metric": "aqi", "drift_type": "data", "score": 3.2, "threshold": 3, "action_taken": "request_training"}) + "\n",
        encoding="utf-8",
    )
    (root / "failure_log.jsonl").write_text(
        json.dumps({
            "timestamp_utc": "2026-12-22T00:00:00Z",
            "agent": "weather_report",
            "provider": "groq",
            "model": "llama-3.1-8b-instant",
            "status": "failed",
            "latency_ms": 10.0,
            "prompt": "x" * 120,
            "error": "HTTPError: 403",
        }) + "\n",
        encoding="utf-8",
    )


def test_prepare_log_groups_normalizes_all_audit_streams(tmp_path):
    _logs(tmp_path)
    groups = prepare_log_groups(tmp_path)
    assert [group.name for group in groups] == [
        "lahore_forecast_ledger", "lahore_agent_calls", "lahore_alerts", "lahore_drift_log", "lahore_failure_log"
    ]
    assert all({"city", "event_id", "timestamp_utc"}.issubset(group.frame.columns) for group in groups)
    assert all(isinstance(group.frame["timestamp_utc"].dtype, pd.DatetimeTZDtype) for group in groups)
    agent_calls = groups[1].frame
    assert agent_calls["error"].iloc[0] == ""
    assert len(agent_calls["prompt"].iloc[0]) == 120
    assert len(agent_calls["response"].iloc[0]) == 120
    failure_log = groups[4].frame
    assert len(failure_log["prompt"].iloc[0]) == 120


def test_upload_agent_logs_upserts_four_feature_groups(tmp_path):
    _logs(tmp_path)
    calls = []

    class Group:
        def insert(self, frame, operation, wait=False, write_options=None):
            assert wait is True
            calls.append((len(frame), operation))

    class Store:
        def get_or_create_feature_group(self, **kwargs):
            calls.append(kwargs)
            return Group()

    class Project:
        def get_feature_store(self):
            return Store()

    class Hopsworks:
        @staticmethod
        def login(**kwargs):
            return Project()

    summary = upload_agent_logs(
        HopsworksConfig("agentweather", "secret"),
        tmp_path,
        tmp_path / "manifest.json",
        hopsworks_module=Hopsworks,
    )
    assert summary.groups == {
        "lahore_forecast_ledger": 1,
        "lahore_agent_calls": 1,
        "lahore_alerts": 1,
        "lahore_drift_log": 1,
        "lahore_failure_log": 1,
    }
    assert sum(item == (1, "upsert") for item in calls) == 5

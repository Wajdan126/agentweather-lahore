from __future__ import annotations

import json

import numpy as np
import pandas as pd

from agentweather.agents import METRICS, run_agent_graph


def _forecast(rows: int = 24) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "issued_at_utc": pd.Timestamp("2026-12-22T00:00:00Z"),
            "forecast_for_utc": pd.date_range("2026-12-22T01:00:00Z", periods=rows, freq="h"),
        }
    )
    for metric in METRICS:
        frame[metric] = 1.0
    frame.loc[3, "aqi"] = 180
    frame.loc[4, "uv_index"] = 9
    return frame


def test_agent_run_writes_ledger_alerts_report_and_calls(tmp_path):
    summary = run_agent_graph(_forecast(), output_dir=tmp_path)

    assert summary.forecast_rows == 24
    assert summary.alert_count == 2
    assert summary.drift_count == 0
    assert (tmp_path / "forecast_ledger.jsonl").read_text().count("\n") == 24 * len(METRICS)
    assert len(json.loads((tmp_path / "alerts.json").read_text())) == 2
    assert "Lahore weather report" in (tmp_path / "weather_report.txt").read_text()
    calls = (tmp_path / "agent_calls.jsonl").read_text().splitlines()
    assert len(calls) == 4


def test_drift_agent_requests_training_for_large_feature_shift(tmp_path):
    training = pd.DataFrame({metric: np.zeros(10) for metric in METRICS})
    live = pd.DataFrame({metric: np.ones(10) * 100 for metric in METRICS})
    summary = run_agent_graph(
        _forecast(),
        output_dir=tmp_path,
        training_features=training,
        live_features=live,
    )

    assert summary.drift_count == len(METRICS)
    assert summary.retrain_requested is True
    assert len((tmp_path / "drift_log.jsonl").read_text().splitlines()) == len(METRICS)


def test_healthy_drift_scores_persist_even_without_threshold_crossings(tmp_path):
    training=pd.DataFrame({metric: np.arange(10,dtype=float) for metric in METRICS})
    summary=run_agent_graph(_forecast(),output_dir=tmp_path,training_features=training,live_features=training.copy())
    assert summary.drift_count==0
    checks=json.loads((tmp_path/'run_summary.json').read_text())['drift_checks']
    assert len(checks)==len(METRICS)
    assert all(row['type']=='data' and row['score']==0 and row['threshold']==3 for row in checks)
    ledger=[json.loads(line) for line in (tmp_path/'forecast_ledger.jsonl').read_text().splitlines()]
    assert json.loads(ledger[-1]['state_snapshot'])['drift_checks']==checks

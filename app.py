"""Streamlit dashboard for the AgentWeather Lahore forecast."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
FORECAST_PATH = ROOT / "artifacts/forecasts/next_24_hours.csv"
LOG_DIR = ROOT / "artifacts/agent_logs"
SNAPSHOT_DIR = ROOT / "data/processed/dashboard_snapshot"
FEATURE_IMPORTANCE_PATH = ROOT / "reports/training/random_forest_feature_importance.csv"
METRICS = [
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "precipitation_probability_pct",
    "humidity_pct",
    "uv_index",
    "wind_speed_mps",
    "wind_direction_deg",
]


def _read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _shap_explanation(metric: str) -> pd.DataFrame | None:
    """Return one local SHAP explanation when the optional dependencies exist."""
    try:
        import joblib
        import shap
    except ImportError:
        return None
    bundle = ROOT / "artifacts/production/agentweather_champions"
    manifest_path = bundle / "manifest.json"
    training_path = ROOT / "data/processed/training.csv"
    if not manifest_path.exists() or not training_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    columns = manifest.get("feature_columns", [])
    frame = pd.read_csv(training_path)
    if metric not in METRICS or not set(columns).issubset(frame.columns):
        return None
    scaler = joblib.load(bundle / "feature_scaler.joblib")
    model = joblib.load(bundle / "ridge_multioutput.joblib")
    background = scaler.transform(frame[columns].tail(100).astype(np.float32))
    output_index = manifest["ridge"]["output_order"].index(metric)
    predictor = lambda values: model.predict(values)[:, output_index]
    explanation = shap.Explainer(predictor, background)(background[-1:])
    values = np.asarray(explanation.values).reshape(-1)
    return pd.DataFrame({"feature": columns, "shap_value": values}).sort_values("shap_value", key=np.abs, ascending=False).head(15)


@st.cache_data
def load_forecast() -> pd.DataFrame:
    path = FORECAST_PATH if FORECAST_PATH.exists() else SNAPSHOT_DIR / "forecast.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    for column in ("issued_at_utc", "forecast_for_utc"):
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], utc=True)
    return frame


st.set_page_config(page_title="AgentWeather Lahore", page_icon="🌦️", layout="wide")
st.title("AgentWeather — Lahore")
st.caption("24-hour weather and air-quality forecasts with agent activity and drift monitoring")

forecast = load_forecast()
if forecast.empty:
    st.warning("No forecast is available yet. Run `python scripts/forecast_next_day.py` first.")
    st.stop()

active_log_dir = LOG_DIR if (LOG_DIR / "weather_report.txt").exists() else SNAPSHOT_DIR
report = (active_log_dir / "weather_report.txt").read_text(encoding="utf-8") if (active_log_dir / "weather_report.txt").exists() else "Agent report has not been generated yet."
alerts = _read_json(active_log_dir / "alerts.json", [])
drift = _read_jsonl(active_log_dir / "drift_log.jsonl")
calls = _read_jsonl(active_log_dir / "agent_calls.jsonl")

issued = forecast["issued_at_utc"].iloc[0]
st.info(f"Forecast issued {issued:%Y-%m-%d %H:%M UTC} for Lahore")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Temperature", f"{forecast.temperature_c.min():.1f}–{forecast.temperature_c.max():.1f} °C")
col2.metric("Peak AQI", f"{forecast.aqi.max():.0f}")
col3.metric("Peak rain chance", f"{forecast.precipitation_probability_pct.max():.0f}%")
col4.metric("Alerts", str(len(alerts)))

tab_forecast, tab_report, tab_agents, tab_explain = st.tabs(
    ["Forecast", "Weather report", "Agent activity", "Explainability"]
)

with tab_forecast:
    st.subheader("Hourly forecast")
    selected = st.multiselect("Metrics", METRICS, default=["temperature_c", "aqi", "precipitation_probability_pct"])
    if selected:
        chart_frame = forecast.set_index("forecast_for_utc")[selected]
        st.line_chart(chart_frame)
    st.dataframe(forecast, use_container_width=True, hide_index=True)

with tab_report:
    st.subheader("News-style weather report")
    st.write(report)
    st.subheader("Threshold alerts")
    if alerts:
        st.dataframe(pd.DataFrame(alerts), use_container_width=True, hide_index=True)
    else:
        st.success("No configured hazard thresholds were exceeded.")

with tab_agents:
    st.subheader("Agent activity")
    if calls:
        call_frame = pd.DataFrame(calls)
        st.dataframe(call_frame[["timestamp_utc", "agent", "status", "latency_ms", "error"]], use_container_width=True, hide_index=True)
    else:
        st.info("Run `python scripts/run_agents.py` to populate the agent activity log.")
    st.subheader("Drift events")
    if drift:
        st.dataframe(pd.DataFrame(drift), use_container_width=True, hide_index=True)
    else:
        st.success("No drift events have been recorded.")

with tab_explain:
    st.subheader("Model explainability")
    shap_metric = st.selectbox("Forecast metric for local explanation", METRICS, index=1)
    shap_frame = _shap_explanation(shap_metric)
    if shap_frame is not None:
        st.caption("Local SHAP contributions for the latest training example")
        st.bar_chart(shap_frame.set_index("feature")["shap_value"])
        st.dataframe(shap_frame, use_container_width=True, hide_index=True)
    else:
        st.caption("SHAP is unavailable in this environment, so the reviewed Random Forest importance is shown as an auditable fallback.")
    if FEATURE_IMPORTANCE_PATH.exists():
        importance = pd.read_csv(FEATURE_IMPORTANCE_PATH).sort_values("importance", ascending=False).head(15)
        st.bar_chart(importance.set_index("feature")["importance"])
        st.dataframe(importance, use_container_width=True, hide_index=True)
    else:
        st.info("Training feature-importance output is not available yet.")

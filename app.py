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
MODEL_METRICS_PATH = ROOT / "reports/training/model_metrics.csv"
BEST_MODELS_PATH = ROOT / "artifacts/production/agentweather_champions/best_models_by_metric.csv"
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
failures = _read_jsonl(active_log_dir / "failure_log.jsonl")

issued = forecast["issued_at_utc"].iloc[0]
window_start = forecast["forecast_for_utc"].min()
window_end = forecast["forecast_for_utc"].max()
st.info(
    f"24-hour forecast window {window_start:%Y-%m-%d %H:%M}–"
    f"{window_end:%Y-%m-%d %H:%M} UTC for Lahore "
    f"(issued {issued:%Y-%m-%d %H:%M} UTC)"
)
col1, col2, col3, col4 = st.columns(4)
col1.metric("Temperature", f"{forecast.temperature_c.min():.1f}–{forecast.temperature_c.max():.1f} °C")
col2.metric("Peak AQI", f"{forecast.aqi.max():.0f}")
col3.metric("Peak rain chance", f"{forecast.precipitation_probability_pct.max():.0f}%")
col4.metric("Alerts", str(len(alerts)))

tab_forecast, tab_report, tab_agents, tab_eda, tab_explain = st.tabs(
    ["Forecast", "Weather report", "Agent activity", "EDA & validation", "Explainability"]
)

with tab_forecast:
    st.subheader("Hourly forecast")
    selected = st.multiselect("Metrics", METRICS, default=["temperature_c", "aqi", "precipitation_probability_pct"])
    if selected:
        chart_frame = forecast.set_index("forecast_for_utc")[selected]
        st.line_chart(chart_frame)
    st.download_button(
        "Download 24-hour forecast CSV",
        forecast.to_csv(index=False).encode("utf-8"),
        file_name="lahore_next_24_hours.csv",
        mime="text/csv",
        width="stretch",
    )
    st.dataframe(forecast, width="stretch", hide_index=True)

with tab_report:
    st.subheader("News-style weather report")
    st.write(report)
    st.download_button(
        "Download weather report",
        report,
        file_name="lahore_weather_report.txt",
        mime="text/plain",
        width="stretch",
    )
    st.subheader("Threshold alerts")
    if alerts:
        st.dataframe(pd.DataFrame(alerts), width="stretch", hide_index=True)
    else:
        st.success("No configured hazard thresholds were exceeded.")

with tab_agents:
    st.subheader("Agent activity")
    call_frame = pd.DataFrame(calls)
    failed_calls = 0
    if not call_frame.empty and "status" in call_frame:
        failed_calls = int((call_frame["status"].astype(str).str.lower() != "success").sum())
    agent_col1, agent_col2, agent_col3 = st.columns(3)
    agent_col1.metric("Agent calls", str(len(calls)))
    agent_col2.metric("Failed calls", str(failed_calls))
    agent_col3.metric("Drift events", str(len(drift)))
    if calls:
        visible_columns = [column for column in ["timestamp_utc", "agent", "provider", "model", "status", "llm_status", "latency_ms", "error"] if column in call_frame]
        st.dataframe(call_frame[visible_columns], width="stretch", hide_index=True)
        if failed_calls:
            st.warning("One or more agent calls failed; inspect the error column and failure log.")
    else:
        st.info("Run `python scripts/run_agents.py` to populate the agent activity log.")
    st.subheader("Drift events")
    if drift:
        st.dataframe(pd.DataFrame(drift), width="stretch", hide_index=True)
    else:
        st.success("No drift events have been recorded. Data drift uses a 3σ threshold; model drift uses 1.5× validation error.")
    if failures:
        st.subheader("LLM failure log")
        st.dataframe(pd.DataFrame(failures), width="stretch", hide_index=True)

with tab_eda:
    st.subheader("Forecast exploratory data analysis")
    st.caption("Descriptive statistics and correlations for the current 24-hour forecast.")
    summary = forecast[METRICS].describe().T.reset_index().rename(columns={"index": "metric"})
    st.dataframe(summary.round(3), width="stretch", hide_index=True)
    st.subheader("Metric correlation")
    st.dataframe(forecast[METRICS].corr().round(2), width="stretch")
    if MODEL_METRICS_PATH.exists():
        st.subheader("Validation metrics across model families")
        validation = pd.read_csv(MODEL_METRICS_PATH)
        st.dataframe(validation.round(3), width="stretch", hide_index=True)
    if BEST_MODELS_PATH.exists():
        st.subheader("Selected champion per metric")
        st.dataframe(pd.read_csv(BEST_MODELS_PATH).round(3), width="stretch", hide_index=True)

with tab_explain:
    st.subheader("Model explainability")
    shap_metric = st.selectbox("Forecast metric for local explanation", METRICS, index=1)
    shap_frame = _shap_explanation(shap_metric)
    if shap_frame is not None:
        st.caption("Local SHAP contributions for the latest training example")
        st.bar_chart(shap_frame.set_index("feature")["shap_value"])
        st.dataframe(shap_frame, width="stretch", hide_index=True)
    else:
        st.caption("SHAP is unavailable in this environment, so the reviewed Random Forest importance is shown as an auditable fallback.")
    if FEATURE_IMPORTANCE_PATH.exists():
        importance = pd.read_csv(FEATURE_IMPORTANCE_PATH).sort_values("importance", ascending=False).head(15)
        st.bar_chart(importance.set_index("feature")["importance"])
        st.dataframe(importance, width="stretch", hide_index=True)
    else:
        st.info("Training feature-importance output is not available yet.")

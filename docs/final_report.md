# AgentWeather — Lahore Final Project Report

## Executive summary

AgentWeather is an end-to-end hourly forecasting system for Lahore, Pakistan.
It collects weather and air-quality observations, aligns and imputes them,
creates time-based features, trains several model families, generates a
24-hour forecast, runs four LangGraph agents, and presents the result in a
public Streamlit dashboard.

- Repository: https://github.com/Wajdan126/agentweather-lahore
- Dashboard: https://agentweather-lahore-7gsfcdwn32dpmzayww5gr2.streamlit.app/
- Forecast city: Lahore (`31.5204, 74.3587`, `Asia/Karachi`)
- Forecast metrics: AQI, temperature, precipitation amount, precipitation
  probability, humidity, UV index, wind speed, and wind direction

## Data sources and preparation

Live ingestion uses OpenWeather for weather observations and AQICN station
`A541198` (Ravi Road, Lahore) for air quality. The historical MVP backfill
uses Open-Meteo archived forecast data and CAMS Global air-quality data because
the free AQICN historical endpoint provides daily rather than hourly history.
Every row is normalized to UTC and aligned to one hourly timestamp.

Missing values are handled in a documented order: time interpolation for short
gaps (up to six hours), forward/backward filling where appropriate, the median
for the same hour of day, and the overall metric median as the final fallback.
The pipeline records provenance and the imputation strategy in its metadata.
Time features include hour, day of week, month, cyclic hour encodings, and
derived rolling/rate-of-change features. Targets are produced by shifting each
metric 24 hours ahead; the newest 24 rows are retained for forecast-only use.

## Training and evaluation

The training notebook evaluates a 24-hour seasonal-naive baseline, Ridge,
Random Forest, SARIMAX, and multi-output LSTM models with a chronological
train/validation split. Each metric is evaluated with RMSE, MAE, and R². The
production bundle contains only the champion model for each metric and the
shared feature scaler.

| Metric | Champion | RMSE | MAE | R² |
|---|---|---:|---:|---:|
| AQI | Naive_24h | 31.463 | 24.222 | -0.545 |
| Humidity (%) | Naive_24h | 9.546 | 6.525 | 0.459 |
| Precipitation (mm) | SARIMAX | 0.185 | 0.061 | -0.012 |
| Rain probability (%) | SARIMAX | 20.932 | 10.109 | -0.031 |
| Temperature (°C) | Ridge | 1.485 | 1.103 | 0.752 |
| UV index | Ridge | 0.361 | 0.145 | 0.911 |
| Wind direction (°) | SARIMAX | 125.891 | 120.077 | -0.012 |
| Wind speed (m/s) | SARIMAX | 0.572 | 0.461 | -0.047 |

The naive baseline is retained where it outperformed the learned models. This
avoids replacing a production model with a worse validation result.

## Agentic reasoning layer

One LangGraph contains four ordered nodes with shared state:

1. **Forecast Agent** loads the latest features and champion bundle, creates
   the 24-hour forecast, and writes the forecast ledger.
2. **Alert Agent** applies fixed hazard thresholds to all eight metrics and
   writes audience-specific alerts for the general public, sensitive groups,
   and outdoor workers.
3. **Weather Report Agent** produces a news-style summary from the forecast
   and alerts. It can call the configured Groq model when `GROQ_API_KEY` is configured;
   a deterministic fallback is used if the key is absent or the call fails.
4. **Drift Agent** checks live-feature drift against training distributions and
   compares recent forecast error with normal validation error. It requests an
   extra validation-gated training run when a threshold is crossed.

The generated evidence contains four agent calls, 33 fixed-rule alerts, 192
forecast-ledger rows, and zero drift events for the included snapshot. LLM
calls are optional; prompts, responses, latency, status, and failed-call
details are represented in the agent-call/failure logs. The report and alert
nodes have deterministic fallbacks.

## Dashboard, explainability, and monitoring

The public Streamlit dashboard shows the hourly forecast table and chart,
weather report, alerts, agent activity and latency, drift events, and model
explanations. SHAP is used when available; otherwise the dashboard falls back
to the reviewed Random Forest feature-importance table so the explanation tab
remains usable in the lightweight deployment environment.

Forecast, agent-call, alert, drift, and failure logs are prepared as five
Hopsworks Feature Groups with `city` and `event_id` keys and `timestamp_utc`
event time. The online audit schema limits long prompt/response strings to 100
characters; complete values remain in the downloadable JSONL evidence.

## Automation and reproducibility

GitHub Actions runs tests on pushes and pull requests, schedules hourly
ingestion/feature processing, and schedules daily training and artifact
validation. The repository keeps the full training dependencies separate from
the lightweight Streamlit dependencies, allowing the public dashboard to
start quickly while CI retains the complete ML stack.

## Current integration status

The model-registry bundle and all agent-log groups pass validation, and the
test suite passes locally (`16 passed`). Daily training now uploads the latest feature data,
reads the training frame back from the Hopsworks Feature Store, and promotes a
new registry version only when its mean validation RMSE improves on the
current champion. The hourly workflow computes recent forecast errors, checks
both data and model drift, and runs an extra training/promotion step when drift
is detected. A Groq 403 response is recorded in the failure log and the
deterministic weather-report fallback keeps the workflow operational.

## Issues, fixes, and agent performance

- AQICN does not provide the required free hourly historical history, so the
  backfill uses Open-Meteo weather archives and CAMS Global air-quality data;
  live observations still use OpenWeather and AQICN.
- Hopsworks online string columns reject long LLM prompts and responses; the
  online copy is bounded to 100 characters while the full local evidence is
  preserved.
- Alert quality is auditable through fixed thresholds, audience labels, and
  alert counts in `alerts.json` and the `lahore_alerts` Feature Group.
- Data drift uses a 3-standard-deviation threshold and model drift uses recent
  absolute forecast error at 1.5 times the validation RMSE. Both events are
  written with score, threshold, and action fields.
- Groq calls record provider, model, prompt, response, latency, status, and
  errors. Invalid or rate-limited calls fall back to the deterministic report.


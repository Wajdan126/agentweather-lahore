# AgentWeather — Lahore

AgentWeather is an end-to-end weather and air-quality forecasting project for Lahore, Pakistan.

## Submission links

- Public dashboard: <https://agentweather-lahore-7gsfcdwn32dpmzayww5gr2.streamlit.app/>
- Final report: [docs/final_report.md](docs/final_report.md)
- GitHub repository: <https://github.com/Wajdan126/agentweather-lahore>

## Project location

- City: Lahore
- Latitude: `31.5204`
- Longitude: `74.3587`
- Timezone: `Asia/Karachi`
- AQICN station: `A541198` (Ravi Road, Lahore)

## First milestone: verify data access

The ingestion smoke test retrieves current weather from OpenWeather and current air quality from AQICN, normalizes both responses, and prints one combined hourly JSON record.

1. Create local environment configuration:

   ```powershell
   Copy-Item .env.example .env
   ```

2. Replace these two placeholders in `.env` with your credentials:

   - `OPENWEATHER_API_KEY`
   - `AQICN_API_TOKEN`

3. Run the smoke test:

   ```powershell
   python scripts/smoke_test_ingestion.py
   ```

The script exits with a helpful message if a key is missing or an API request fails. It never prints API keys. The `.env` file is excluded from Git.

## Run automated tests

The tests use representative API responses and do not require network access or credentials:

```powershell
python -m unittest discover -s tests -v
```

## Step 2: historical backfill and features

Run the default 90-day hourly backfill:

```powershell
python scripts/backfill_features.py
```

Or provide an explicit period:

```powershell
python scripts/backfill_features.py --start-date 2026-09-01 --end-date 2026-11-30
```

Outputs are written under `data/` and include aligned/imputed observations,
all engineered features, model-ready training rows with 24-hour-ahead targets,
the newest 24 forecast-only rows, and JSON metadata documenting provenance and
the missing-value strategy.

Live ingestion uses OpenWeather and AQICN. The MVP historical backfill uses
Open-Meteo archived forecasts and CAMS Global air-quality data because AQICN's
free historical download is daily; hourly raw history requires a separate
data-platform request.

## Step 3: Hopsworks Feature Store

Validate the prepared feature groups without making a network request:

```powershell
python scripts/upload_hopsworks.py --dry-run
```

After adding `HOPSWORKS_PROJECT` and `HOPSWORKS_API_KEY` to `.env`, install the
Hopsworks SDK version matching the deployment and upload:

```powershell
pip install "hopsworks[python]==5.2.5"
python scripts/upload_hopsworks.py
```

On Windows, use the manual `Hopsworks Feature Upload` GitHub Actions workflow;
the native Hopsworks Delta adapter currently provides a prebuilt Linux wheel.

See [docs/hopsworks_setup.md](docs/hopsworks_setup.md) for scopes, schemas, and
the three feature groups created by this step.

## Step 4: Model training

Use the GPU-ready Kaggle notebook at
[`notebooks/agentweather_training_kaggle.ipynb`](notebooks/agentweather_training_kaggle.ipynb).
Add `data/processed/training.csv` as a Kaggle input, enable a T4 GPU, and run
all cells. The notebook compares the 24-hour naive baseline, Ridge, Random
Forest, SARIMAX, and LSTM models with a chronological validation split and
exports a ZIP containing models, metrics, plots, and predictions.

The reviewed, executed notebook is stored at
[`notebooks/agentweather_training_kaggle_executed.ipynb`](notebooks/agentweather_training_kaggle_executed.ipynb),
with evaluation tables and plots in [`reports/training`](reports/training).
Finalize the selected models on all available rows with:

```powershell
python scripts/finalize_models.py
```

The compact production bundle is written under
`artifacts/production/agentweather_champions` for Model Registry upload.

Validate and register the champion bundle with:

```powershell
python scripts/register_models.py --dry-run
python scripts/register_models.py
```

## Step 5: Generate a 24-hour forecast

After generating the champion bundle, run the forecast against the included
historical snapshot:

```powershell
python scripts/forecast_next_day.py
```

The output is `artifacts/forecasts/next_24_hours.csv`, with 24 hourly rows and
8 values per hour. It starts one hour after the latest input observation. The
included snapshot is for a historical demonstration. Pass `--features` to supply
a newer hourly feature CSV. Provide at least the latest 24 consecutive hours
plus any observations between the bundle's training cutoff and the forecast
issue time.

Ridge and seasonal persistence use the row exactly 24 hours before each target.
SARIMAX updates its fitted state with newer observations and forecasts 24 steps
from the latest hour. Input timestamps and forecast timestamps are in UTC.

## Step 6: Agentic reasoning and audit logs

Run the four-agent workflow after a forecast is generated:

```powershell
python scripts/run_agents.py
```

The workflow uses LangGraph when it is installed and a deterministic local
fallback otherwise. It runs a Forecast Agent, Alert Agent, Weather Report Agent,
and Drift Agent in one ordered graph. Outputs are written to
`artifacts/agent_logs`: the forecast ledger, agent-call log, fixed-rule alerts,
drift events, a failure log, and a news-style report. The Alert Agent checks
every forecast metric against explicit thresholds for the public, sensitive
groups, and outdoor workers. The Drift Agent requests retraining when live
feature means move three standard deviations from training or recent model
error reaches 1.5 times its validation error.

The Weather Report Agent has an optional Groq integration. Set `GROQ_API_KEY`
and, optionally, `GROQ_MODEL` in `.env` or in the CI/Streamlit secret settings
to use the selected Groq model. If the key is absent, invalid, rate-limited, or times
out, the deterministic report is used and the failed call is recorded in
`failure_log.jsonl`. The default model is `openai/gpt-oss-20b`; model access and
pricing depend on the Groq account plan.

## Step 7: Dashboard

Install the dashboard dependencies and launch the local dashboard:

```powershell
pip install -r ci/requirements-full.txt
streamlit run app.py
```

The dashboard shows all eight forecast values, the news-style report, fixed-rule
alerts, agent-call status and latency, drift events, and the reviewed feature
importance explanation. It reads the same generated artifacts used by the
workflow, so it can be deployed to Streamlit Community Cloud after the
repository is connected.

## Step 8: Automated CI/CD

The repository includes three GitHub Actions workflows:

- `tests.yml` runs the full test suite on every push and pull request.
- `hourly-pipeline.yml` runs live ingestion, rebuilds the latest 90-day feature
  window, uploads the feature groups, and stores run evidence every hour.
- `daily-training.yml` rebuilds training data, finalizes the champion bundle,
  validates the registry package, and stores training evidence every day.

Configure `OPENWEATHER_API_KEY`, `AQICN_API_TOKEN`, and `HOPSWORKS_API_KEY` as
repository secrets before enabling the scheduled workflows. `GROQ_API_KEY` is
optional; add it when Groq model access is enabled for the account. Override the
default with the `GROQ_MODEL` repository variable if needed.

## Step 9: Agent log Feature Groups

After running the forecast and agent workflow, validate the five audit streams:

```powershell
python scripts/upload_agent_logs.py --dry-run
```

Upload them to Hopsworks with the configured project credentials:

```powershell
python scripts/upload_agent_logs.py
```

This creates or upserts `lahore_forecast_ledger`, `lahore_agent_calls`,
`lahore_alerts`, `lahore_drift_log`, and `lahore_failure_log` using `city` and
`event_id` as the primary key and `timestamp_utc` as event time. The daily
training workflow reads its training frame back from the
`lahore_training_features` group, and the hourly workflow triggers an extra
validation-gated training run when the Drift Agent requests it.


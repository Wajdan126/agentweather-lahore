# AgentWeather — Lahore

Hourly weather and air-quality forecasting for Lahore, Pakistan (31.5204 N,
74.3587 E; Asia/Karachi), with Hopsworks, four LangGraph agents and a public dashboard.

## Submission links

- [Public dashboard](https://agentweather-lahore-7gsfcdwn32dpmzayww5gr2.streamlit.app/)
- [Final project report](docs/final_report.md)
- [Requirements and evidence checklist](docs/compliance.md)
- [Final submission review](docs/submission_review.md)
- [Repository](https://github.com/Wajdan126/agentweather-lahore)
- [Automation and run evidence](https://github.com/Wajdan126/agentweather-lahore/actions)

Submit the repository URL only. The dashboard and report are linked here.

## Forecast outputs

The six requested categories produce eight hourly numbers for the next 24 hours:
AQI, temperature (C), precipitation (mm and probability %), humidity (%), UV,
and wind (m/s and direction degrees). Timestamps are stored in UTC and displayed
with the Lahore timezone. The dashboard exposes publication and observation times.

## Data and architecture

1. `refresh_live_features.py` collects OpenWeather and AQICN station A541198,
   retains source timestamps and payloads, and merges those readings into a
   90-day hourly history. A station reading takes priority from its source hour,
   carries forward for at most six hours, and is superseded by a newer reading.
   Before collection, the pipeline restores source records from Hopsworks and
   merges them with the cache, retaining readings from failed/unpublished runs.
   After the initial backfill it reuses a complete persisted observation prefix
   and refreshes the last three calendar days, reducing historical API usage.
   Missing or gapped caches use a full bootstrap; training history is not shortened.
2. Open-Meteo archived forecasts and CAMS model estimates supplement history,
   gaps, UV, rain probability and pollutant concentrations. They are explicitly
   distinguished from measured station observations. No paid historical API is needed.
3. Past-only imputation, missingness flags, calendar/cyclic features, lags,
   rolling means and changes are computed by the same feature functions.
   Labels are shifted +24 hours; the newest 24 rows are inference-only.
4. Raw readings, observations, engineered features and training frames are
   uploaded to Hopsworks. Observations/features/training use offline Hudi groups
   version 2; the original Delta version-1 groups remain as history. Source payloads
   use Hudi version 2 with the optional internal metadata index disabled after a
   legacy-index failure; version 1 is retained and used for migration recovery.
   Inference and training read back and
   validate stored values before use.
5. The Forecast Agent loads features and the latest registered bundle through
   its forecast callback; Alert, Weather Report and Drift nodes share graph state.
   The checkpoint is persisted in the Forecast Ledger and restored on the next run.
6. Full forecasts, prompts, responses, latency, failures, alerts and drift decisions
   are stored without string truncation in offline Hopsworks audit groups.
   Forecast Ledger v3 records bundle identity, registry version, issue time, leads
   and that model's validation RMSE; the other audit groups use version 2.
7. One atomic dashboard packet contains the forecast, report, audit views, historical
   EDA, validation tables and genuine SHAP explanations for each production champion.

## Training and promotion

Every daily run evaluates seasonal persistence, Ridge, Random Forest, SARIMAX
and LSTM. Evaluation uses a chronological holdout, a 24-hour purge, and common
24-hour forecast windows. Wind-direction scores use circular angular errors.
Candidates are selected dynamically by per-metric RMSE. The incumbent is scored
on the same matured windows after its training cutoff; promotion requires a mean
per-metric RMSE ratio below 1. Holdout data remain excluded from fitting so later
comparisons remain possible. All scores and the promotion comparison are exported.
The statistical candidate uses stationary seasonal autoregression without a
moving-average term. Non-converged statistical fits are excluded from selection.
Older registered artifacts retain their original configuration for fair comparisons.

The original Kaggle notebook and executed notebook remain as development history.
Use [the corrected notebook](notebooks/agentweather_corrected_training.ipynb) to
rerun the current evaluator on Kaggle or locally.
The authoritative corrected training path is `scripts/finalize_models.py` and
`agentweather/evaluation.py`; current evidence lives in `reports/training/`.

## Local setup

Use Python 3.12. Install the complete runtime for training and pipelines:

```powershell
python -m pip install -r ci/requirements-full.txt
Copy-Item .env.example .env
```

Fill `.env` with `OPENWEATHER_API_KEY`, `AQICN_API_TOKEN`, `HOPSWORKS_API_KEY`,
`HOPSWORKS_PROJECT`, `HOPSWORKS_HOST`, and optionally `GROQ_API_KEY`/`GROQ_MODEL`.
Never commit `.env`. Hopsworks upload uses Linux GitHub runners because of its
native Windows adapter limitations.

```powershell
python scripts/refresh_live_features.py
python scripts/upload_hopsworks.py --dry-run
python scripts/upload_hopsworks.py
python scripts/fetch_training_features.py
python scripts/download_models.py --output-dir artifacts/incumbent
python scripts/finalize_models.py --training-path data/processed/training_from_feature_store.csv
python scripts/register_models.py --dry-run
python scripts/register_models.py
python scripts/fetch_live_features.py
python scripts/download_models.py
python scripts/compute_recent_errors.py
python scripts/run_agents.py --features data/processed/features_from_store.csv --training-features data/processed/training.csv --live-features data/processed/forecast_input.csv --recent-errors data/processed/recent_forecast_errors.json
python scripts/build_dashboard_snapshot.py
python scripts/upload_agent_logs.py
```

For a first-ever registry bootstrap, omit the incumbent download. This submission's
registry already exists. For offline training only, use the supplied `training.csv`:
`python scripts/finalize_models.py --training-path data/processed/training.csv`.

## Dashboard and tests

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
python -m pytest -q
```

The active dashboard checks publications and refreshes its freshness display every
60 seconds. It uses a 60-second cache. The Refresh
button clears the cache. A local packet is used only on a network failure, and a
visible warning identifies stale forecasts. API credentials are not needed in Streamlit.

## Automation

- Hourly: primary schedule at minute 17 and recovery check at minute 47 UTC;
  forecast issue times less than 60 minutes old skip redundant scheduled work. Live ingestion,
  feature upload/readback, registered-model download,
  four agents, real champion SHAP, lossless audit upload and snapshot publication.
- Daily at 00:43 UTC: fresh ingestion, Feature Store training readback, all model
  families, fresh validation and incumbent comparison, conditional registry
  promotion. Figures, statistical-fit diagnostics and metadata are regenerated
  and published alongside the matching CSV results.
  `verify_training_evidence.py` checks their evaluation timestamp and file hashes
  before publication.
- Drift: data shift >=3 baseline standard deviations or recent RMSE >=1.5x
  validation RMSE opens a repository issue for the team and triggers extra training.
- Push/PR: automated regression tests, including the real LangGraph execution path.

Node failures are written immediately. Pipeline failure handlers also upload audit
records after an earlier step fails. Forecast publication precedes drift retraining,
so failed extra training cannot discard a successfully verified forecast.
Hopsworks background Spark statistics are disabled on both new and existing
groups to avoid competing with materialization on the free instance. Historical
EDA and drift statistics are computed by the pipeline instead. Readback compares
actual stored values, not just the newest timestamp.
The optional Hudi internal metadata index is also disabled for every write.
Existing Python materialization jobs keep their original configuration resource;
the pipeline uploads a checked replacement resource and passes it to that
execution. This avoids the Hudi metadata-index Avro bounds failure without
deleting tables, changing their versions or rewriting registered job definitions.
Each feature/audit group uses its own short-lived Hopsworks client process.
Transient Hopsworks/HDFS connection failures retry only that idempotent group
in a fresh process, at most three times. Invalid schemas and other permanent
failures stop immediately. Model registration is not automatically retried.
Source HTTP reads also retry transient timeouts and HTTP 408/429/5xx responses
up to three times; authentication errors and invalid JSON stop immediately.
Reports are reused only for identical forecast facts and alerts. Model drift uses
one complete, matured run per metric, with all leads 1–24 and the same bundle's
validation RMSE. A new ledger needs 24 hours to mature; this is labelled
`insufficient_history`, while data-drift checks remain active.

Configure the four API secrets in GitHub Actions. Hourly/daily workflows serialize
production access with `queue: max`, so recovery ticks do not replace a pending
daily training run. GitHub scheduling can be delayed or dropped during high load;
the recovery tick reduces missed updates but cannot provide an exact-time SLA.
See [GitHub's schedule documentation](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule).
Freshness and the latest station reading are visible on the app.
Production jobs check out current `main` when they start, so queued runs use the
latest published cache. The actual code revision is recorded in data status and
Feature Store verification evidence.
Manual workflow dispatch is available for verification.

## Interpretation

This is an experimental forecast, not an official warning service. Performance is
reported honestly, including negative R2 and statistical convergence limitations.
See the final report for data provenance, alert policy, drift logic, model quality,
Groq fallbacks, issues and fixes.

## Technical references and data attribution

- [OpenWeather API](https://openweathermap.org/api) and [AQICN API](https://aqicn.org/api/)
- [Hopsworks documentation](https://docs.hopsworks.ai/)
- [LangGraph documentation](https://langchain-ai.github.io/langgraph/)
- [GitHub Actions documentation](https://docs.github.com/actions)
- [SHAP documentation](https://shap.readthedocs.io/)
- [AirNow U.S. AQI categories](https://www.airnow.gov/aqi/aqi-basics/) and
  [particle-pollution activity guidance](https://www.airnow.gov/sites/default/files/2023-03/air-quality-guide-for-particle-pollution_0.pdf)
- [Open-Meteo historical forecasts](https://open-meteo.com/en/docs/historical-forecast-api)
  and [CAMS air-quality estimates through Open-Meteo](https://open-meteo.com/en/docs/air-quality-api)

The historical supplemental series are model products. Station measurements and
bounded carried values are described separately in the final report and dashboard.

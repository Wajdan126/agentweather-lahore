# Requirement-to-evidence checklist

| Requirement | Implementation / evidence |
|---|---|
| Lahore, next 24 hours, all six categories | `forecast.py`, eight outputs in dashboard packet |
| OpenWeather + AQICN ingestion | `refresh_live_features.py`, `live_history.json`, Hopsworks `lahore_live_api_records` v2 (legacy v1 recovery) |
| Alignment, documented imputation, derived features | `features.py`, causal-imputation regression test |
| Historical backfill with same feature code | `backfill.py`, current data-status provenance |
| Shift targets 24h, latest 24 inference-only | `split_training_and_forecast` |
| Features and observations in Hopsworks | offline Hudi v2 groups, isolated uploads and value-checked readback; legacy Delta v1 retained |
| Training reads Feature Store | `fetch_training_features.py`, daily workflow |
| Statistical, classical ML, LSTM | `evaluation.py`, fresh `model_metrics.csv` |
| Chronological split, baseline, RMSE/MAE/R2 | `evaluation_protocol.json`, 24h purge and shared target blocks |
| Model Registry, improve before promotion | `promotion_comparison.csv`, manifest gate, `model_registry.py` |
| Four LangGraph nodes with persistent shared state | `agents.py`, state snapshot in ledger v3, legacy v2 restoration supported |
| Forecast node uses latest model/features | `run_agents.py` forecast builder, highest registry version |
| Alerts for all categories and three audiences | fixed rules and hazard-specific advice; boundary tests |
| Daily/new-alert news report, optional LLM, fallbacks | weather-report node and full Groq audit |
| Data and model drift, team alert, extra training | common-feature checks, matched RMSE, GitHub issue + retraining step |
| Every forecast/call/failure/drift logged | ledger v3; other lossless audit groups v2; immediate node persistence and pipeline-failure handlers |
| Hourly/daily GitHub Actions | minute-17 primary/minute-47 recovery, freshness guard; daily 00:43 UTC; serialized production group |
| Public deployed dashboard | linked from README; latest atomic packet, freshness warning |
| EDA before modelling | historical statistics/correlation and pre-fit plot, dashboard historical views |
| SHAP/LIME model explanations | actual champion SHAP for all eight metrics in dashboard packet |
| Repo URL only with report/dashboard links | README submission links and `docs/final_report.md` |
| Tests and evidence | `tests/`, fresh validation CSVs, Actions run artifacts |

Full-horizon model-drift scores use one matured run with 24 unique hours and the
same bundle's validation baseline. A new ledger reports warming-up status until
those observations exist. GitHub scheduling has no exact-time SLA; recovery and
visible freshness address delays without hiding them. Training figures and metadata
are regenerated with every evaluation publication.

Persisted Feature Store readback evidence is recorded in
[`feature_store_verification.json`](feature_store_verification.json): source
records, 192 ledger rows, complete prompts/responses and the restorable checkpoint.

The original executed Kaggle notebook is historical development evidence. Current
evaluation results supersede its initial unpurged split. Supplemental historical
forecasts/model estimates, negative R2 and bounded-iteration fit warnings are
explicitly disclosed in the report; official forecast skill is not claimed.

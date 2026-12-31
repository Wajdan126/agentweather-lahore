# Submission review — AgentWeather Lahore

Review date: 31 December 2026 (UTC).

This review checks the supplied AgentWeather requirements against code, exported
evidence, actual cloud runs and the publicly accessible app. It does not predict a
grader's marks or claim official weather-service accuracy.

## Verification record

- Regression suite: **72 passed**, including real LangGraph execution, source
  failures, causal features, forecast contracts, model selection, circular wind
  errors, complete matured forecast matching, lossless audit persistence, source
  recovery and correct AQI severity boundaries.
- GitHub regression checks include safe per-execution materialization settings,
  original-resource preservation and scope guards for existing Hudi writers.
- [GitHub regression run](https://github.com/Wajdan126/agentweather-lahore/actions/runs/53019089893): successful, 72 tests.
- Actual existing audit-table materialization also succeeded with the replacement
  resource. Immutable resources are verified and reused without requiring delete
  permissions or changing the registered job definition.
- Workflow YAML syntax and `git diff --check`: passed.
- Repository visibility: public; default branch `main`.
- Required GitHub secret names are configured; secret values are excluded from
  the repository and are not needed by dashboard visitors.
- A scan of all tracked files found no configured credential values.
- [Final daily training](https://github.com/Wajdan126/agentweather-lahore/actions/runs/53014038834):
  successful. All four Hudi writes and Feature Store training readback passed;
  all five families were evaluated, all eight SARIMAX fits converged, and registry
  version 12 was promoted with a 0.996234 matched-window mean RMSE ratio. The
  168-hour comparison and all 16 matching evidence files are published.
- The published training evidence also verifies on a Windows checkout: text
  hashes tolerate Git's LF/CRLF conversion while still detecting changed values.
- An earlier independent registry download returned version 10. Forecasting directly from
  Hopsworks feature rows through 01:00 UTC produced 24 predictions covering
  31 December 02:00 UTC through 1 January 01:00 UTC, including all eight outputs.
- [Scheduled drift/retraining run](https://github.com/Wajdan126/agentweather-lahore/actions/runs/52964033764):
  successful. A real data-drift score of 3.478807 crossed threshold 3.0, and the
  extra training branch promoted version 11 after its 168-hour comparison passed
  with mean RMSE ratio 0.996911. All 16 regenerated evidence files verified.
- [Final hourly cloud run](https://github.com/Wajdan126/agentweather-lahore/actions/runs/53014674546):
  successful. Version-12 inference, all four nodes, live Groq, all eight champion
  SHAP explanations, full audit readback and publication passed. The ledger
  contains all 192 current-run forecasts, and all 23 source payloads matched.
- The final published window is 31 December 19:00 UTC through 1 January 18:00 UTC
  (1 January 00:00–23:00 PKT), issued at 18:00 UTC using registry version 12.
- Report quality review found that the provider overstated AQI 253 as hazardous
  and omitted wind. The complete factual fallback now says very unhealthy and
  covers all outputs. The original response, failed quality review and checkpoint
  revision were independently read back from all three Hopsworks audit groups at
  19:02 UTC. The original 192 forecast values and model identity are unchanged.

## Requirements reviewed

| Required deliverable | Implementation and review evidence |
|---|---|
| Lahore, 24 future hourly values for all six categories | Eight outputs include both rain amount/probability and wind speed/direction; packet verification checks all 24 unique consecutive future timestamps. |
| Raw weather and pollution collection | Live OpenWeather and AQICN readings preserve source and collection times and normalized payloads in Hopsworks. |
| Source fusion and missing values | Bounded causal source priority, past-only imputation, missingness flags, documented supplemental-source provenance. |
| Calendar and derived features | Shared historical/live calendar, cyclic, lag, rolling, change and circular wind features. |
| Historical data and targets | Historical backfill uses the same feature functions; targets shift +24 hours and the latest 24 unlabelled rows are inference-only. |
| Hopsworks Feature Store | Offline Hudi observations, features, labels and raw source records; stored values are checked after materialization. |
| Three distinct model families | Every complete evaluation fits statistical SARIMAX, classical Ridge/Random Forest and deep-learning LSTM, plus seasonal persistence. |
| Fair validation and metrics | Chronological holdout, 24-hour purge, common target blocks and RMSE/MAE/R² for every output; wind errors are circular. |
| Registry and improvement gate | Candidate/incumbent predictions use the same matured windows; promotion requires improved mean per-output RMSE ratio. |
| Four agents in one LangGraph | Forecast, Alert, Weather Report and Drift nodes share state; the ledger checkpoint restores state between runs. |
| Forecast Agent | Reads current persisted features and the latest promoted registered bundle, then records 192 forecast values. |
| Alert Agent | Fixed hazard rules cover AQI, temperature, rain, humidity, UV and wind; advice differs for the public, sensitive groups and workers. |
| Weather Report Agent | One report covers all outputs and alerts; changed facts invalidate caching, and provider failures have a factual fallback. |
| Data and model drift | Live/reference feature comparisons and recent/validation RMSE ratios are separately measured; complete horizons and matching model identities are required. |
| Team notification and extra training | A threshold crossing opens a repository issue and triggers validation-gated extra training after the forecast is safely published. |
| Every decision and failure logged | Node-boundary call/failure writes, full provider prompts/responses, drift scores/events, source records and a restorable ledger are persisted. |
| Scheduled automation | Hourly primary/recovery ticks, daily evaluation, manual dispatch, production concurrency and push/PR tests. |
| Public dashboard | Forecast, report/alerts, activity, monitoring/failures, historical EDA, validation tables and actual champion SHAP. |
| EDA and explainability | EDA precedes fitting; all eight production outputs have SHAP explanations tied to the served champion and prediction. |
| Submission documentation | README links the public dashboard, final report, this review and requirement checklist. The portal expects only the repository URL. |

## Issues corrected during this review

- Stale publication handling, queued-run source-cache recovery and actual code
  revision tracking.
- Delta/Hudi storage mismatch, completion/readback checks, sequential writes and
  background-statistics contention; original tables are preserved.
- Legacy raw-record Hudi metadata-index failure: a new raw-record version disables
  that optional index and retains migration recovery from the original table.
- The same internal metadata-index error in an older audit table: per-execution
  configuration now disables that optional index for every feature/audit write,
  preserving original job resources and stored table data.
- Transient source/storage failures now receive bounded retries. Permanent schema,
  authentication and invalid-payload failures remain visible.
- Repeated full historical downloads that hit HTTP 429 now reuse a verified
  persisted prefix and refresh the last three days. Full bootstrap remains
  available, the training span stays complete, and cached missingness is retained.
- Malformed/empty LLM completions, immediate failure-audit persistence, factual
  report caching, complete metric coverage and correct AQI severity in both
  directions. Rejected provider text is retained with its reason and fallback.
- Model-error comparisons previously mixing forecast vintages; UTC microsecond/
  nanosecond normalization and complete matching horizons now have regression tests.
- Stable statistical fitting with explicit convergence eligibility, matching
  training charts/metadata and evidence hashes.
- Measured drift scores are persisted and displayed even below alert thresholds.
- Float32 SHAP accumulation loss is fixed with stable double-precision
  serialization. The exact failed AQI model/input replay passes the unchanged
  additivity and served-output checks.

## Limits that remain explicit

- Historical supplemental weather forecasts and CAMS estimates are model products,
  not independent station ground truth. The report distinguishes them from current
  station measurements and bounded carried values.
- Some output scores can have negative R². Training evidence reports those scores
  directly; reliable operational forecasting needs more representative station data
  and prospective validation.
- The new identity-aware ledger needs a full 24-hour run to mature before real
  model-error monitoring is available. Data-drift checks run during this warm-up;
  the app never labels missing measurements as a healthy model.
- Free GitHub scheduling and external APIs provide no exact-time availability
  guarantee. The dashboard exposes source age, forecast age and degraded status.
- The current AQICN station feed is stale; the dashboard warns about the failed
  fresh collection and identifies the last station observation separately from
  supplemental forecasts. A successful pipeline is not proof of a fresh station.
- Project alerts are experimental screening advice, not official local warnings.

See [the final report](final_report.md), [requirement mapping](compliance.md) and
[persisted Feature Store evidence](feature_store_verification.json) for details.

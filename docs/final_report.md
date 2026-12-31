# AgentWeather — Lahore: final project report

## Purpose and deliverables

AgentWeather forecasts Lahore's AQI, temperature, precipitation amount and
probability, humidity, UV index, wind speed and wind direction for the next 24
hourly timestamps. The city is Lahore, Pakistan (31.5204 N, 74.3587 E), timezone
Asia/Karachi. Data are stored in UTC; the app labels local time explicitly.

- Repository: https://github.com/Wajdan126/agentweather-lahore
- Dashboard: https://agentweather-lahore-7gsfcdwn32dpmzayww5gr2.streamlit.app/
- Requirement mapping: [compliance.md](compliance.md)
- Automation evidence: https://github.com/Wajdan126/agentweather-lahore/actions

The portal submission is the repository URL only. These links and the full setup
instructions are also in the repository README.

## Data sources, provenance and fusion

OpenWeather provides live temperature, humidity, precipitation amount and wind.
AQICN station A541198 provides the AQI and station metadata. Each normalized raw
payload is retained with its source and collection timestamps in a separate
Hopsworks raw-record group. AQICN pollutant subindices are not mislabelled as
mass concentrations; supplemental CAMS concentration fields retain their units.

Open-Meteo archived weather forecasts and CAMS Global air-quality estimates build
the initial hourly historical dataset and supplement fields not supplied by the
free live endpoints, particularly UV and rain probability. Archived forecasts
and model estimates are not ground-truth station observations. Validation scores
therefore assess this mixed-source project dataset, not independent official
station forecast skill. This is a substantive limitation, not an undisclosed
substitution. Free hourly station history is not available from the configured
AQICN endpoint; a future station dataset would strengthen scientific validation.

Fusion uses one UTC hourly row, preserving the source hour rather than assigning
all readings to the collection time. Retained OpenWeather/AQICN values overwrite
their corresponding supplemental fields from that hour forward for at most six
hours, until superseded by a newer reading. This is a bounded causal carry, not
six newly measured observations. Other fields remain supplemental. Readings more
than six hours from collection time are rejected and
the source failure is recorded in collection status. The current-hour supplemental
timeline is truncated before engineering, so no future observations enter features.

Current API records survive fresh runners through the published history cache
and are also uploaded to Hopsworks. Features and daily training rows are read
back from the Feature Store. The inference read checks that its latest timestamp
matches the uploaded current-hour data; stale readback fails visibly.
Production observations, engineered features and training frames use offline Hudi
groups version 2, with explicit city/timestamp keys. The original version-1 groups
were stored as Delta despite later creation options requesting Hudi; those legacy
groups are preserved. Using new versions performs a real storage migration and
avoids the Delta client adapter that produced HDFS connection resets/stalled writes.
Source payloads use Hudi v2, with legacy v1 retained for migration recovery;
audit/ledger groups retain their own versions. A subsequent daily run exposed
an internal Hudi metadata-index Avro bounds error in the legacy raw-record table.
The new raw-record version disables that optional metadata index at creation;
it does not disable source storage, transactional upserts or readback validation.
See [Hudi's metadata configuration](https://hudi.apache.org/docs/metadata/).
A later verification exposed the same metadata-index Avro bounds error in an
older agent-call table. Every upload now disables that optional index, including
existing materialization jobs. The Python SDK uses persisted job resources, so
creation options alone cannot update an old job. The pipeline retains the
original JSON resource, uploads and reads back a checked replacement, and passes
that replacement to the individual execution. It does not delete stored events
or overwrite the registered job definition. This also avoids an unrelated
generated-job `Job.save` validation error for the server-local runtime JAR path.
The content-addressed resources are immutable: existing resources are read back
and reused, and new resources are created without overwrite. No `DATASET_DELETE`
permission is required. A real existing agent-call table subsequently completed
materialization using this replacement resource successfully.
At job start, persisted source records are merged with the repository cache;
newer collection times win per source hour. Thus a failure after raw-record
storage does not lose those readings on the next run. Queued production jobs
check out current main, and record its actual code revision, rather than using a
potentially older cache captured when the workflow was dispatched.
After a scheduled historical request received HTTP 429, repeated full-archive
downloads were replaced with an incremental refresh. Each run restores Hopsworks
observations, verifies a complete older prefix and fetches the last three calendar
days. It retains cached missingness flags and the same 90-day training span. A
missing/gapped cache performs a full bootstrap rather than silently dropping
history. This lowers free-API request volume without inventing observations.

## Missing values and features

Imputation is causal: carry the last available value forward for up to six hours,
then use expanding hour-of-day medians and expanding overall medians. No future
row is used to fill an earlier gap. Leading gaps without a historical value cause
validation failure instead of fabricated data. Missingness indicators are retained.

Features include hour, weekday, month, day of year, cyclic calendar values,
wind sine/cosine, rain occurrence, 1/3/6/24-hour lags, 3/6/24-hour rolling means,
and 1/24-hour changes. Wind means and changes use circular angles. Historical EDA
is generated before fitting and includes per-output statistics, missingness,
correlations, time series and daily patterns. The dashboard publishes these
historical views, not just statistics of its predictions.

Each supervised target is the corresponding series at t+24 hours. Complete
labelled rows are used for training; the newest 24 rows remain inference-only.
The same feature functions serve historical and live processing.

## Training, fair evaluation and selection

Every training run fits and evaluates seasonal-naive persistence, Ridge,
Random Forest, SARIMAX and a 24-hour sequence LSTM. Random seeds are fixed.
Predictor/target scalers are fitted on training rows only. LSTM early stopping
uses an internal training-only tail; outer validation does not train its weights.

The outer chronological holdout covers up to 168 labelled hours. A 24-hour purge
separates training feature rows from validation feature rows so all training
labels are available before the validation period. All families are evaluated
on the same 24-hour target blocks and issue times. SARIMAX updates its state with
observations available by each issue time, without fitting on future observations.
Persistence uses the value exactly 24 hours before the target timestamp.

All outputs receive RMSE, MAE and R2. Wind errors use the shortest angular distance;
wind R2 uses a circular center in its denominator. This angular score is identified
explicitly rather than compared with old ordinary-degree scores.

Per-output champions are chosen dynamically by fresh validation RMSE. The
production bundle contains the artifacts needed by whichever family wins. Its
training cutoff, feature schema, reference distribution, scores and evaluation
protocol are recorded in the manifest. Holdout labels stay excluded from fitting,
allowing a fair incumbent comparison on later runs.

Promotion evaluates the incumbent and candidate on identical matured windows
after the incumbent training cutoff. It averages per-output RMSE ratios rather
than averaging incompatible physical units. A ratio below 1 is required; otherwise
the current model stays deployed. If no uncontaminated matured comparison window
exists, training reports that condition instead of claiming a measured improvement.
Model retrieval explicitly selects the highest registered promoted version.

The latest evaluation is in `reports/training/model_metrics.csv`,
`best_models_by_metric.csv`, `validation_predictions.csv` and `evaluation_protocol.json`.
The promotion comparison is in `promotion_comparison.csv`. On December 30 the
candidate's mean per-output RMSE ratio was 0.893 on the 24-hour matured comparison
window, and Hopsworks registered it as version 7. This narrow comparison is evidence
of a measured gate, not a claim of universal improvement on every metric.
The December 31 evaluation at 01:28 UTC used 1,922 training rows, a 24-hour purge
and 168 validation hours. Its candidate passed a 168-hour matched comparison with
mean RMSE ratio **0.963188**, and was registered as **version 10**. All eight new
SARIMAX fits converged. A bundle-level average improvement does not imply that
every individual output improved; the per-output comparison is published directly.
The final daily verification at 18:16 UTC used 1,939 training rows and 168
validation hours, retained the 24-hour purge, and promoted version 12 with a
matched-window mean RMSE ratio of **0.996234**. All eight statistical fits converged,
and all 16 current training-evidence files passed the publication checks.

The original Kaggle notebook and executed notebook are retained as development
history. Their original scores are superseded by the corrected evaluation above.
The reproducible current implementation is `scripts/finalize_models.py` backed
by `agentweather/evaluation.py`.

## Model performance and limitations

The verified forecast uses registry bundle **12**, evaluated on December 31 at
18:16 UTC. The scores below belong to that actual served bundle. Subsequent
training tables may describe a later candidate; the dashboard always uses its
served bundle's scores and protocol so a rejected candidate is not presented as
the deployed model.

| Output | RMSE | MAE | R² |
|---|---:|---:|---:|
| AQI (Random Forest) | 77.211 | 55.497 | -0.135 |
| Temperature (°C, SARIMAX) | 2.055 | 1.557 | 0.656 |
| Precipitation (mm, SARIMAX) | 0.863 | 0.239 | -0.050 |
| Rain probability (percentage points, SARIMAX) | 27.474 | 13.692 | 0.305 |
| Humidity (percentage points, SARIMAX) | 10.456 | 8.101 | 0.534 |
| UV index (Ridge) | 0.298 | 0.158 | 0.934 |
| Wind speed (m/s, SARIMAX) | 0.671 | 0.516 | 0.017 |
| Wind direction (angular degrees, persistence) | 78.337 | 59.994 | 0.103 |

AQI and precipitation have negative R² on this holdout, and wind-speed skill is
weak. Such values
are reported directly; a negative R2 means the prediction is worse than the
evaluation's constant reference under that score.

The revised statistical candidate is SARIMAX(1,0,0)x(1,0,0,24), with stationarity
constraints and up to 100 fitting iterations. It avoids the moving-average
innovation amplification observed when a station spike was immediately followed
by a lower supplemental estimate. Non-converged fits remain in the score evidence
but are ineligible for champion selection. Artifact files retain their order and
constraints; older artifacts retain their legacy configuration. More station
observations, seasonal coverage, hyperparameter search,
and longer prospective evaluation are needed for reliable operational use.
Wind forecasting still predicts a scalar angle even though evaluation and features
are circular; vector-component models are a useful future improvement.

## Four-agent LangGraph and persistent state

The runtime installs LangGraph and runs Forecast -> Alert -> Weather Report ->
Drift as four nodes with one shared state. The Forecast node invokes a builder
that loads current Feature Store history and the selected registered model,
generates the forecast and writes the local forecast artifact. It then produces
192 ledger rows: 24 timestamps times eight outputs.

The Alert node applies fixed thresholds. The Weather Report node writes one
news-style report daily and after forecast or alert facts change; successful same-day
reports are reused only when a fingerprint of all forecast facts and alerts matches.
New alert times or values and a changed forecast window invalidate the cache. Failed provider calls
use a deterministic report and are retried on subsequent runs. The Drift node
logs feature and error checks and requests retraining when a threshold is crossed.

The Forecast Ledger stores a JSON checkpoint on its final row, including prior
run time, report, report date/provider status, alert signature, alerts, drift events
and retraining decision. The next run restores it from Hopsworks. A committed
checkpoint is a bootstrap/recovery cache, not a replacement for the ledger.

## Alert policy and quality

AQI >=101/151/201/301 (sensitive groups/unhealthy/very unhealthy/hazardous),
temperature >=40 C or <=0 C, hourly precipitation >=25 mm,
rain probability >=70%, humidity >=85%, UV >=8 and wind speed >=15 m/s trigger
project rules. These are explicit screening rules, not official local warnings.
Wind direction is forecast and evaluated; speed determines the wind hazard.
Humidity advice must be interpreted with temperature rather than implying that
all high-humidity weather is dangerous heat.

Each alert has separate hazard-specific advice for the general public, sensitive
groups and outdoor workers. AQI advice concerns exposure, UV advice concerns
shade/protection, precipitation advice concerns flooding/slips, and wind advice
concerns exposed work and loose objects. Audience advice is fixed and auditable;
LLM text cannot change thresholds. AQI labels follow the
[AirNow U.S. AQI categories](https://www.airnow.gov/aqi/aqi-basics/); activity advice
is adapted from its [particle-pollution guidance](https://www.airnow.gov/sites/default/files/2023-03/air-quality-guide-for-particle-pollution_0.pdf).
One highest-severity alert is retained per metric/hour. Generated reports must
cover all six categories, precipitation amount, and the correct peak AQI category.
Missing coverage and overstated or understated AQI severity are rejected in favor
of the complete factual fallback. The original provider response and rejection
reason remain in the failed-call audit. Word boundaries prevent unrelated words
such as "window" from satisfying required wind coverage.

Automated tests cover threshold boundaries across all hazard categories and
check distinct audience advice. Alert counts are per forecast hour and metric, so
several alerts may represent one prolonged event. This is functional rule testing;
precision/recall against independent human-labelled hazard events is not yet
available and is not claimed.

## LLM integration and failures

Groq uses `openai/gpt-oss-20b`, a completion allowance sufficient for its response,
and low reasoning effort. Only the final report content is stored, not provider
reasoning traces. Prompts contain forecast facts, the forecast window and fixed
alert messages. Prompts, returned report/fallback, latency, model, provider status
and errors are audited. Timeout, rate limit, invalid credentials, empty responses
and malformed payloads have deterministic fallbacks.

Earlier HTTP 403 and empty-completion failures remain in development evidence.
The corrected direct report call succeeded on December 30. Runtime calls can
still fail due to provider/account limits; this is why failure logging and fallback
behaviour are part of the implementation.

The final hourly call returned text successfully, but a semantic review found
that it called AQI 253 hazardous and omitted wind. The correct category is very
unhealthy. The published report was replaced with the complete deterministic
fallback, preserving the original provider response. A separate failed quality
review and revised shared-state checkpoint were stored and read back from the
ledger, call log and failure log at 19:02 UTC on December 31. This maintenance
revision is a partial checkpoint cohort, not a new forecast: original forecast
values, issue time, registered model and SHAP explanations remain unchanged.
Complete-horizon model monitoring excludes such partial review cohorts. Future
and cached reports pass the same coverage and severity checks before serving.

## Drift monitoring and notification

Data drift compares common numeric live features with the registered model's
training reference, using an absolute mean shift of three baseline standard
deviations. This simple detector is auditable, but is not a comprehensive
distribution test and can react to seasonal change. Constant features use an
explicit denominator fallback.

Model drift selects the latest fully matured complete run per metric, grouped by
bundle fingerprint, issue time and run identifier. It requires 24 unique target
hours with leads exactly 1–24, rejects incomplete/overlapping mixtures, and joins
observations one-to-one. Each run carries its own registered version and validation
RMSE, so recent RMSE is compared with the matching model's baseline even after a
new version is deployed. Legacy rows without model identity are excluded rather
than guessed. Wind errors are circular in both places. A ratio >=1.5
requests training. Missing history or failed monitoring is displayed as unavailable
or insufficient history; it is not silently reported as no drift.
Hopsworks Arrow timestamps and CSV timestamps are normalized to UTC nanoseconds
before checking consecutive hours and matched horizons. Both microsecond and
nanosecond input representations have regression coverage.

Threshold crossings are logged with time, metric, drift type, score, threshold and
action. The hourly workflow emits a warning, opens a repository issue for the team
if one is not already open, and runs extra training from Feature Store data using
the same measured promotion gate. Healthy runs leave the current model in place.
This path was exercised by the [scheduled December 31 run](https://github.com/Wajdan126/agentweather-lahore/actions/runs/52964033764):
`aqi_change_24h` scored 3.478807 against the data-drift threshold of 3.0. The run
persisted the event, emitted the team warning and executed extra model-family
training. Its candidate passed the 168-hour comparison with mean RMSE ratio
0.996911 and was registered as version 11. This is real operational evidence;
full-horizon model-error monitoring still waits for matured targets.

## Logging, dashboard and automation

Forecast Ledger v3 and version-2 offline Hopsworks groups preserve the complete
forecasts, agent-call log, alerts, drift events and failure log without 100-character
truncation. Audit groups use city/event identifiers and event timestamps. Repeated
identical logical records are deduplicated before upsert. Empty event streams do
not fabricate failures or drift events. Complete local evidence is also retained
as workflow artifacts.
Node call/failure records are flushed at each node boundary, before an exception
can abort the graph. A successful checkpoint is never replaced by a failed run.
Workflow failure handlers persist pipeline/retraining failures as well. The latest
forecast is audited, verified and published before extra drift-triggered training.

The public app reads one atomic packet from the repository with a 60-second cache
and an explicit Refresh button. It labels the publication time, forecast origin,
source status and stale-data condition. Forecast charts, report, activity, failed
calls, drift/monitoring status, historical EDA, model metrics and explanations are
available in separate tabs. No API secrets are exposed to Streamlit visitors.

Every production output has a genuine SHAP explanation tied to its champion:
Linear SHAP for Ridge, Tree SHAP for Random Forest, exact one-feature SHAP for
persistence, and permutation SHAP for SARIMAX observation history or grouped LSTM
time steps. Explanations target the 24-hour-ahead raw model output. Physical
clipping/angle wrapping occur afterward and are labelled. The sum of the base
value and contributions is exported; approximate permutation explanations use a
fixed seed and a documented reference background.
Explanation exports accumulate contributions in double precision using a stable
sum. A later AQI input exposed float32 accumulation loss of 0.0000123, which the
strict additive check correctly rejected. Replaying that exact registered model
and feature row with the corrected serialization passes both additivity and the
unchanged served-forecast tolerance; no prediction or contribution is fabricated.

GitHub Actions provides hourly ingestion/inference, daily complete evaluation,
drift-triggered training, and push/PR regression tests. A shared concurrency group
serializes production workflows with a multi-run queue, preserving pending daily
training when recovery ticks arrive. The primary tick is minute 17 of each hour and a
minute-47 recovery tick reruns stale work, skipping forecasts whose issue time is
less than 60 minutes old. Daily training is scheduled at 00:43 UTC. Scheduling can be delayed or dropped
by the hosting service, so these free services provide no exact-time SLA;
the dashboard's freshness indicator makes delays visible. The architecture runs
on managed Hopsworks, GitHub Actions and Streamlit services with no always-on
user-managed server.
Every training publication now includes matching CSVs, regenerated figures, fit
diagnostics and metadata. The dashboard separates latest station observations
from forecasts and flags large AQI drops for inspection without altering predictions.
CSV/JSON evidence hashes normalize only Git's LF/CRLF line endings, allowing the
same publication to verify on Linux and Windows; image hashes remain byte-exact.
Measured drift scores and thresholds, including checks below threshold, are
persisted in shared state and displayed in the activity panel.

The identity-aware ledger starts a new monitoring history. Model-error monitoring
is explicitly labelled as warming up until a 24-hour run has matured; data-drift
checks continue throughout this period. This avoids claiming an unmeasured healthy
model immediately after migration.

## Reproducibility and issues resolved

- Live API values now enter feature engineering instead of only being printed.
- Inference advances through the current hour and reads back from Hopsworks.
- Daily training recalculates scores instead of reusing the Kaggle table.
- All model families share forecast windows and a 24-hour purge.
- Registry lookup selects the actual latest promoted version.
- The graph restores checkpoint state and preserves model-error inputs.
- Recent and validation errors both use RMSE; unavailable monitoring is explicit.
- Full audit strings are stored offline instead of truncated for online columns.
- Writes wait for materialization to finish, avoiding concurrent Spark jobs that
  exceeded the free-tier CPU quota during initial integration. A readback check
  validates persisted full prompts, responses and the ledger checkpoint.
- Automatic Hopsworks Spark statistics are disabled on existing and new groups;
  otherwise asynchronous statistics can compete with the next sequential write.
  Pipeline EDA and drift calculations supply the required statistics. Feature and
  training readbacks also verify uploaded values, not only timestamps and counts.
- A live verification run exposed a transient HDFS connection reset. Its failure
  handler successfully persisted the pipeline failure. Idempotent reads/upserts
  now retry in fresh processes (maximum three attempts); schema errors stop
  immediately and model registration is never blindly repeated.
- A later cloud refresh timed out while reading the historical weather endpoint.
  Source HTTP reads now retry transient network failures and HTTP 408/429/5xx
  responses up to three attempts with bounded backoff; permanent authentication
  errors and invalid payloads still fail immediately. No synthetic data are
  substituted for a failed historical download.
- SHAP explains actual champions instead of a non-deployed Random Forest fallback.
- Separate audience guidance, drift notification and a fresh dashboard packet are implemented.

Run `python -m pytest -q` for regression checks, then inspect the latest hourly
and daily workflow evidence and the public app. Tests cannot guarantee marks or
future API availability, but they exercise the corrected contracts and failure paths.

## Verified cloud evidence

- [Final hourly run](https://github.com/Wajdan126/agentweather-lahore/actions/runs/53014674546)
  completed ingestion, Feature Store readback, inference, four agents, champion
  SHAP, packet validation, audit submission and publication.
- [Final daily run](https://github.com/Wajdan126/agentweather-lahore/actions/runs/53014038834)
  completed fresh source ingestion, all four Hudi writes, Feature Store training
  readback, all model-family evaluation, bundle validation and version-12
  promotion. All 16 freshly generated evidence files passed timestamp/hash checks
  before publication. Local verification of the GitHub-published files also passes.
- An earlier direct readback detected and repaired one asynchronous ledger
  materialization failure caused by the free-tier CPU quota. Uploads now wait
  sequentially, and the hourly workflow includes a persisted-audit verification
  step rather than accepting queued writes as completed storage.
- [Feature Store readback evidence](feature_store_verification.json) confirms
  192 persisted forecasts, all 23 normalized source payloads, full prompts up to
  1,007 characters, response records up to 14,459 characters, and the saved
  checkpoint. The graph restored state from the previous ledger checkpoint.
  Its separate report-quality appendix confirms one exact review record in each
  of the ledger, call log and failure log after the factual report correction.
- The final hourly run measured 111 data-drift features and one threshold event
  (`aqi_change_24h`, score 3.222848 against 3.0). The extra training branch ran
  successfully after publication. Its later candidate evidence is timestamped
  separately from the version-12 bundle serving this forecast.
- [Regression run](https://github.com/Wajdan126/agentweather-lahore/actions/runs/53019089893)
  passed all 72 tests. Local packet validation confirms 24 future hours, eight
  outputs, genuine champion SHAP and five model comparisons; all 16 current
  training-evidence artifacts pass their timestamp/hash checks.

The current AQICN feed's last station reading is stale. Its fresh collection is
flagged unavailable and the last observed value remains explicitly labelled;
supplemental data support the forecast. The app does not present these forecasts
as newly measured station readings. Free scheduling delays and the initial
24-hour model-error monitoring warm-up remain visible operational limitations.

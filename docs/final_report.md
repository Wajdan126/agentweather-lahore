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
At job start, persisted source records are merged with the repository cache;
newer collection times win per source hour. Thus a failure after raw-record
storage does not lose those readings on the next run. Queued production jobs
check out current main, and record its actual code revision, rather than using a
potentially older cache captured when the workflow was dispatched.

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

The corrected initial evaluation is in `reports/training/model_metrics.csv`,
`best_models_by_metric.csv`, `validation_predictions.csv` and `evaluation_protocol.json`.
The promotion comparison is in `promotion_comparison.csv`. On December 30 the
candidate's mean per-output RMSE ratio was 0.893 on the 24-hour matured comparison
window, and Hopsworks registered it as version 7. This narrow comparison is evidence
of a measured gate, not a claim of universal improvement on every metric.

The original Kaggle notebook and executed notebook are retained as development
history. Their original scores are superseded by the corrected evaluation above.
The reproducible current implementation is `scripts/finalize_models.py` backed
by `agentweather/evaluation.py`.

## Model performance and limitations

The corrected initial holdout selected SARIMAX for AQI, humidity, precipitation,
rain probability, temperature and wind speed; Ridge for UV; persistence for wind
direction. The saved tables, rather than an embedded stale table, are authoritative.
For example the corrected temperature R2 was approximately 0.804 and UV R2 0.937.
Precipitation and wind direction remained negative on that holdout. Such values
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
One highest-severity alert is retained per metric/hour. If generated text omits a
required hazardous-AQI label, it is rejected in favor of the factual fallback and
the original provider response is retained in the failed-call audit.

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

GitHub Actions provides hourly ingestion/inference, daily complete evaluation,
drift-triggered training, and push/PR regression tests. A shared concurrency group
serializes production workflows with a multi-run queue, preserving pending daily
training when recovery ticks arrive. The primary tick is minute 17 of each hour and a
minute-47 recovery tick reruns stale work, skipping publications less than 60 minutes
old. Daily training is scheduled at 00:43 UTC. Scheduling can be delayed or dropped
by the hosting service, so these free services provide no exact-time SLA;
the dashboard's freshness indicator makes delays visible. The architecture runs
on managed Hopsworks, GitHub Actions and Streamlit services with no always-on
user-managed server.
Every training publication now includes matching CSVs, regenerated figures, fit
diagnostics and metadata. The dashboard separates latest station observations
from forecasts and flags large AQI drops for inspection without altering predictions.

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

- [Corrected hourly run](https://github.com/Wajdan126/agentweather-lahore/actions/runs/52655732105)
  completed ingestion, Feature Store readback, inference, four agents, champion
  SHAP, packet validation, audit submission and publication.
- [Corrected daily run](https://github.com/Wajdan126/agentweather-lahore/actions/runs/52655942248)
  completed fresh Feature Store training, all model-family evaluation, validation
  and publication. It retained registry version 7 because the new candidate did
  not pass the matched-window improvement gate (`promoted: false`).
- A subsequent direct readback detected and repaired one asynchronous ledger
  materialization failure caused by the free-tier CPU quota. Uploads now wait
  sequentially, and the hourly workflow includes a persisted-audit verification
  step rather than accepting queued writes as completed storage.
- [Feature Store readback evidence](feature_store_verification.json) confirms
  192 persisted forecasts, full 873-character prompts, response records up to
  14,531 characters, and the saved checkpoint. A subsequent invocation restored
  the graph state from that ledger successfully.

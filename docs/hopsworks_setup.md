# Hopsworks setup

Step 3 stores the Lahore observations and engineered features in Hopsworks.

The upload uses version-2 offline Hudi feature groups. Use a Linux runtime or the
manual `Hopsworks Feature Upload` workflow included in the repository. The API
key is stored as the `HOPSWORKS_API_KEY` GitHub Actions secret and is never
committed.

## Required account configuration

1. Create a Hopsworks Serverless account and project.
2. In user settings, create or edit an API key with these scopes:
   `FEATURESTORE`, `PROJECT`, `JOB`, `KAFKA`, `DATASET_VIEW`,
   `DATASET_CREATE`, and `MODELREGISTRY`.

   `DATASET_CREATE` is required because Hopsworks stores model artifacts under
   the project `Models` dataset. `DATASET_VIEW` lets the client inspect that
   dataset, and `MODELREGISTRY` permits model registration. If the project has
   no `Models` dataset yet, the upload step creates it before registering the
   champion bundle. The Hopsworks API key editor may display these scopes in
   uppercase.
3. Add the project and key to the local `.env` file:

   ```env
   HOPSWORKS_PROJECT=your_project_name
   HOPSWORKS_API_KEY=your_api_key
   HOPSWORKS_HOST=eu-west.cloud.hopsworks.ai
   ```

   Use the endpoint hostname shown by your Hopsworks instance, without `https://`.
   This project's instance is `eu-west.cloud.hopsworks.ai`.

## Validate locally

```powershell
python scripts/upload_hopsworks.py --dry-run
```

## Upload

Install the SDK version that matches the Hopsworks deployment, then run:

```powershell
python -m pip install -r ci/requirements-full.txt
python scripts/refresh_live_features.py
python scripts/upload_hopsworks.py
```

The upload uses the Python engine and creates or upserts four groups:

- `lahore_observations` v2: offline hourly observations.
- `lahore_engineered_features` v2: offline inference history.
- `lahore_training_features` v2: offline features and 24-hour labels.
- `lahore_live_api_records` Hudi v2: normalized source payloads and collection times,
  with the optional Hudi metadata index disabled at creation. Legacy v1 is retained
  as migration recovery input after an internal metadata-index failure.

The three v2 groups use `city`/`timestamp_utc` keys and `timestamp_utc` event time.
The raw-payload group uses `city`/`source` keys with source-hour event time.
The original Delta v1 groups are retained; creation settings cannot change their
saved format. Each group is upserted in an isolated client process, with bounded
retries for transient connection failures and automatic statistics disabled.
Readback checks both timestamps and values. Inference uses these persisted Hudi
features and the latest promoted model from the registry.

The uploader disables the optional Hudi metadata index for both new and existing
groups. Existing materialization jobs use a verified per-execution JSON resource
with `hoodie.metadata.enable=false`; their original resource and registered job
definition remain intact. Creation-only insert options do not update an existing
job, which is why this explicit per-execution configuration is necessary.


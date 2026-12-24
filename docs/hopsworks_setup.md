# Hopsworks setup

Step 3 stores the Lahore observations and engineered features in Hopsworks.

The upload uses Delta feature groups. Run it locally on Linux, or use the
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
   HOPSWORKS_HOST=
   ```

   Leave `HOPSWORKS_HOST` empty for Hopsworks Serverless. Set it only for a
   custom Hopsworks deployment.

## Validate locally

```powershell
python scripts/upload_hopsworks.py --dry-run
```

## Upload

Install the SDK version that matches the Hopsworks deployment, then run:

```powershell
pip install "hopsworks[python]"
python scripts/upload_hopsworks.py
```

The upload uses the Python engine and creates or upserts three groups:

- `lahore_observations` v1: online and offline hourly observations.
- `lahore_engineered_features` v1: online and offline inference features.
- `lahore_training_features` v1: offline features and 24-hour labels.

All groups use `city` as their primary key and `timestamp_utc` as event time.
Repeated uploads are safe because the operation is an upsert.


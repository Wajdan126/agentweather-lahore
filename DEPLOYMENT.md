# Dashboard deployment

The dashboard entry point is `app.py` and is ready for Streamlit Community
Cloud. The repository includes a tracked `data/processed/dashboard_snapshot`
so a fresh deployment displays the reviewed Lahore forecast even before the
first scheduled pipeline run. When generated artifacts are present locally,
the dashboard automatically prefers those newer files.

In Streamlit Community Cloud, select this repository, branch `main`, and file
`app.py`. Keep the app public only if the repository and displayed data are
appropriate for public access. No API keys are required by the static dashboard
snapshot. Live Hopsworks credentials should be configured as deployment
secrets only after the runtime integration is enabled.

The root `requirements.txt` intentionally contains only the dashboard runtime
dependencies. The full ML and Hopsworks stack remains in
`ci/requirements-full.txt`, which is used by CI and local training workflows.

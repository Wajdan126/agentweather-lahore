# Dashboard deployment

The dashboard entry point is `app.py` and is ready for Streamlit Community
Cloud. The repository includes a tracked `data/processed/dashboard_snapshot`
so a fresh deployment has a fallback. The app reads the latest atomic
`dashboard_data.json` packet directly from the public repository with a 60-second
cache. It never prefers an old local artifact over a successfully fetched packet.
The Refresh button clears the cache; a stale-data warning identifies delayed jobs.

In Streamlit Community Cloud, select this repository, branch `main`, and file
`app.py`. Keep the app public only if the repository and displayed data are
appropriate for public access. No API keys are required by the static dashboard
snapshot. Hopsworks credentials belong in GitHub Actions secrets: cloud workflows
perform ingestion/training/inference and publish an atomic packet for the app.
No database credentials are required in Streamlit.

The root `requirements.txt` intentionally contains only the dashboard runtime
dependencies. The full ML and Hopsworks stack remains in
`ci/requirements-full.txt`, which is used by CI and local training workflows.

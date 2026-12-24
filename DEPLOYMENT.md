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

`runtime.txt` pins Streamlit Cloud to Python 3.12, matching the project's
scikit-learn and statsmodels wheels.

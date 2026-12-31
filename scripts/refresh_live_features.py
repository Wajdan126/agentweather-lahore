"""Merge retained live API readings with hourly supplemental historical data."""
from __future__ import annotations
import json
import sys
from datetime import timedelta
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentweather.backfill import run_backfill
from agentweather.config import Settings
from agentweather.ingestion import fetch_openweather, fetch_aqicn, IngestionError
from agentweather.features import engineer_features, impute_hourly, split_training_and_forecast
from agentweather.fusion import fuse_live_readings
from agentweather.provenance import code_revision

def main():
    now = pd.Timestamp.now(tz="UTC").floor("h")
    settings = Settings.from_env()
    snapshot = ROOT / "data/processed/dashboard_snapshot"
    snapshot.mkdir(parents=True, exist_ok=True)
    path = snapshot / "live_history.json"
    history = json.loads(path.read_text()) if path.exists() else []
    status = {}
    for source, fetch in (("openweather", fetch_openweather), ("aqicn", fetch_aqicn)):
        try:
            payload = fetch(settings)
            stamp = pd.Timestamp(payload.get("source_timestamp_utc", payload.get("source_timestamp_local")))
            if pd.isna(stamp):
                raise IngestionError(f'{source} returned an invalid observation timestamp')
            if stamp.tzinfo is None:
                stamp = stamp.tz_localize(settings.timezone)
            stamp = stamp.tz_convert("UTC").floor("h")
            if abs((now-stamp).total_seconds()) > 6*3600:
                raise IngestionError(f"{source} reading is more than 6 hours from collection time")
            history.append({"source": source, "timestamp_utc": stamp.isoformat(),
                            "collected_at_utc": pd.Timestamp.now(tz="UTC").isoformat(), "payload": payload})
            status[source] = "success"
        except (IngestionError,ValueError,TypeError) as exc:
            status[source] = str(exc)
    history = [r for r in history if pd.Timestamp(r["timestamp_utc"]) >= now-pd.Timedelta(days=90)]
    history = list({(r["source"], r["timestamp_utc"]): r for r in history}.values())
    path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    cache=ROOT/'data/processed/observation_history.csv'
    artifacts = run_backfill(settings, (now-timedelta(days=90)).date(), now.date(),
        history_frame=pd.read_csv(cache) if cache.exists() else None)
    frame = pd.read_csv(artifacts.raw_path)
    original_flags=frame[['timestamp_utc',*[c for c in frame if c.endswith('_was_missing')]]].copy()
    original_flags['timestamp_utc']=pd.to_datetime(original_flags.timestamp_utc,utc=True)
    original_flags=original_flags.set_index('timestamp_utc')
    # Recreate missingness flags; exclude hours that have not happened yet.
    frame = frame[[c for c in frame if not c.endswith("_was_missing")]]
    frame["timestamp_utc"] = pd.to_datetime(frame.timestamp_utc, utc=True)
    frame = frame.loc[frame.timestamp_utc <= now].set_index("timestamp_utc")
    frame, overrides = fuse_live_readings(frame.reset_index(), history)
    for metric in overrides:
        original_flags.loc[overrides.index[overrides[metric]], f'{metric}_was_missing'] = 0
    frame = impute_hourly(frame)
    for column in original_flags:
        frame[column]=original_flags.loc[frame.timestamp_utc,column].to_numpy(dtype='int8')
    featured = engineer_features(frame)
    train, inference = split_training_and_forecast(featured)
    frame.to_csv(artifacts.raw_path, index=False)
    featured.to_csv(artifacts.featured_path, index=False)
    train.to_csv(artifacts.training_path, index=False)
    inference.to_csv(artifacts.forecast_path, index=False)
    featured.to_csv("data/processed/latest_features.csv", index=False)
    metadata=json.loads(artifacts.metadata_path.read_text(encoding='utf-8'))
    metadata['rows']={'raw':len(frame),'featured':len(featured),'training':len(train),'forecast_input':len(inference)}
    metadata['data_cutoff_utc']=now.isoformat()
    metadata['live_source_carry_hours']=6
    artifacts.metadata_path.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    status.update({"latest_observation_utc": now.isoformat(), "live_records":len(history),
                   "code_revision":code_revision(),
                   "priority":"Recent OpenWeather/AQICN readings carry forward causally for at most 6 hours; then supplemental estimates",
                   "station_carry_forward_hours":6,
                   "latest_source_times":{source:max((r['timestamp_utc'] for r in history if r['source']==source),default=None) for source in ('openweather','aqicn')},
                   "historical_kind":"Archived forecasts and CAMS model estimates, not station ground truth"})
    (snapshot/"data_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))
if __name__ == "__main__":
    main()

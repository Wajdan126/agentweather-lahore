"""Fetch inference history from the Feature Store after hourly upload."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentweather.hopsworks_store import HopsworksConfig, _login, validate_readback, FEATURE_GROUP_VERSION
project=_login(HopsworksConfig.from_env())
store=project.get_feature_store()
frame=store.get_feature_group(name='lahore_engineered_features',version=FEATURE_GROUP_VERSION).select_all().read()
frame=frame.drop(columns=['city'],errors='ignore')
frame['timestamp_utc']=pd.to_datetime(frame.timestamp_utc,utc=True)
frame=frame.sort_values('timestamp_utc').drop_duplicates('timestamp_utc',keep='last')
local=pd.read_csv('data/processed/latest_features.csv')
local['timestamp_utc']=pd.to_datetime(local.timestamp_utc,utc=True)
complete=local.drop(columns=[c for c in local if c.startswith('target_')]).dropna()
frame=frame.loc[frame.timestamp_utc.between(complete.timestamp_utc.min(),complete.timestamp_utc.max())]
validate_readback(frame,complete)
frame.to_csv('data/processed/features_from_store.csv',index=False)
expected=pd.read_csv('data/processed/latest_features.csv').timestamp_utc.iloc[-1]
if frame.timestamp_utc.max()!=pd.Timestamp(expected):
    raise RuntimeError('Feature Store history has not caught up with the live upload')
print(f'Read {len(frame)} rows from Hopsworks through {frame.timestamp_utc.max()}')
import json
for ledger_version in (3, 2):
  try:
    ledger_group=store.get_feature_group(name='lahore_forecast_ledger',version=ledger_version)
    ledger=ledger_group.select_all().read() if ledger_group is not None else pd.DataFrame()
    saved=ledger.loc[ledger.state_snapshot.fillna('').ne('')].sort_values('issued_at_utc') if not ledger.empty else pd.DataFrame()
    if not saved.empty:
        # The ledger is authoritative; the committed checkpoint is a bootstrap cache.
        state=max((json.loads(value) for value in saved.state_snapshot),key=lambda value:value['last_run_utc'])
        Path('data/processed/dashboard_snapshot/state.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
        print('Restored prior graph state from Hopsworks Forecast Ledger')
        break
    else:
        print('Forecast Ledger v2 will be initialized by this run')
  except Exception as exc:
    message=str(exc).lower()
    if any(word in message for word in ['not found','does not exist','could not find']):
        print(f'Forecast Ledger v{ledger_version} not initialized yet')
    else:
        raise

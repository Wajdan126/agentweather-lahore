import json
import numpy as np
import pandas as pd
from agentweather.agents import run_agent_graph, METRICS, alert_agent
from agentweather.evaluation import score
from agentweather.features import impute_hourly

def sample_forecast():
    frame=pd.DataFrame({'issued_at_utc':pd.Timestamp('2026-12-30T00:00Z'),
                        'forecast_for_utc':pd.date_range('2026-12-30T01:00Z',periods=24,freq='h')})
    for m in METRICS: frame[m]=1.0
    return frame

def test_real_graph_preserves_model_errors_and_restores_state(tmp_path,monkeypatch):
    monkeypatch.delenv('GROQ_API_KEY',raising=False)
    checkpoint=tmp_path/'state.json'
    first=run_agent_graph(sample_forecast(),output_dir=tmp_path/'first',checkpoint_path=checkpoint,
                          validation_metrics={'aqi':1},recent_errors={'aqi':2})
    assert first.retrain_requested
    events=[json.loads(x) for x in (tmp_path/'first/drift_log.jsonl').read_text().splitlines()]
    assert events[0]['drift_type']=='model'
    second=run_agent_graph(sample_forecast(),output_dir=tmp_path/'second',checkpoint_path=checkpoint)
    assert json.loads(checkpoint.read_text())['previous_run_utc']
    assert (tmp_path/'second/agent_calls.jsonl').read_text().count('\n')==4
    ledger=[json.loads(x) for x in (tmp_path/'second/forecast_ledger.jsonl').read_text().splitlines()]
    assert json.loads(ledger[-1]['state_snapshot'])['previous_run_utc']

def test_imputation_cannot_observe_future():
    frame=pd.DataFrame({'timestamp_utc':pd.date_range('2026-01-01',periods=8,freq='h',tz='UTC')})
    for m in METRICS: frame[m]=[1,np.nan,np.nan,4,5,6,7,8]
    before=impute_hourly(frame.iloc[:4])
    altered=frame.copy(); altered.loc[3:,list(METRICS)]=999
    after=impute_hourly(altered)
    pd.testing.assert_frame_equal(before.iloc[:3],after.iloc[:3])

def test_circular_wind_error():
    result=score(np.array([359.,1.]),np.array([1.,359.]),'wind_direction_deg')
    assert result['mae']==2

def test_alert_advice_and_boundary_for_every_hazard_category():
    forecast=sample_forecast()
    for m,v in {'aqi':201,'temperature_c':41,'precipitation_mm':25,'precipitation_probability_pct':70,'humidity_pct':85,'uv_index':8,'wind_speed_mps':15}.items():
        forecast.loc[0,m]=v
    alerts=alert_agent({'forecast':forecast})['alerts']
    assert {a['metric'] for a in alerts}=={'aqi','temperature_c','precipitation_mm','precipitation_probability_pct','humidity_pct','uv_index','wind_speed_mps'}
    for a in alerts:
        assert a['advice_general_public']!=a['advice_sensitive_groups']!=a['advice_outdoor_workers']

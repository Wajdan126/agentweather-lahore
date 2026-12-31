"""Fail clearly if a published dashboard packet violates the submission contract."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentweather.agents import report_quality_issues

def verify(path='data/processed/dashboard_snapshot/dashboard_data.json'):
    packet=json.loads(Path(path).read_text(encoding='utf-8'))
    metrics={'aqi','temperature_c','precipitation_mm','precipitation_probability_pct','humidity_pct','uv_index','wind_speed_mps','wind_direction_deg'}
    frame=pd.DataFrame(packet['forecast'])
    assert len(frame)==24, 'Need exactly 24 forecast rows'
    assert set(packet['champions'])==metrics
    assert np.isfinite(frame[list(metrics)].to_numpy(float)).all()
    times=pd.to_datetime(frame.forecast_for_utc,utc=True)
    origin=pd.to_datetime(frame.issued_at_utc,utc=True)
    assert origin.nunique()==1
    assert times.tolist()==list(pd.date_range(origin.iloc[0]+pd.Timedelta(hours=1),periods=24,freq='h'))
    assert (pd.Timestamp.now(tz='UTC')-origin.iloc[0]).total_seconds()<3*3600, 'Forecast is stale'
    assert pd.Timestamp.now(tz='UTC')>=origin.iloc[0], 'Forecast origin cannot be in the future'
    assert len(packet.get('model_bundle',{}).get('id',''))==64, 'Missing production bundle identity'
    assert packet.get('report_context',{}).get('issued_at_utc')==frame.issued_at_utc.iloc[0], 'Report context is outdated'
    assert {'forecast','alert','weather_report','drift'}.issubset({r['agent'] for r in packet['agent_calls']})
    for metric in metrics:
        explanation=packet['explanations'][metric]
        assert explanation['method']=='SHAP'
        assert explanation['model']==packet['champions'][metric]
        value=explanation['base_value']+sum(r['shap_value'] for r in explanation['contributions'])
        assert abs(value-explanation['raw_prediction'])<1e-5
        displayed=explanation['raw_prediction']
        if metric in {'aqi','precipitation_mm','uv_index','wind_speed_mps'}: displayed=max(0,displayed)
        if metric in {'humidity_pct','precipitation_probability_pct'}: displayed=min(100,max(0,displayed))
        if metric=='wind_direction_deg': displayed%=360
        assert np.isclose(displayed,float(frame[metric].iloc[-1]),rtol=1e-4,atol=1e-4), f'SHAP does not explain the served champion output for {metric}'
    assert {'Naive_24h','Ridge','RandomForest','SARIMAX','LSTM'}.issubset({r['model'] for r in packet['model_metrics']})
    assert packet['protocol']['purge_hours']==24
    assert packet['report'] and packet['eda']['history']
    assert not report_quality_issues(frame,packet['report']), 'Weather report failed factual coverage/severity checks'
    print(f'Submission packet passed: {len(frame)} hours, {len(metrics)} outputs, genuine champion SHAP and five model comparisons. Origin: {origin.iloc[0]}')
if __name__=='__main__': verify()

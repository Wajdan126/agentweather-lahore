import json
import os
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timezone
from unittest.mock import MagicMock
import numpy as np
import pandas as pd
import pytest
from agentweather.agents import _groq_report, run_agent_graph, METRICS
from agentweather.fusion import fuse_live_readings
from agentweather.monitoring import recent_forecast_errors
from scripts.check_freshness import needs_refresh


def test_shap_serialization_preserves_additivity_with_float32_cancellation():
    from types import SimpleNamespace
    from agentweather.explanations import serialize_explanation
    values=np.array([[100000,.01,-100000]],dtype=np.float32)
    raw=SimpleNamespace(values=values,base_values=np.array([1.0],dtype=np.float32))
    result=serialize_explanation('Ridge',raw,['a','b','c'])
    serialized=result['base_value']+sum(row['shap_value'] for row in result['contributions'])
    assert abs(serialized-result['raw_prediction'])<1e-10
    assert abs(result['raw_prediction']-1.01)<1e-8


def test_evidence_hash_accepts_git_line_endings_but_rejects_changed_values(tmp_path):
    from agentweather.provenance import evidence_digest
    path=tmp_path/'scores.csv'
    path.write_bytes(b'metric,rmse\naqi,42\n')
    original=evidence_digest(path)
    path.write_bytes(b'metric,rmse\r\naqi,42\r\n')
    assert evidence_digest(path)==original
    path.write_bytes(b'metric,rmse\r\naqi,43\r\n')
    assert evidence_digest(path)!=original


@pytest.mark.parametrize('payload', [{}, {'choices':[]}, {'choices':None},
    {'choices':[{'message':{'content':None}}]}, {'choices':[{'message':{'content':12}}]},
    {'choices':[None]}, {'choices':[{'message':{'content':''}}]}])
def test_malformed_groq_always_falls_back_and_persists_failure(payload, tmp_path, monkeypatch):
    monkeypatch.setenv('GROQ_API_KEY', 'test-dummy')
    reply = MagicMock()
    reply.__enter__.return_value.read.return_value = json.dumps(payload).encode()
    monkeypatch.setattr('urllib.request.urlopen', lambda *a, **kw: reply)
    frame = pd.DataFrame({'issued_at_utc':pd.Timestamp('2026-12-30T00:00Z'),
                          'forecast_for_utc':pd.date_range('2026-12-30T01:00Z',periods=24,freq='h')})
    for metric in METRICS:
        frame[metric] = 1.
    run_agent_graph(frame, output_dir=tmp_path)
    calls = [json.loads(line) for line in (tmp_path/'agent_calls.jsonl').read_text().splitlines()]
    report = next(row for row in calls if row['agent'] == 'weather_report')
    assert report['llm_status'] == 'failed'
    assert 'Lahore weather report' in report['response']
    assert len((tmp_path/'failure_log.jsonl').read_text().splitlines()) == 1
    assert len(calls) == 4


def test_failed_forecast_is_durable_without_overwriting_last_checkpoint(tmp_path):
    checkpoint = tmp_path/'state.json'
    checkpoint.write_text('{"last_run_utc":"2026-12-29T00:00Z"}')
    def fail():
        raise ValueError('Simulated inference failure')
    with pytest.raises(RuntimeError, match='Simulated inference failure'):
        run_agent_graph(None, forecast_builder=fail, output_dir=tmp_path)
    assert json.loads(checkpoint.read_text())['last_run_utc'] == '2026-12-29T00:00Z'
    for name in ('agent_calls','failure_log'):
        rows = [json.loads(line) for line in (tmp_path/f'{name}.jsonl').read_text().splitlines()]
        assert len(rows) == 1 and rows[0]['status'] == 'failed'


def test_report_refreshes_when_window_or_alert_values_change(tmp_path, monkeypatch):
    calls = []
    def report(prompt, fallback):
        calls.append(prompt)
        return fallback, {'provider':'groq','status':'success','prompt':prompt,'response':fallback}
    monkeypatch.setattr('agentweather.agents._groq_report', report)
    frame = pd.DataFrame({'issued_at_utc':pd.Timestamp('2026-12-30T00:00Z'),
                          'forecast_for_utc':pd.date_range('2026-12-30T01:00Z',periods=24,freq='h')})
    for metric in METRICS:
        frame[metric] = 1.
    frame['aqi'] = 180.
    checkpoint = tmp_path/'checkpoint.json'
    run_agent_graph(frame, output_dir=tmp_path/'first', checkpoint_path=checkpoint)
    run_agent_graph(frame, output_dir=tmp_path/'identical', checkpoint_path=checkpoint)
    assert len(calls) == 1
    changed = frame.copy(); changed['aqi'] = 190.
    run_agent_graph(changed, output_dir=tmp_path/'new_values', checkpoint_path=checkpoint)
    assert len(calls) == 2
    changed['issued_at_utc'] += pd.Timedelta(hours=1)
    changed['forecast_for_utc'] += pd.Timedelta(hours=1)
    run_agent_graph(changed, output_dir=tmp_path/'new_window', checkpoint_path=checkpoint)
    assert len(calls) == 3


def test_source_priority_carries_recent_station_causally_and_expires():
    frame = pd.DataFrame({'timestamp_utc':pd.date_range('2026-12-30', periods=10,freq='h',tz='UTC'), 'aqi':160.})
    record = {'source':'aqicn','timestamp_utc':'2026-12-30T01:00Z','payload':{'aqi':314.}}
    fused, _ = fuse_live_readings(frame,[record])
    assert fused.aqi.tolist() == [160.,314.,314.,314.,314.,314.,314.,314.,160.,160.]
    newer = {'source':'aqicn','timestamp_utc':'2026-12-30T03:00Z','payload':{'aqi':200.}}
    updated, _ = fuse_live_readings(frame,[newer,record])
    assert updated.aqi.iloc[:3].tolist() == fused.aqi.iloc[:3].tolist()
    assert updated.aqi.iloc[3:].eq(200.).all()


@pytest.mark.parametrize('aqi,severity',[(100,None),(101,'sensitive'),(150,'sensitive'),(151,'high'),
    (200,'high'),(201,'very_high'),(300,'very_high'),(301,'hazardous'),(445,'hazardous')])
def test_us_aqi_boundaries_have_one_highest_severity_per_hour(aqi,severity):
    from agentweather.agents import alert_agent
    frame=pd.DataFrame({'forecast_for_utc':[pd.Timestamp('2026-12-31T01:00Z')]})
    for metric in METRICS: frame[metric]=1.
    frame['aqi']=aqi
    alerts=alert_agent({'forecast':frame})['alerts']
    assert len(alerts)==(0 if severity is None else 1)
    if severity:
        assert alerts[0]['severity']==severity
        assert len({alerts[0][f'advice_{audience}'] for audience in ('general_public','sensitive_groups','outdoor_workers')})==3


def test_report_cannot_omit_hazardous_aqi_and_provider_response_is_audited(tmp_path,monkeypatch):
    def incomplete(prompt,fallback):
        return 'Pleasant weather with no alerts.',{'provider':'groq','status':'success','response':'Pleasant weather with no alerts.','prompt':prompt}
    monkeypatch.setattr('agentweather.agents._groq_report',incomplete)
    frame=pd.DataFrame({'issued_at_utc':pd.Timestamp('2026-12-31T00:00Z'),
                        'forecast_for_utc':pd.date_range('2026-12-31T01:00Z',periods=24,freq='h')})
    for metric in METRICS: frame[metric]=1.
    frame['aqi']=445.
    summary=run_agent_graph(frame,output_dir=tmp_path)
    assert 'hazardous' in summary.report.lower()
    calls=[json.loads(line) for line in (tmp_path/'agent_calls.jsonl').read_text().splitlines()]
    call=next(row for row in calls if row['agent']=='weather_report')
    assert call['llm_status']=='failed'
    assert call['response']=='Pleasant weather with no alerts.'
    assert 'quality check' in call['error']


def test_durable_history_recovers_failed_runs_without_replacing_newer_readings():
    from agentweather.fusion import merge_source_history
    old={'source':'aqicn','timestamp_utc':'2026-12-30T23:00Z','collected_at_utc':'2026-12-31T00:00Z','payload':{'aqi':329.}}
    newer={**old,'collected_at_utc':'2026-12-31T00:20Z','payload':{'aqi':445.}}
    missing={**old,'timestamp_utc':'2026-12-30T22:00Z'}
    merged=merge_source_history([old],[missing,newer])
    assert len(merged)==2
    assert merged[-1]['payload']['aqi']==445.
    assert merge_source_history([newer],[old])[-1]['payload']['aqi']==445.


def batch(issue, model='bundle-a', run='run-a', prediction=12, baseline=2):
    stamp = pd.Timestamp(issue)
    return pd.DataFrame([{'timestamp_utc':stamp+pd.Timedelta(hours=h),'issued_at_utc':stamp,
        'recorded_at_utc':stamp+pd.Timedelta(minutes=10), 'forecast':prediction, 'metric':'aqi',
        'lead_hours':h,'model_bundle_id':model,'model_version':model,'validation_rmse':baseline,'run_id':run}
        for h in range(1,25)])


@pytest.mark.parametrize('timestamp_unit',['ns','us'])
def test_monitoring_uses_complete_single_model_run_and_own_baseline(timestamp_unit):
    complete = batch('2026-12-29T00:00Z')
    incomplete = batch('2026-12-29T01:00Z',model='bundle-b',run='run-b',prediction=999,baseline=100).iloc[:23]
    ledger = pd.concat([complete,complete,incomplete], ignore_index=True)
    obs = pd.DataFrame({'timestamp_utc':pd.date_range('2026-12-29T01:00Z',periods=25,freq='h'), 'aqi':10.})
    for col in ('timestamp_utc','issued_at_utc','recorded_at_utc'):
        ledger[col]=ledger[col].astype(f'datetime64[{timestamp_unit}, UTC]')
    obs['timestamp_utc']=obs.timestamp_utc.astype(f'datetime64[{timestamp_unit}, UTC]')
    errors, status = recent_forecast_errors(ledger,obs,now='2026-12-30T02:00Z')
    assert errors == {'aqi':2.}
    details = status['per_metric']['aqi']
    assert details['model_bundle_id'] == 'bundle-a'
    assert details['validation_rmse'] == 2 and details['unique_hours'] == 24
    assert details['lead_hours'] == [1,24]
    # A forecast cannot be monitored before its final hour has an observation.
    errors, status = recent_forecast_errors(complete,obs,now='2026-12-29T23:00Z')
    assert errors == {} and status['status'] == 'insufficient_history'


def test_scheduler_guard_runs_stale_missing_future_and_manual_inputs():
    now = datetime(2026,12,30,12,47,tzinfo=timezone.utc)
    packet = {'forecast':[{'issued_at_utc':'2026-12-30T12:00:00+00:00'}]}
    assert not needs_refresh(packet, now)
    packet['forecast'][0]['issued_at_utc'] = '2026-12-30T11:00:00+00:00'
    assert needs_refresh(packet, now)
    packet['forecast'][0]['issued_at_utc'] = '2026-12-30T13:00:00+00:00'
    assert needs_refresh(packet, now)
    assert needs_refresh({}, now)


@pytest.mark.parametrize('legacy', [False, True])
def test_compact_statistical_artifact_preserves_configuration_and_updates(tmp_path, legacy):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from agentweather.model_training import forecast_sarimax_artifact
    endog = 150+np.sin(np.arange(80)/4)
    order = (1,0,1) if legacy else (1,0,0)
    params = np.array([.5,.8,.2,.1,2.]) if legacy else np.array([.5,.8,.1,2.])
    model = SARIMAX(endog,order=order,seasonal_order=(1,0,0,24),trend='c',
                    enforce_stationarity=not legacy,enforce_invertibility=not legacy).filter(params)
    expected = np.asarray(model.append([314.,314.],refit=False).forecast(24))
    path = tmp_path/'sarimax.npz'
    metadata = {} if legacy else {'order':order,'seasonal_order':(1,0,0,24),'constrained':True}
    np.savez(path,endog=endog,params=params,**metadata)
    actual = forecast_sarimax_artifact(path,24,np.array([314.,314.]))
    np.testing.assert_allclose(actual,expected,rtol=1e-8)


def test_pipeline_failure_handler_keeps_forecast_and_records_degraded_status(tmp_path):
    script = Path('scripts/record_pipeline_failure.py').resolve()
    snapshot = tmp_path/'data/processed/dashboard_snapshot/dashboard_data.json'
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text(json.dumps({'forecast':[{'aqi':180.}], 'report':'Existing report'}))
    env = {**os.environ,'PIPELINE_STEPS':json.dumps({'retraining':{'outcome':'failure'}})}
    subprocess.run([sys.executable,str(script),'--stage','drift_training'],cwd=tmp_path,env=env,check=True,capture_output=True)
    packet = json.loads(snapshot.read_text())
    assert packet['forecast'] == [{'aqi':180.}]
    assert packet['pipeline_status']['status'] == 'degraded'
    assert packet['pipeline_status']['failed_steps'] == ['retraining']
    assert len(packet['failure_log']) == 1


def test_readback_checks_values_even_when_latest_timestamp_matches():
    from agentweather.hopsworks_store import validate_readback
    expected=pd.DataFrame({'timestamp_utc':pd.date_range('2026-12-30',periods=3,freq='h',tz='UTC'), 'aqi':[314.,329.,329.]})
    validate_readback(expected.copy(),expected)
    stale=expected.copy(); stale.loc[1,'aqi']=160.
    with pytest.raises(ValueError,match='freshly uploaded values'):
        validate_readback(stale,expected)


def test_existing_groups_disable_async_statistics_before_next_write():
    from types import SimpleNamespace
    from agentweather.hopsworks_store import disable_background_statistics
    calls=[]
    group=SimpleNamespace(id=1,statistics_config=SimpleNamespace(enabled=True),
                          update_statistics_config=lambda:calls.append('persisted'))
    disable_background_statistics(group)
    assert group.statistics_config is False
    assert calls==['persisted']


def test_monitoring_bootstrap_supports_sdk_project_without_close(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from scripts import compute_recent_errors as script
    store=SimpleNamespace(get_feature_group=lambda **kwargs:None)
    project=SimpleNamespace(get_feature_store=lambda:store)
    monkeypatch.setattr(script,'_login',lambda config:project)
    assert script.compute_recent_errors(None,tmp_path/'errors.json')=={}
    assert json.loads((tmp_path/'errors.status.json').read_text())['status']=='insufficient_history'


def test_storage_retry_restarts_transient_failures_without_repeating_permanent_failures(tmp_path):
    from scripts.retry_command import run
    marker=tmp_path/'attempts.txt'
    code='from pathlib import Path; import sys; p=Path(sys.argv[1]); n=int(p.read_text()) if p.exists() else 0; p.write_text(str(n+1)); print("connection reset by peer" if n==0 else "success"); sys.exit(1 if n==0 else 0)'
    assert run([sys.executable,'-c',code,str(marker)],attempts=3,delay=0)==0
    assert marker.read_text()=='2'
    marker.unlink()
    permanent=code.replace('connection reset by peer','invalid schema')
    assert run([sys.executable,'-c',permanent,str(marker)],attempts=3,delay=0)==1
    assert marker.read_text()=='1'


def test_ingestion_timeout_and_missing_aqicn_payload_are_recoverable(monkeypatch):
    from agentweather import ingestion
    from agentweather.config import Settings
    def timeout(*args,**kwargs):
        raise TimeoutError('Simulated API outage')
    monkeypatch.setattr(ingestion,'urlopen',timeout)
    with pytest.raises(ingestion.IngestionError,match='connection failed'):
        ingestion._get_json('https://example.invalid',{})
    monkeypatch.setattr(ingestion,'_get_json',lambda *args,**kwargs:{'status':'ok'})
    settings=Settings(city_name='Lahore',latitude=31.5204,longitude=74.3587,timezone='Asia/Karachi',
                      aqicn_station_id='A541198',openweather_api_key='test',aqicn_api_token='test')
    with pytest.raises(ingestion.IngestionError,match='missing required fields'):
        ingestion.fetch_aqicn(settings)

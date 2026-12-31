import json
import pandas as pd
from agentweather.agents import METRICS,run_agent_graph,report_fact_lines,report_quality_issues


def forecast(aqi=253):
    frame=pd.DataFrame({'issued_at_utc':pd.Timestamp('2026-12-31T18:00Z'),
        'forecast_for_utc':pd.date_range('2026-12-31T19:00Z',periods=24,freq='h')})
    for metric in METRICS: frame[metric]=1.0
    frame['aqi']=float(aqi)
    return frame


def test_overstated_aqi_and_missing_wind_use_factual_fallback_and_preserve_response(tmp_path,monkeypatch):
    original='Forecast window: tomorrow. Temperature 12 C, rain 3% and 0.02 mm, UV 3, humidity 89%. AQI 253 is hazardous and very unhealthy.'
    monkeypatch.setattr('agentweather.agents._groq_report',lambda prompt,fallback:
        (original,{'provider':'groq','status':'success','prompt':prompt,'response':original}))
    run_agent_graph(forecast(),output_dir=tmp_path)
    report=(tmp_path/'weather_report.txt').read_text(encoding='utf-8')
    assert not report_quality_issues(forecast(),report)
    assert 'very unhealthy' in report and 'hazardous' not in report
    assert 'wind' in report and 'mm per hour' in report
    calls=[json.loads(line) for line in (tmp_path/'agent_calls.jsonl').read_text().splitlines()]
    call=next(row for row in calls if row['agent']=='weather_report')
    assert call['status']=='failed' and call['response']==original
    assert 'wind' in call['error'] and 'exceeds' in call['error']


def test_invalid_cached_report_is_rechecked_before_reuse(tmp_path,monkeypatch):
    calls=[]
    def provider(prompt,fallback):
        calls.append(prompt)
        return fallback,{'provider':'groq','status':'success','prompt':prompt,'response':fallback}
    monkeypatch.setattr('agentweather.agents._groq_report',provider)
    checkpoint=tmp_path/'state.json'
    run_agent_graph(forecast(),output_dir=tmp_path/'first',checkpoint_path=checkpoint)
    saved=json.loads(checkpoint.read_text())
    saved['report']='AQI 253 is hazardous.'
    checkpoint.write_text(json.dumps(saved))
    run_agent_graph(forecast(),output_dir=tmp_path/'second',checkpoint_path=checkpoint)
    assert len(calls)==2
    assert not report_quality_issues(forecast(),json.loads(checkpoint.read_text())['report'])


def test_factual_template_covers_all_metrics_and_moderate_aqi():
    frame=forecast(80)
    report=' '.join(report_fact_lines(frame,[]))
    assert not report_quality_issues(frame,report)
    assert 'moderate' in report and 'direction' in report and 'mm per hour' in report

"""Audit and repair report text against an already verified, unchanged forecast."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from agentweather.agents import report_quality_issues,report_fact_lines,_append_jsonl
from agentweather.hopsworks_store import HopsworksConfig,_login
from agentweather.observability import prepare_log_groups


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true')
    parser.add_argument('--resume',type=Path,help='Resume a retained review after a transient storage failure')
    args=parser.parse_args()
    destination=ROOT/'data/processed/dashboard_snapshot'
    path=destination/'dashboard_data.json'
    packet=json.loads(path.read_text(encoding='utf-8'))
    forecast=pd.DataFrame(packet['forecast'])
    began=time.perf_counter()
    issues=report_quality_issues(forecast,packet['report'])
    if not issues:
        print('Published report passed factual coverage and AQI-category validation')
        return
    print('Report quality findings: '+'; '.join(issues))
    if not args.apply:
        raise SystemExit(1)
    original=packet['report']
    replacement=' '.join(report_fact_lines(forecast,packet['alerts']))
    assert not report_quality_issues(forecast,replacement)
    stamp=pd.Timestamp.now(tz='UTC').isoformat()
    run_id='report_quality_review_'+uuid.uuid4().hex
    review={'status':'factual_fallback','reviewed_at_utc':stamp,'issues':issues,
            'original_report_sha256':hashlib.sha256(original.encode()).hexdigest()}
    row={'timestamp_utc':stamp,'agent':'weather_report_quality_review','status':'failed',
         'provider':'deterministic_quality_guard','model':'','latency_ms':round((time.perf_counter()-began)*1000,3),
         'prompt':'Validate published report against forecast context: '+json.dumps(packet['report_context']),
         'response':json.dumps({'original_report':original,'served_report':replacement,'issues':issues},ensure_ascii=False),
         'error':'Report quality check: '+'; '.join(issues)}
    state=json.loads((destination/'state.json').read_text(encoding='utf-8'))
    state.update(report=replacement,report_provider_status='failed',report_quality=review,
                 previous_run_utc=state.get('last_run_utc'),last_run_utc=stamp)
    metric='wind_direction_deg'
    baseline=next(r['rmse'] for r in packet['model_metrics'] if r['metric']==metric and r['model']==packet['champions'][metric])
    # A partial review cohort is a checkpoint revision, not a newly issued 24h
    # forecast. Error monitoring ignores incomplete cohorts; originals are kept.
    checkpoint={'timestamp_utc':forecast.forecast_for_utc.iloc[-1],
        'issued_at_utc':forecast.issued_at_utc.iloc[-1],'metric':metric,'forecast':float(forecast[metric].iloc[-1]),
        'run_id':run_id,'recorded_at_utc':stamp,'lead_hours':24,
        'model_bundle_id':packet['model_bundle']['id'],'model_version':packet['model_bundle']['registry_version'],
        'model_family':packet['champions'][metric],'validation_rmse':baseline,'state_snapshot':json.dumps(state)}
    logdir=ROOT/'artifacts'/run_id
    if args.resume:
        logdir=args.resume.resolve()
        if logdir.parent!=ROOT/'artifacts' or not logdir.name.startswith('report_quality_review_'):
            raise ValueError('Resume requires a retained project review directory')
        row=json.loads((logdir/'agent_calls.jsonl').read_text(encoding='utf-8').splitlines()[0])
        checkpoint=json.loads((logdir/'forecast_ledger.jsonl').read_text(encoding='utf-8').splitlines()[0])
        saved=json.loads(checkpoint['state_snapshot'])
        if (saved['report_signature']!=state['report_signature'] or
                checkpoint['model_bundle_id']!=packet['model_bundle']['id'] or
                saved['report_quality']['original_report_sha256']!=hashlib.sha256(original.encode()).hexdigest()):
            raise ValueError('Published forecast/report changed; create a new quality review')
        state=saved;review=state['report_quality'];replacement=state['report'];run_id=checkpoint['run_id']
    else:
        _append_jsonl(logdir/'agent_calls.jsonl',[row])
        _append_jsonl(logdir/'failure_log.jsonl',[row])
        _append_jsonl(logdir/'forecast_ledger.jsonl',[checkpoint])
    subprocess.run([sys.executable,str(ROOT/'scripts/upload_agent_logs.py'),'--log-dir',str(logdir),
                    '--manifest',str(logdir/'manifest.json')],cwd=ROOT,check=True)
    project=_login(HopsworksConfig.from_env());store=project.get_feature_store()
    evidence={'verified_at_utc':pd.Timestamp.now(tz='UTC').isoformat(),'run_id':run_id,'groups':{}}
    for expected in prepare_log_groups(logdir):
        if expected.frame.empty:
            continue
        version=3 if expected.name=='lahore_forecast_ledger' else 2
        persisted=store.get_feature_group(name=expected.name,version=version).select_all().read()
        matches=persisted.loc[persisted.event_id.isin(expected.frame.event_id)]
        assert set(matches.event_id)==set(expected.frame.event_id)
        for field in ('prompt','response','error','state_snapshot'):
            if field in expected.frame:
                assert matches.set_index('event_id')[field].to_dict()==expected.frame.set_index('event_id')[field].to_dict()
        evidence['groups'][expected.name]={'version':version,'verified_review_rows':len(matches)}
    # Publish local changes only after the correction and original response have
    # persisted. Forecast values, explanations and model identity stay intact.
    packet['report']=replacement
    packet['report_quality']=review
    packet['agent_calls'].append(row)
    packet['failure_log'].append(row)
    path.write_text(json.dumps(packet,indent=2,ensure_ascii=False),encoding='utf-8')
    (destination/'weather_report.txt').write_text(replacement+'\n',encoding='utf-8')
    for name in ('agent_calls','failure_log'):
        _append_jsonl(destination/f'{name}.jsonl',[row])
    (destination/'state.json').write_text(json.dumps(state,indent=2,ensure_ascii=False),encoding='utf-8')
    proof_path=ROOT/'docs/feature_store_verification.json'
    proof=json.loads(proof_path.read_text(encoding='utf-8'))
    proof['report_quality_review']=evidence
    proof_path.write_text(json.dumps(proof,indent=2),encoding='utf-8')
    print('Factual report correction, original provider response and checkpoint verified in Hopsworks')


if __name__=='__main__':
    main()

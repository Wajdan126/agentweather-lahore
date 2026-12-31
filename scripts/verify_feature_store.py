"""Read back this run's exact audit events, full strings and restorable checkpoint."""
import json
import sys
import os
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentweather.hopsworks_store import HopsworksConfig, _login, FEATURE_GROUP_VERSION
from agentweather.observability import prepare_log_groups
from agentweather.provenance import code_revision


def verify_source_records(raw, expected):
    actual={(row.source,pd.Timestamp(row.timestamp_utc)):row for row in raw.itertuples()}
    for row in expected:
        key=(row['source'],pd.Timestamp(row['timestamp_utc']))
        assert key in actual, f'Missing persisted source hour: {key}'
        stored=actual[key]
        assert json.loads(stored.payload)==row['payload'], f'Raw source payload differs: {key}'
        assert pd.Timestamp(stored.collected_at_utc)==pd.Timestamp(row['collected_at_utc']), f'Source collection time differs: {key}'
    return len(expected)


def main():
    project = _login(HopsworksConfig.from_env())
    try:
        store = project.get_feature_store()
        evidence = {'verified_at_utc':pd.Timestamp.now(tz='UTC').isoformat(), 'workflow_run_id':os.getenv('GITHUB_RUN_ID'),
                    'code_revision':code_revision(),'groups':{}}
        for expected in prepare_log_groups():
            version = 3 if expected.name == 'lahore_forecast_ledger' else 2
            if expected.frame.empty:
                evidence['groups'][expected.name] = {'version':version,'current_run_rows':0,'status':'no_events'}
                continue
            persisted = store.get_feature_group(name=expected.name, version=version).select_all().read()
            matches = persisted.loc[persisted.event_id.isin(expected.frame.event_id)].drop_duplicates('event_id')
            assert set(matches.event_id) == set(expected.frame.event_id), f'Missing current-run events: {expected.name}'
            evidence['groups'][expected.name] = {'version':version,'current_run_rows':len(matches),'persisted_rows':len(persisted)}
            if expected.name == 'lahore_agent_calls':
                actual = matches.set_index('event_id')
                for row in expected.frame.itertuples():
                    assert actual.loc[row.event_id,'prompt'] == row.prompt
                    assert actual.loc[row.event_id,'response'] == row.response
                evidence['max_prompt_characters'] = int(matches.prompt.str.len().max())
                evidence['max_response_characters'] = int(matches.response.str.len().max())
            if expected.name == 'lahore_forecast_ledger':
                assert matches.model_bundle_id.str.len().eq(64).all()
                assert matches.groupby('metric').timestamp_utc.nunique().eq(24).all()
                checkpoints = [json.loads(value) for value in matches.state_snapshot.fillna('') if value]
                assert checkpoints, 'Current run checkpoint did not persist'
                state = max(checkpoints,key=lambda value:value['last_run_utc'])
                evidence.update(ledger_checkpoint_utc=state['last_run_utc'],
                                ledger_previous_run_utc=state.get('previous_run_utc'), checkpoint_restorable=True)
        from agentweather.hopsworks_store import RAW_RECORD_GROUP_VERSION
        raw = store.get_feature_group(name='lahore_live_api_records',version=RAW_RECORD_GROUP_VERSION).select_all().read()
        source_rows=json.loads(Path('data/processed/dashboard_snapshot/live_history.json').read_text(encoding='utf-8'))
        count=verify_source_records(raw,source_rows)
        evidence['groups']['lahore_live_api_records'] = {'version':RAW_RECORD_GROUP_VERSION,'persisted_rows':len(raw),
            'matched_source_payloads':count}
        evidence['feature_storage'] = {}
        for name in ('lahore_observations','lahore_engineered_features','lahore_training_features'):
            group=store.get_feature_group(name=name,version=FEATURE_GROUP_VERSION)
            assert group.time_travel_format=='HUDI', f'{name} must use the verified Hudi backend'
            assert not group.statistics_config.enabled
            evidence['feature_storage'][name]={'version':FEATURE_GROUP_VERSION,'format':'HUDI','automatic_statistics':False}
        Path('docs/feature_store_verification.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
        print(json.dumps(evidence,indent=2))
    finally:
        close=getattr(project,'close',None)
        if callable(close):
            close()


if __name__ == '__main__':
    main()

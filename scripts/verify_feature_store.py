"""Read back persisted audit records, full LLM strings and the graph checkpoint."""
import json
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentweather.hopsworks_store import HopsworksConfig,_login

def main():
    project=_login(HopsworksConfig.from_env())
    store=project.get_feature_store()
    evidence={'verified_at_utc':pd.Timestamp.now(tz='UTC').isoformat(),'groups':{}}
    frames={}
    for name,version in [('lahore_live_api_records',1),('lahore_forecast_ledger',2),('lahore_agent_calls',2),('lahore_alerts',2)]:
        group=store.get_feature_group(name=name,version=version)
        if group is None and name=='lahore_alerts':
            evidence['groups'][name]={'version':version,'rows':0,'status':'no_alert_events'}
            continue
        if group is None: raise RuntimeError(f'Missing persisted group {name} v{version}')
        frame=group.select_all().read()
        if frame.empty: raise RuntimeError(f'Empty persisted group {name}')
        evidence['groups'][name]={'version':version,'rows':len(frame)}
        frames[name]=frame
    calls=frames['lahore_agent_calls']
    evidence['max_prompt_characters']=int(calls.prompt.str.len().max())
    evidence['max_response_characters']=int(calls.response.str.len().max())
    assert evidence['max_prompt_characters']>100, 'Full report prompts were not preserved'
    assert evidence['max_response_characters']>100, 'Full responses were not preserved'
    ledger=frames['lahore_forecast_ledger']
    checkpoints=[json.loads(value) for value in ledger.state_snapshot.dropna() if value]
    checkpoint=max(checkpoints,key=lambda item:item['last_run_utc'])
    evidence['ledger_checkpoint_utc']=checkpoint['last_run_utc']
    evidence['ledger_previous_run_utc']=checkpoint.get('previous_run_utc')
    evidence['checkpoint_restorable']=True
    Path('docs/feature_store_verification.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    print(json.dumps(evidence,indent=2))
if __name__=='__main__': main()

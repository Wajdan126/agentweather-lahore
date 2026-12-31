"""Recover durable source readings, including runs that failed before publication."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentweather.hopsworks_store import HopsworksConfig,_login
from agentweather.fusion import merge_source_history


def main():
    project=_login(HopsworksConfig.from_env())
    store=project.get_feature_store()
    try:
        group=store.get_feature_group(name='lahore_live_api_records',version=1)
    except Exception as exc:
        if any(word in str(exc).lower() for word in ('not found','does not exist','could not find')):
            print('First-run bootstrap: source record group is not initialized')
            return
        raise
    if group is None:
        print('First-run bootstrap: using the repository source cache')
        return
    frame=group.select_all().read()
    restored=[{'source':row.source,'timestamp_utc':row.timestamp_utc.isoformat(),
               'collected_at_utc':str(row.collected_at_utc),'payload':json.loads(row.payload)}
              for row in frame.itertuples()]
    path=Path('data/processed/dashboard_snapshot/live_history.json')
    cached=json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    merged=merge_source_history(cached,restored)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(merged,indent=2),encoding='utf-8')
    print(f'Restored {len(restored)} durable source records; {len(merged)} merged source hours')


if __name__=='__main__':
    main()

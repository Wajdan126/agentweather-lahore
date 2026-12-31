"""Recover durable source readings, including runs that failed before publication."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agentweather.hopsworks_store import HopsworksConfig,_login,RAW_RECORD_GROUP_VERSION,FEATURE_GROUP_VERSION
from agentweather.fusion import merge_source_history


def restore_records(store):
    for version in (RAW_RECORD_GROUP_VERSION, 1):
        try:
            group=store.get_feature_group(name='lahore_live_api_records',version=version)
        except Exception as exc:
            if any(word in str(exc).lower() for word in ('not found','does not exist','could not find')):
                continue
            raise
        if group is None:
            continue
        frame=group.select_all().read()
        return [{'source':row.source,'timestamp_utc':row.timestamp_utc.isoformat(),
               'collected_at_utc':str(row.collected_at_utc),'payload':json.loads(row.payload)}
              for row in frame.itertuples()]
    return []


def main():
    project=_login(HopsworksConfig.from_env())
    restored=restore_records(project.get_feature_store())
    path=Path('data/processed/dashboard_snapshot/live_history.json')
    cached=json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    merged=merge_source_history(cached,restored)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(merged,indent=2),encoding='utf-8')
    print(f'Restored {len(restored)} durable source records; {len(merged)} merged source hours')
    try:
        group=project.get_feature_store().get_feature_group(name='lahore_observations',version=FEATURE_GROUP_VERSION)
    except Exception as exc:
        if any(word in str(exc).lower() for word in ('not found','does not exist','could not find')):
            group=None
        else:
            raise
    if group is not None:
        frame=group.select_all().read().drop(columns=['city'],errors='ignore')
        frame.to_csv('data/processed/observation_history.csv',index=False)
        print(f'Restored {len(frame)} persisted observation hours for incremental historical refresh')


if __name__=='__main__':
    main()

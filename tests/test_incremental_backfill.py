from datetime import date
import json
import pandas as pd
from agentweather import backfill
from agentweather.config import Settings


SETTINGS=Settings('Lahore',31.5204,74.3587,'Asia/Karachi','A541198','test','test')
START=date(2026,12,1)
END=date(2026,12,31)


def sources(monkeypatch):
    calls=[]
    def fetch(kind,mapping,start,end):
        calls.append((kind,start,end))
        stamps=pd.date_range(pd.Timestamp(start,tz='UTC'),pd.Timestamp(end,tz='UTC')+pd.Timedelta(hours=23),freq='h')
        return pd.DataFrame({'timestamp_utc':stamps,**{c:10.0 for c in mapping.values()}})
    monkeypatch.setattr(backfill,'fetch_historical_weather',lambda s,a,b:fetch('weather',backfill.WEATHER_VARIABLES,a,b))
    monkeypatch.setattr(backfill,'fetch_historical_air_quality',lambda s,a,b:fetch('air',backfill.AIR_QUALITY_VARIABLES,a,b))
    return calls


def cache():
    stamps=pd.date_range('2026-12-01','2026-12-31 23:00',freq='h',tz='UTC')
    columns=[*backfill.WEATHER_VARIABLES.values(),*backfill.AIR_QUALITY_VARIABLES.values()]
    frame=pd.DataFrame({'timestamp_utc':stamps,**{c:20.0 for c in columns}})
    frame['aqi_was_missing']=0
    # Recent cached rows must be refreshed, not accidentally retained.
    frame.loc[frame.timestamp_utc>=pd.Timestamp('2026-12-29',tz='UTC'),'aqi']=999.0
    return frame


def test_complete_history_fetches_three_days_and_preserves_full_training_span(monkeypatch,tmp_path):
    calls=sources(monkeypatch)
    result=backfill.run_backfill(SETTINGS,START,END,tmp_path,history_frame=cache())
    assert calls==[('weather',date(2026,12,29),END),('air',date(2026,12,29),END)]
    raw=pd.read_csv(result.raw_path)
    assert len(raw)==31*24
    assert raw.aqi.iloc[0]==20 and raw.aqi.iloc[-1]==10
    meta=json.loads(result.metadata_path.read_text())
    assert meta['historical_refresh']['cached_prefix_rows']==28*24
    assert len(pd.read_csv(result.forecast_path))==24


def test_gapped_cache_falls_back_to_full_backfill(monkeypatch,tmp_path):
    calls=sources(monkeypatch)
    result=backfill.run_backfill(SETTINGS,START,END,tmp_path,history_frame=cache().drop(index=10))
    assert all(start==START for _,start,_ in calls)
    assert json.loads(result.metadata_path.read_text())['historical_refresh']['cached_prefix_rows']==0


def test_cached_missingness_flags_remain_auditable(monkeypatch,tmp_path):
    sources(monkeypatch)
    history=cache()
    history.loc[10,'aqi_was_missing']=1
    result=backfill.run_backfill(SETTINGS,START,END,tmp_path,history_frame=history)
    raw=pd.read_csv(result.raw_path)
    assert raw.aqi.iloc[10]==20
    assert raw.aqi_was_missing.iloc[10]==1

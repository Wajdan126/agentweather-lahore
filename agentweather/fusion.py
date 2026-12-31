"""Causal source priority, retaining a recent station value before model estimates."""
import pandas as pd


LIVE_MAPPING = {'temperature_c':'temperature_c', 'humidity_pct':'humidity_pct',
                'wind_speed_mps':'wind_speed_mps', 'wind_direction_deg':'wind_direction_deg',
                'precipitation_mm_1h':'precipitation_mm', 'aqi':'aqi'}


def merge_source_history(*collections):
    """Preserve all source hours and the most recently collected version of each hour."""
    merged={}
    for rows in collections:
        for row in rows:
            key=(row['source'],pd.Timestamp(row['timestamp_utc']).isoformat())
            previous=merged.get(key)
            if previous is None or pd.Timestamp(row['collected_at_utc'])>=pd.Timestamp(previous['collected_at_utc']):
                merged[key]=row
    return sorted(merged.values(),key=lambda row:(pd.Timestamp(row['timestamp_utc']),row['source']))


def fuse_live_readings(supplemental, history, *, max_carry_hours=6):
    frame = supplemental.copy()
    frame['timestamp_utc'] = pd.to_datetime(frame.timestamp_utc, utc=True)
    frame = frame.set_index('timestamp_utc').sort_index()
    overrides = pd.DataFrame(False, index=frame.index, columns=list(LIVE_MAPPING.values()))
    # Older records are applied first; a newer reading always supersedes a carried one.
    for record in sorted(history, key=lambda r: pd.Timestamp(r['timestamp_utc'])):
        stamp = pd.Timestamp(record['timestamp_utc'])
        hours = frame.index[(frame.index >= stamp) & (frame.index <= stamp+pd.Timedelta(hours=max_carry_hours))]
        for key, dest in LIVE_MAPPING.items():
            value = record['payload'].get(key)
            if value is not None:
                frame.loc[hours, dest] = float(value)
                overrides.loc[hours, dest] = True
    return frame.reset_index(), overrides

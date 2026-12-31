"""Score complete, matured forecast runs without mixing model identities or leads."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .evaluation import residuals


def recent_forecast_errors(ledger: pd.DataFrame, observations: pd.DataFrame,
                           *, now=None, max_age_hours=72) -> tuple[dict, dict]:
    status = {'status': 'insufficient_history', 'metric_count': 0, 'error_measure': 'RMSE',
              'window': 'latest complete matured 24-hour run per metric; leads 1–24',
              'per_metric': {}, 'excluded_legacy_rows': 0}
    required = {'timestamp_utc', 'issued_at_utc', 'forecast', 'metric', 'run_id',
                'model_bundle_id', 'model_version', 'validation_rmse', 'lead_hours', 'recorded_at_utc'}
    if ledger.empty or observations.empty:
        return {}, status
    if not required.issubset(ledger):
        status['excluded_legacy_rows'] = len(ledger)
        return {}, status
    records = ledger.copy()
    for col in ('timestamp_utc', 'issued_at_utc', 'recorded_at_utc'):
        records[col] = pd.to_datetime(records[col], utc=True, errors='coerce').astype('datetime64[ns, UTC]')
    observed = observations.copy()
    observed['timestamp_utc'] = pd.to_datetime(observed.timestamp_utc, utc=True, errors='coerce').astype('datetime64[ns, UTC]')
    observed = observed.sort_values('timestamp_utc').drop_duplicates('timestamp_utc', keep='last')
    now = pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now)
    now = now.tz_localize('UTC') if now.tzinfo is None else now.tz_convert('UTC')
    mature_through = min(now, observed.timestamp_utc.max())
    valid_identity = records.model_bundle_id.fillna('').ne('') & records.run_id.fillna('').ne('')
    status['excluded_legacy_rows'] = int((~valid_identity).sum())
    records = records.loc[valid_identity & records.timestamp_utc.le(mature_through)
                          & records.timestamp_utc.ge(now-pd.Timedelta(hours=max_age_hours))]
    errors = {}
    for metric, rows in records.groupby('metric'):
        if metric not in observed:
            continue
        batches = []
        for _, batch in rows.groupby(['model_bundle_id', 'issued_at_utc', 'run_id']):
            batch = batch.sort_values('recorded_at_utc').drop_duplicates('timestamp_utc', keep='last')
            batch = batch.sort_values('timestamp_utc')
            if len(batch) != 24 or batch.lead_hours.astype(int).tolist() != list(range(1, 25)):
                continue
            expected = batch.issued_at_utc.iloc[0]+pd.to_timedelta(batch.lead_hours, unit='h')
            if not batch.timestamp_utc.reset_index(drop=True).equals(expected.reset_index(drop=True)):
                continue
            baselines = pd.to_numeric(batch.validation_rmse, errors='coerce')
            if baselines.nunique() != 1 or not np.isfinite(baselines).all() or baselines.iloc[0] < 0:
                continue
            joined = batch.merge(observed[['timestamp_utc', metric]], on='timestamp_utc', validate='one_to_one')
            if len(joined) != 24 or not np.isfinite(joined[['forecast', metric]].to_numpy(float)).all():
                continue
            batches.append(joined)
        if not batches:
            continue
        chosen = max(batches, key=lambda b: (b.issued_at_utc.iloc[0], b.recorded_at_utc.max()))
        errors[metric] = float(np.sqrt(np.mean(residuals(chosen[metric], chosen.forecast, metric)**2)))
        status['per_metric'][metric] = {
            'model_bundle_id': str(chosen.model_bundle_id.iloc[0]), 'model_version': str(chosen.model_version.iloc[0]),
            'issued_at_utc': chosen.issued_at_utc.iloc[0].isoformat(),
            'target_start_utc': chosen.timestamp_utc.min().isoformat(), 'target_end_utc': chosen.timestamp_utc.max().isoformat(),
            'unique_hours': 24, 'lead_hours': [1, 24], 'validation_rmse': float(chosen.validation_rmse.iloc[0])}
    status.update(status='available' if errors else 'insufficient_history', metric_count=len(errors))
    return errors, status

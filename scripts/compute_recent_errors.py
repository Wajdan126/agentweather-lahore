"""Compute identity-aware, full-horizon errors from persisted Hopsworks runs."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentweather.hopsworks_store import HopsworksConfig, _login, FEATURE_GROUP_VERSION
from agentweather.monitoring import recent_forecast_errors


def compute_recent_errors(config, output_path):
    status_path = output_path.with_suffix('.status.json')
    status = {'status':'insufficient_history', 'metric_count':0}
    project = None
    try:
        project = _login(config)
        store = project.get_feature_store()
        ledger_group = store.get_feature_group(name='lahore_forecast_ledger', version=3)
        if ledger_group is None:
            status['reason'] = 'Ledger v3 starts with this release; awaiting a matured 24-hour run'
            return {}
        errors, status = recent_forecast_errors(ledger_group.select_all().read(),
            store.get_feature_group(name='lahore_observations', version=FEATURE_GROUP_VERSION).select_all().read())
        return errors
    except Exception as exc:
        missing = any(word in str(exc).lower() for word in ('not found', 'does not exist', 'could not find'))
        status = {'status':'insufficient_history' if missing else 'unavailable', 'metric_count':0, 'reason':str(exc)}
        print(f'Model monitoring {status["status"]}: {type(exc).__name__}', file=sys.stderr)
        return {}
    finally:
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(status, indent=2), encoding='utf-8')
        if project is not None:
            close=getattr(project,'close',None)
            if callable(close):
                close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('data/processed/recent_forecast_errors.json'))
    args = parser.parse_args()
    errors = compute_recent_errors(HopsworksConfig.from_env(), args.output)
    args.output.write_text(json.dumps(errors, indent=2), encoding='utf-8')
    print(f'Saved full-horizon errors for {len(errors)} metrics')


if __name__ == '__main__':
    main()

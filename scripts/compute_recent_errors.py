"""Compute recent forecast errors from Hopsworks history for model-drift checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agentweather.config import load_dotenv
from agentweather.hopsworks_store import HopsworksConfig


def _read_group(feature_store, name: str) -> pd.DataFrame:
    try:
        group = feature_store.get_feature_group(name=name, version=1)
        frame = group.select_all().read()
    except Exception as exc:
        raise RuntimeError(f'Cannot read monitoring group {name}: {exc}') from exc
    return frame if isinstance(frame, pd.DataFrame) else pd.DataFrame()


def compute_recent_errors(config: HopsworksConfig, output_path: Path) -> dict[str, float]:
    try:
        import hopsworks

        kwargs = {
            "project": config.project,
            "api_key_value": config.api_key,
            "engine": "python",
        }
        if config.host:
            kwargs["host"] = config.host
        project = hopsworks.login(**kwargs)
        feature_store = project.get_feature_store()
        ledger = feature_store.get_feature_group(name='lahore_forecast_ledger',version=2).select_all().read()
        observations = _read_group(feature_store, "lahore_observations")
        if ledger.empty or observations.empty:
            return {}
        ledger["timestamp_utc"] = pd.to_datetime(ledger["timestamp_utc"], utc=True)
        observations["timestamp_utc"] = pd.to_datetime(observations["timestamp_utc"], utc=True)
        errors: dict[str, float] = {}
        for metric in sorted(ledger["metric"].dropna().unique()):
            if metric not in observations.columns:
                continue
            forecasts = ledger.loc[ledger["metric"] == metric, ["timestamp_utc", "forecast"]]
            actuals = observations[["timestamp_utc", metric]].rename(columns={metric: "actual"})
            joined = forecasts.merge(actuals, on="timestamp_utc", how="inner").dropna().sort_values('timestamp_utc').tail(24)
            if not joined.empty:
                from agentweather.evaluation import residuals
                import numpy as np
                diff=residuals(joined.actual.to_numpy(float),joined.forecast.to_numpy(float),metric)
                errors[str(metric)] = float(np.sqrt(np.mean(diff**2)))
        return errors
    except Exception as exc:
        # Missing history must not stop the hourly forecast. The Drift Agent
        # still performs data-drift checks and can consume errors next run.
        print(f'Model drift monitoring unavailable: {exc}',file=sys.stderr)
        output_path.with_suffix('.status.json').parent.mkdir(parents=True,exist_ok=True)
        output_path.with_suffix('.status.json').write_text(json.dumps({'status':'unavailable','error':str(exc)}))
        return {}
    finally:
        try:
            project.close()
        except (UnboundLocalError, AttributeError):
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/processed/recent_forecast_errors.json"))
    args = parser.parse_args()
    load_dotenv()
    status_path=args.output.with_suffix('.status.json')
    status_path.parent.mkdir(parents=True,exist_ok=True)
    status_path.write_text(json.dumps({'status':'pending'}))
    errors = compute_recent_errors(HopsworksConfig.from_env(), args.output)
    if errors:
        status_path.write_text(json.dumps({'status':'available','metric_count':len(errors),'error_measure':'RMSE','window':'latest 24 matched target timestamps'}))
    elif json.loads(status_path.read_text()).get('status')=='pending':
        status_path.write_text(json.dumps({'status':'insufficient_history','metric_count':0}))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(errors, indent=2), encoding="utf-8")
    print(f"Saved recent model errors for {len(errors)} metrics to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run the four AgentWeather reasoning nodes on a generated forecast."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agentweather.agents import run_agent_graph
from agentweather.config import load_dotenv


def main() -> int:
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", type=Path, default=Path("artifacts/forecasts/next_24_hours.csv"))
    parser.add_argument('--features', type=Path)
    parser.add_argument('--bundle-dir',type=Path,default=Path('artifacts/production/agentweather_champions'))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/agent_logs"))
    parser.add_argument("--training-features", type=Path, default=None)
    parser.add_argument("--live-features", type=Path, default=None)
    parser.add_argument("--recent-errors", type=Path, default=None)
    parser.add_argument(
        "--validation-metrics",
        type=Path,
        default=Path("artifacts/production/agentweather_champions/best_models_by_metric.csv"),
    )
    args = parser.parse_args()

    if not args.features and not args.forecast.exists():
        raise FileNotFoundError(f"Forecast file not found: {args.forecast}")
    training = pd.read_csv(args.training_features) if args.training_features else None
    reference = args.bundle_dir/'training_reference.csv'
    if reference.exists():
        training = pd.read_csv(reference)
    live = pd.read_csv(args.live_features) if args.live_features else None
    recent_errors = {}
    if args.recent_errors and args.recent_errors.exists():
        recent_errors = json.loads(args.recent_errors.read_text(encoding="utf-8"))
    validation_metrics = {}
    monitoring_details = {}
    if args.validation_metrics.exists():
        validation_frame = pd.read_csv(args.validation_metrics)
        if {"metric", "rmse"}.issubset(validation_frame.columns):
            validation_metrics = dict(
                zip(validation_frame["metric"], validation_frame["rmse"], strict=True)
            )
    def produce_forecast():
        from agentweather.forecast import forecast_next_day
        result = forecast_next_day(pd.read_csv(args.features),args.bundle_dir)
        args.forecast.parent.mkdir(parents=True,exist_ok=True)
        result.to_csv(args.forecast,index=False)
        return result
    if args.recent_errors:
        status_file = args.recent_errors.with_suffix('.status.json')
        if status_file.exists():
            monitoring_details = json.loads(status_file.read_text()).get('per_metric', {})
            validation_metrics.update({metric:row['validation_rmse'] for metric,row in monitoring_details.items()})
    summary = run_agent_graph(
        None if args.features else pd.read_csv(args.forecast),
        forecast_builder=produce_forecast if args.features else None,
        checkpoint_path='data/processed/dashboard_snapshot/state.json',
        output_dir=args.output_dir,
        training_features=training,
        live_features=live,
        validation_metrics=validation_metrics,
        recent_errors=recent_errors,
        monitoring_details=monitoring_details,
    )
    print(f"Processed {summary.forecast_rows} forecast rows")
    print(f"Alerts: {summary.alert_count}; drift events: {summary.drift_count}")
    print(f"Retraining requested: {summary.retrain_requested}")
    print(f"Saved agent outputs to {summary.output_dir}")
    print(summary.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

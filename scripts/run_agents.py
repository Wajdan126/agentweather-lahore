"""Run the four AgentWeather reasoning nodes on a generated forecast."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agentweather.agents import run_agent_graph
from agentweather.config import load_dotenv


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", type=Path, default=Path("artifacts/forecasts/next_24_hours.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/agent_logs"))
    parser.add_argument("--training-features", type=Path, default=None)
    parser.add_argument("--live-features", type=Path, default=None)
    args = parser.parse_args()

    if not args.forecast.exists():
        raise FileNotFoundError(f"Forecast file not found: {args.forecast}")
    training = pd.read_csv(args.training_features) if args.training_features else None
    live = pd.read_csv(args.live_features) if args.live_features else None
    summary = run_agent_graph(
        pd.read_csv(args.forecast),
        output_dir=args.output_dir,
        training_features=training,
        live_features=live,
    )
    print(f"Processed {summary.forecast_rows} forecast rows")
    print(f"Alerts: {summary.alert_count}; drift events: {summary.drift_count}")
    print(f"Retraining requested: {summary.retrain_requested}")
    print(f"Saved agent outputs to {summary.output_dir}")
    print(summary.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

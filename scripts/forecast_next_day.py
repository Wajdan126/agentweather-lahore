"""Generate the Lahore forecast for the 24 hours following an input snapshot."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agentweather.forecast import DEFAULT_BUNDLE, forecast_next_day


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("data/processed/forecast_input.csv"))
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--output", type=Path, default=Path("artifacts/forecasts/next_24_hours.csv"))
    args = parser.parse_args()

    forecast = forecast_next_day(pd.read_csv(args.features), args.bundle_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    forecast.to_csv(args.output, index=False)
    start, end = forecast.forecast_for_utc.iloc[[0, -1]]
    print(f"Forecast from {args.features}: {len(forecast)} hourly rows ({start} to {end})")
    print(f"Saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

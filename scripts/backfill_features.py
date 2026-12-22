"""Download historical Lahore data and build model-ready features."""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agentweather.backfill import default_date_range, run_backfill
from agentweather.config import Settings
from agentweather.ingestion import IngestionError


def parse_args() -> argparse.Namespace:
    default_start, default_end = default_date_range(90)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", type=date.fromisoformat, default=default_start)
    parser.add_argument("--end-date", type=date.fromisoformat, default=default_end)
    parser.add_argument("--output-dir", default="data")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        settings = Settings.from_env()
        artifacts = run_backfill(
            settings,
            start_date=args.start_date,
            end_date=args.end_date,
            output_dir=args.output_dir,
        )
    except (ValueError, IngestionError) as exc:
        print(f"Backfill failed: {exc}", file=sys.stderr)
        return 1

    print("Historical backfill and feature engineering completed.")
    print(f"Raw hourly rows: {artifacts.raw_rows}")
    print(f"Training rows: {artifacts.training_rows}")
    print(f"Forecast-only rows: {artifacts.forecast_rows}")
    print(f"Training data: {artifacts.training_path}")
    print(f"Forecast input: {artifacts.forecast_path}")
    print(f"Metadata: {artifacts.metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


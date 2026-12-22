"""Run the first live ingestion check for Lahore."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow this script to run directly from a fresh repository checkout.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agentweather import Settings, collect_current_record
from agentweather.ingestion import IngestionError


def main() -> int:
    try:
        settings = Settings.from_env()
        record = collect_current_record(settings)
    except (ValueError, IngestionError) as exc:
        print(f"Ingestion smoke test failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(record, indent=2, sort_keys=True))
    print("\nSuccess: OpenWeather and AQICN data were combined for Lahore.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


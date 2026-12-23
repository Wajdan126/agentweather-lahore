"""Validate or register the AgentWeather champion bundle in Hopsworks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agentweather.hopsworks_store import HopsworksConfig
from agentweather.model_registry import (
    register_champion_bundle,
    validate_registry_bundle,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle-dir", default="artifacts/production/agentweather_champions"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    bundle = validate_registry_bundle(args.bundle_dir)
    if args.dry_run:
        print("Model Registry validation passed.")
        print(json.dumps({"files": bundle.files, "metrics": bundle.metrics}, indent=2))
        return 0

    config = HopsworksConfig.from_env()
    summary = register_champion_bundle(config, args.bundle_dir)
    print("Hopsworks Model Registry upload completed.")
    print(json.dumps(summary.__dict__, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


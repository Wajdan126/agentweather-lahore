"""Fetch the registered training feature group for model training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agentweather.hopsworks_store import (
    HopsworksConfig,
    fetch_training_features_from_hopsworks,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/training_from_feature_store.csv"),
    )
    args = parser.parse_args()
    path = fetch_training_features_from_hopsworks(
        HopsworksConfig.from_env(), output_path=args.output
    )
    print(f"Fetched Hopsworks training features: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

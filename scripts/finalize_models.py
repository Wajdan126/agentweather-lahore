"""Evaluate and fit champions on the purged training partition, preserving holdout labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agentweather.model_training import finalize_champion_bundle


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-path", default="data/processed/training.csv")
    parser.add_argument("--report-dir", default="reports/training")
    parser.add_argument(
        "--output-dir", default="artifacts/production/agentweather_champions"
    )
    args = parser.parse_args()

    summary = finalize_champion_bundle(
        training_path=args.training_path,
        report_dir=args.report_dir,
        output_dir=args.output_dir,
    )
    print("Champion model finalization completed.")
    print(json.dumps(summary.__dict__, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


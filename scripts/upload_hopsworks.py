"""Validate or upload AgentWeather data to Hopsworks Feature Store."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agentweather.hopsworks_store import (
    HopsworksConfig,
    prepare_feature_groups,
    upload_to_hopsworks,
    write_manifest,
)
from scripts.retry_command import run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument('--group',default=None,help='Internal worker: upload only this group in a fresh client')
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate frames and write the manifest without contacting Hopsworks.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.dry_run:
            uploads = prepare_feature_groups(args.data_dir)
            manifest = write_manifest(
                uploads,
                Path(args.data_dir) / "processed" / "hopsworks_manifest.json",
            )
            print("Hopsworks upload validation passed.")
            for upload in uploads:
                print(
                    f"{upload.name} v{upload.version}: "
                    f"{len(upload.frame)} rows, {len(upload.frame.columns)} features"
                )
            print(f"Manifest: {manifest}")
            return 0

        if not args.group:
            names=[group.name for group in prepare_feature_groups(args.data_dir)]
            live=Path(args.data_dir)/'processed/dashboard_snapshot/live_history.json'
            if live.exists() and json.loads(live.read_text(encoding='utf-8')):
                names.append('lahore_live_api_records')
            for name in names:
                print(f'Uploading {name} with an isolated client',flush=True)
                result=run([sys.executable,str(Path(__file__).resolve()),'--data-dir',args.data_dir,'--group',name])
                if result:
                    return result
            print('All feature groups materialized successfully')
            return 0
        config = HopsworksConfig.from_env()
        summary = upload_to_hopsworks(config, args.data_dir, only_group=args.group)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Hopsworks upload failed: {exc}", file=sys.stderr)
        return 1

    print(f"Hopsworks upload completed for project: {summary.project}")
    for name, rows in summary.groups.items():
        print(f"{name}: {rows} rows")
    print(f"Manifest: {summary.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


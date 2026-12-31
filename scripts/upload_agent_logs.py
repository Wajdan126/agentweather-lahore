"""Validate or upload local AgentWeather audit logs to Hopsworks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agentweather.config import load_dotenv
from agentweather.hopsworks_store import HopsworksConfig
from agentweather.observability import prepare_log_groups, upload_agent_logs, write_log_manifest
from scripts.retry_command import run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, default=Path("artifacts/agent_logs"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/agent_logs_manifest.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument('--group',default=None,help='Internal worker: upload only this audit group')
    args = parser.parse_args()
    groups = prepare_log_groups(args.log_dir)
    manifest = write_log_manifest(groups, args.manifest)
    if args.dry_run:
        print(json.dumps({group.name: len(group.frame) for group in groups}, indent=2))
        print(f"Manifest: {manifest}")
        return 0
    load_dotenv()
    if not args.group:
        for group in groups:
            if group.frame.empty:
                continue
            print(f'Uploading {group.name} with an isolated client',flush=True)
            result=run([sys.executable,str(Path(__file__).resolve()),'--log-dir',str(args.log_dir),
                        '--manifest',str(args.manifest),'--group',group.name])
            if result:
                return result
        print('All nonempty audit groups materialized successfully')
        return 0
    summary = upload_agent_logs(HopsworksConfig.from_env(), args.log_dir, args.manifest, only_group=args.group)
    print(json.dumps(summary.groups, indent=2))
    print(f"Manifest: {summary.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

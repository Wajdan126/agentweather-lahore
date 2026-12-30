"""Retain failures even when the graph or retraining did not finish."""
import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime, timezone
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentweather.agents import _append_jsonl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', default='pipeline')
    parser.add_argument('--log-dir', type=Path, default=Path('artifacts/agent_logs'))
    args = parser.parse_args()
    steps = json.loads(os.getenv('PIPELINE_STEPS', '{}'))
    failed = [name for name, value in steps.items() if value.get('outcome') == 'failure']
    row = {'timestamp_utc':datetime.now(timezone.utc).isoformat(), 'agent':args.stage,
           'status':'failed', 'latency_ms':0, 'provider':'github_actions', 'model':'',
           'prompt':'Execute the automated forecasting/training pipeline', 'response':None,
           'error':f'Failed steps: {failed}; workflow run {os.getenv("GITHUB_RUN_ID", "local")}. Inspect the retained workflow artifact.'}
    _append_jsonl(args.log_dir/'agent_calls.jsonl', [row])
    _append_jsonl(args.log_dir/'failure_log.jsonl', [row])
    packet_path = Path('data/processed/dashboard_snapshot/dashboard_data.json')
    if packet_path.exists():
        packet = json.loads(packet_path.read_text(encoding='utf-8'))
        packet['pipeline_status'] = {'status':'degraded', 'failed_steps':failed, 'run_id':os.getenv('GITHUB_RUN_ID')}
        for name in ('agent_calls','failure_log'):
            packet[name] = [json.loads(line) for line in (args.log_dir/f'{name}.jsonl').read_text(encoding='utf-8').splitlines() if line]
        packet_path.write_text(json.dumps(packet, indent=2), encoding='utf-8')
    print(row['error'])


if __name__ == '__main__':
    main()

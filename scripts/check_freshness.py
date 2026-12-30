"""Skip redundant scheduled work; recovery ticks rerun a missing hourly publication."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def needs_refresh(packet, now=None, max_age_minutes=60):
    now = now or datetime.now(timezone.utc)
    try:
        origin = datetime.fromisoformat(packet['forecast'][0]['issued_at_utc'].replace('Z', '+00:00'))
        age = (now-origin).total_seconds()/60
        return age < 0 or age >= max_age_minutes
    except (KeyError, IndexError, ValueError, TypeError):
        return True


def main():
    path = Path('data/processed/dashboard_snapshot/dashboard_data.json')
    try:
        packet = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        packet = {}
    required = os.getenv('GITHUB_EVENT_NAME') != 'schedule' or needs_refresh(packet)
    line = f'run_required={str(required).lower()}'
    if os.getenv('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as handle:
            handle.write(line+'\n')
    print(line)


if __name__ == '__main__':
    main()

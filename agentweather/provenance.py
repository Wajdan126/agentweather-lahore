"""Stable identity of the exact registered bundle used by inference."""
import hashlib
import json
from pathlib import Path


def bundle_identity(bundle_dir):
    path = Path(bundle_dir)
    manifest = json.loads((path/'manifest.json').read_text(encoding='utf-8'))
    canonical = json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()
    metadata = path/'registry_metadata.json'
    version = json.loads(metadata.read_text()).get('version', 'unregistered') if metadata.exists() else 'unregistered'
    return hashlib.sha256(canonical).hexdigest(), str(version)

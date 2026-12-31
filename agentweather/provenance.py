"""Stable identity of the exact registered bundle used by inference."""
import hashlib
import json
import subprocess
from pathlib import Path


def evidence_digest(path):
    """Hash text consistently across Git's LF/CRLF checkouts; images stay byte-exact."""
    path=Path(path)
    data=path.read_bytes()
    if path.suffix.lower() in {'.csv','.json'}:
        data=data.replace(b'\r\n',b'\n')
    return hashlib.sha256(data).hexdigest()


def code_revision():
    try:
        return subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).resolve().parents[1],
                                       text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        return 'unknown'


def bundle_identity(bundle_dir):
    path = Path(bundle_dir)
    manifest = json.loads((path/'manifest.json').read_text(encoding='utf-8'))
    canonical = json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()
    metadata = path/'registry_metadata.json'
    version = json.loads(metadata.read_text()).get('version', 'unregistered') if metadata.exists() else 'unregistered'
    return hashlib.sha256(canonical).hexdigest(), str(version)

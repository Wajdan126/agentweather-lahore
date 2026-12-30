"""Download the current AgentWeather champion bundle from Hopsworks."""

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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/production/agentweather_champions"))
    parser.add_argument("--version", type=int, default=None)
    args = parser.parse_args()

    load_dotenv()
    config = HopsworksConfig.from_env()
    try:
        import hopsworks
    except ImportError as exc:
        raise RuntimeError("Install hopsworks before downloading the model bundle") from exc

    login_kwargs = {
        "project": config.project,
        "api_key_value": config.api_key,
        "engine": "python",
    }
    if config.host:
        login_kwargs["host"] = config.host
    project = hopsworks.login(**login_kwargs)
    registry = project.get_model_registry()
    if args.version is None:
        models = registry.get_models('agentweather_champions')
        model = max(models, key=lambda m: m.version) if models else None
    else:
        model = registry.get_model("agentweather_champions", args.version)
    if model is None:
        raise RuntimeError("Hopsworks model 'agentweather_champions' was not found")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    downloaded = model.download(local_path=str(args.output_dir))
    manifest = args.output_dir / "manifest.json"
    if not manifest.exists():
        raise RuntimeError(f"Downloaded model bundle is missing {manifest}")
    (args.output_dir/'registry_metadata.json').write_text(json.dumps({'name':model.name, 'version':model.version}), encoding='utf-8')
    print(json.dumps({"model": model.name, "version": model.version, "path": downloaded}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

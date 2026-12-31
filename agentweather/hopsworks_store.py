"""Hopsworks Feature Store integration for AgentWeather."""

from __future__ import annotations

import json
import os
import hashlib
import shlex
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .config import load_dotenv

# Version 1 was originally created as Delta; get_or_create cannot migrate its
# storage format. Preserve it and use explicit Hudi groups for production writes.
FEATURE_GROUP_VERSION = 2
RAW_RECORD_GROUP_VERSION = 2
# The legacy source table's internal metadata index failed with an Avro
# ArrayIndexOutOfBoundsException. Keep that table intact and initialize v2
# without this optional file/column-statistics index; the data remain Hudi.
HUDI_WRITE_OPTIONS = {'hoodie.metadata.enable': 'false'}


@dataclass(frozen=True)
class HopsworksConfig:
    project: str
    api_key: str = field(repr=False)
    host: str | None = None

    @classmethod
    def from_env(cls, env_path: str | Path = ".env") -> "HopsworksConfig":
        load_dotenv(env_path)
        project = os.getenv("HOPSWORKS_PROJECT", "").strip()
        api_key = os.getenv("HOPSWORKS_API_KEY", "").strip()
        host = os.getenv("HOPSWORKS_HOST", "").strip() or None
        if not project:
            raise ValueError("HOPSWORKS_PROJECT is missing from .env")
        if not api_key:
            raise ValueError("HOPSWORKS_API_KEY is missing from .env")
        return cls(project=project, api_key=api_key, host=host)


@dataclass(frozen=True)
class FeatureGroupUpload:
    name: str
    version: int
    description: str
    frame: pd.DataFrame
    online_enabled: bool


@dataclass(frozen=True)
class UploadSummary:
    project: str
    groups: dict[str, int]
    manifest_path: Path


def _login(config: HopsworksConfig, hopsworks_module: Any | None = None) -> Any:
    """Connect to Hopsworks using the configured project credentials."""

    if hopsworks_module is None:
        try:
            import hopsworks as hopsworks_module
        except ImportError as exc:
            raise RuntimeError(
                "Hopsworks SDK is not installed. Run: pip install 'hopsworks[python]'"
            ) from exc
    login_kwargs: dict[str, Any] = {
        "project": config.project,
        "api_key_value": config.api_key,
        "engine": "python",
    }
    if config.host:
        login_kwargs["host"] = config.host
    return hopsworks_module.login(**login_kwargs)


def disable_background_statistics(group) -> None:
    """Keep automatic Spark statistics from racing the next free-tier write.

    EDA, reference distributions and drift statistics are calculated by our runner.
    Existing groups need an explicit metadata update; creation options alone do
    not change a previously saved configuration.
    """
    config=getattr(group,'statistics_config',None)
    if config is not None and getattr(config,'enabled',False):
        group.statistics_config=False
        if getattr(group,'id',None) is not None:
            group.update_statistics_config()


def disable_hudi_metadata_index(project, group, project_name: str) -> bool:
    """Select a safe per-execution writer configuration, retaining its original config.

    Python insert options configure a NEW materialization job only. Existing jobs
    read a persisted JSON resource, so passing the option again is insufficient.
    The SDK passes the cached job's defaultArgs explicitly to job.run. Point that
    execution at a new resource, without editing the registered job definition,
    its original resource or table data. Generated jobs cannot reliably be saved
    through Job.save because their server-local JAR path fails REST validation.
    """
    if not getattr(group,'id',None):
        return False
    job=group.materialization_job
    args=job.config['defaultArgs']
    tokens=shlex.split(args)
    if '-path' not in tokens:
        raise ValueError('Materialization job has no configuration resource')
    remote=tokens[tokens.index('-path')+1]
    prefix=f'hdfs:///Projects/{project_name}/Resources/jobs/{job.name}/'
    if not remote.startswith(prefix) or '/' in remote[len(prefix):]:
        raise ValueError('Refusing to edit a materialization resource outside this project/job')
    api=project.get_dataset_api()
    with tempfile.TemporaryDirectory(prefix='agentweather-hudi-config-') as folder:
        original=Path(api.download(remote,local_path=folder))
        config=json.loads(original.read_text(encoding='utf-8'))
        if config.get('name')!=group.name or str(config.get('version'))!=str(group.version):
            raise ValueError('Materialization resource does not match the feature group')
        options=config.setdefault('write_options',{})
        if str(options.get('hoodie.metadata.enable','')).lower()=='false':
            return False
        options.update(HUDI_WRITE_OPTIONS)
        content=json.dumps(config,sort_keys=True)
        name='config_agentweather_no_metadata_'+hashlib.sha256(content.encode()).hexdigest()[:12]+'.json'
        updated=Path(folder)/name
        updated.write_text(content,encoding='utf-8')
        resource=f'Resources/jobs/{job.name}/{name}'
        # Dataset overwrite performs DELETE and needs an unrelated permission.
        # Content-addressed resources are immutable: reuse a verified existing
        # resource or create a new one, never delete/overwrite either config.
        if not api.path_exists(resource):
            api.upload(str(updated),upload_path=f'Resources/jobs/{job.name}',overwrite=False)
        replacement=prefix+name
        check=Path(api.download(replacement,local_path=folder,overwrite=True))
        if json.loads(check.read_text(encoding='utf-8'))!=config:
            raise RuntimeError('Materialization resource upload did not persist correctly')
        job.config['defaultArgs']=args.replace(remote,replacement,1)
    print(f'Configured per-execution Hudi metadata bypass for {job.name}; original configuration retained')
    return True


def validate_readback(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    """Verify values as well as timestamps after materialization, tolerating float serialization."""
    if not set(expected).issubset(actual):
        raise ValueError('Feature Store readback is missing expected columns')
    left=actual[list(expected)].copy()
    right=expected.copy()
    for frame in (left,right):
        frame['timestamp_utc']=pd.to_datetime(frame.timestamp_utc,utc=True)
    try:
        pd.testing.assert_frame_equal(left.sort_values('timestamp_utc').reset_index(drop=True),
            right.sort_values('timestamp_utc').reset_index(drop=True), check_dtype=False, check_exact=False,rtol=1e-7,atol=1e-8)
    except AssertionError as exc:
        raise ValueError('Feature Store readback differs from the freshly uploaded values') from exc


def fetch_training_features_from_hopsworks(
    config: HopsworksConfig,
    output_path: str | Path = "data/processed/training_from_feature_store.csv",
    hopsworks_module: Any | None = None,
) -> Path:
    """Read model features and 24-hour targets from the Hopsworks Feature Store.

    Training jobs use this function after the backfill has been uploaded. The
    local CSV remains as a reproducible cache, but the source of truth for the
    training run is the registered ``lahore_training_features`` group.
    """

    project = _login(config, hopsworks_module)
    feature_store = project.get_feature_store()
    feature_group = feature_store.get_feature_group(
        name="lahore_training_features", version=FEATURE_GROUP_VERSION
    )
    frame = feature_group.select_all().read()
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Hopsworks training feature group is empty")
    if "timestamp_utc" not in frame.columns:
        raise ValueError("Hopsworks training feature group lacks timestamp_utc")
    frame = frame.copy()
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
    if "city" in frame.columns:
        frame = frame.drop(columns=["city"])
    frame = frame.sort_values("timestamp_utc").drop_duplicates("timestamp_utc")
    window_path=Path(output_path).parent/'training.csv'
    if window_path.exists():
        # The store retains historical runs; train on this refresh's window.
        bounds=pd.to_datetime(pd.read_csv(window_path,usecols=['timestamp_utc']).timestamp_utc,utc=True)
        frame=frame.loc[frame.timestamp_utc.between(bounds.min(),bounds.max())]
        if len(frame)!=len(bounds):
            raise ValueError('Feature Store training window is incomplete or stale')
        validate_readback(frame,pd.read_csv(window_path))
    if frame.isna().any().any():
        missing = frame.columns[frame.isna().any()].tolist()
        raise ValueError(f"Hopsworks training features contain missing values in {missing}")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return destination


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required Step 2 output is missing: {path}")
    frame = pd.read_csv(path)
    if "timestamp_utc" not in frame:
        raise ValueError(f"{path.name} does not contain timestamp_utc")
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
    city = pd.DataFrame({"city": ["Lahore"] * len(frame)})
    return pd.concat([city, frame], axis=1).copy()


def prepare_feature_groups(data_dir: str | Path = "data") -> list[FeatureGroupUpload]:
    """Load and validate Step 2 outputs for three Feature Store groups."""

    root = Path(data_dir)
    raw_files = sorted((root / "raw").glob("lahore_hourly_*.csv"))
    feature_files = sorted((root / "processed").glob("lahore_features_*.csv"))
    if not raw_files or not feature_files:
        raise FileNotFoundError("Run scripts/backfill_features.py before the Hopsworks upload")

    observations = _read_csv(raw_files[-1])
    featured = _read_csv(feature_files[-1])
    training = _read_csv(root / "processed" / "training.csv")
    target_columns = [column for column in featured.columns if column.startswith("target_")]
    engineered = featured.drop(columns=target_columns).dropna().reset_index(drop=True)

    for name, frame in (
        ("observations", observations),
        ("engineered features", engineered),
        ("training features", training),
    ):
        if frame.empty:
            raise ValueError(f"{name} frame is empty")
        if frame[["city", "timestamp_utc"]].duplicated().any():
            raise ValueError(f"{name} contains duplicate city/timestamp rows")
        if frame.isna().any().any():
            missing = frame.columns[frame.isna().any()].tolist()
            raise ValueError(f"{name} contains missing values in {missing}")

    return [
        FeatureGroupUpload(
            name="lahore_observations",
            version=FEATURE_GROUP_VERSION,
            description="Aligned and imputed hourly Lahore weather and air-quality observations.",
            frame=observations,
            online_enabled=False,
        ),
        FeatureGroupUpload(
            name="lahore_engineered_features",
            version=FEATURE_GROUP_VERSION,
            description="Hourly Lahore time, lag, rolling, change, and missingness features.",
            frame=engineered,
            online_enabled=False,
        ),
        FeatureGroupUpload(
            name="lahore_training_features",
            version=FEATURE_GROUP_VERSION,
            description="Model-ready Lahore features with 24-hour-ahead labels.",
            frame=training,
            online_enabled=False,
        ),
    ]


def write_manifest(
    uploads: list[FeatureGroupUpload],
    output_path: str | Path = "data/processed/hopsworks_manifest.json",
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "feature_groups": [
            {
                "name": upload.name,
                "version": upload.version,
                "description": upload.description,
                "rows": len(upload.frame),
                "features": len(upload.frame.columns),
                "primary_key": ["city", "source"] if upload.name=='lahore_live_api_records' else ["city", "timestamp_utc"],
                "event_time": "timestamp_utc",
                "storage_format": "HUDI",
                "online_enabled": upload.online_enabled,
            }
            for upload in uploads
        ]
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def upload_to_hopsworks(
    config: HopsworksConfig,
    data_dir: str | Path = "data",
    hopsworks_module: Any | None = None,
    only_group: str | None = None,
) -> UploadSummary:
    """Create/upsert feature groups and upload Step 2 data to Hopsworks."""

    uploads = prepare_feature_groups(data_dir)
    live_path = Path(data_dir)/'processed/dashboard_snapshot/live_history.json'
    if live_path.exists():
        rows = json.loads(live_path.read_text(encoding='utf-8'))
        live = pd.DataFrame([{'city':'Lahore','source':r['source'],
                              'timestamp_utc':pd.Timestamp(r['timestamp_utc']),
                              'collected_at_utc':r['collected_at_utc'],
                              'payload':json.dumps(r['payload'])} for r in rows])
        if not live.empty:
            uploads.append(FeatureGroupUpload('lahore_live_api_records',RAW_RECORD_GROUP_VERSION,'Unmodified normalized live OpenWeather/AQICN payloads with source timestamps.',live,False))
    manifest_path = write_manifest(uploads, Path(data_dir) / "processed" / "hopsworks_manifest.json")
    if only_group:
        uploads=[upload for upload in uploads if upload.name==only_group]
        if not uploads:
            raise ValueError(f'Unknown feature group: {only_group}')

    project = _login(config, hopsworks_module)
    feature_store = project.get_feature_store()
    row_counts: dict[str, int] = {}

    for upload in uploads:
        feature_group = feature_store.get_or_create_feature_group(
            name=upload.name,
            version=upload.version,
            description=upload.description,
            primary_key=["city", "source"] if upload.name=='lahore_live_api_records' else ["city", "timestamp_utc"],
            event_time="timestamp_utc",
            online_enabled=upload.online_enabled,
            # Hudi is supported by the Python engine without requiring the
            # optional local Delta Lake wheel.
            time_travel_format="HUDI",
            statistics_config=False,
        )
        disable_background_statistics(feature_group)
        disable_hudi_metadata_index(project,feature_group,config.project)
        feature_group.insert(upload.frame, operation="upsert", wait=True, write_options=dict(HUDI_WRITE_OPTIONS))
        row_counts[upload.name] = len(upload.frame)

    return UploadSummary(
        project=config.project,
        groups=row_counts,
        manifest_path=manifest_path,
    )


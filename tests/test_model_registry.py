from __future__ import annotations

import json
from types import SimpleNamespace

from agentweather.hopsworks_store import HopsworksConfig
from agentweather.model_registry import (
    register_champion_bundle,
    validate_registry_bundle,
)


def _make_bundle(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    manifest = {
        "validation_metrics": [
            {"metric": "temperature_c", "rmse": 1.25},
            {"metric": "uv_index", "rmse": 0.35},
        ],
        "sarimax": {
            "wind_speed_mps": {"artifact": "sarimax_wind_speed_mps.npz"}
        },
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for name in (
        "feature_scaler.joblib",
        "ridge_multioutput.joblib",
        "best_models_by_metric.csv",
        "model_metrics.csv",
        "summary.json",
        "sarimax_wind_speed_mps.npz",
    ):
        (bundle / name).write_bytes(b"test")
    return bundle


def test_validate_registry_bundle_builds_metrics(tmp_path):
    bundle = validate_registry_bundle(_make_bundle(tmp_path))

    assert bundle.metrics == {"rmse_temperature_c": 1.25, "rmse_uv_index": 0.35}
    assert "sarimax_wind_speed_mps.npz" in bundle.files


def test_register_champion_bundle_uses_python_registry(tmp_path):
    bundle_path = _make_bundle(tmp_path)
    calls = {}

    class FakeModel:
        def save(self, path, keep_original_files=False):
            calls["save"] = (path, keep_original_files)
            return SimpleNamespace(name="agentweather_champions", version=1)

    class FakePythonRegistry:
        def create_model(self, **kwargs):
            calls["create_model"] = kwargs
            return FakeModel()

    class FakeProject:
        def get_dataset_api(self):
            return SimpleNamespace(path_exists=lambda path: False, mkdir=lambda path: calls.update({"mkdir": path}))

        def get_model_registry(self):
            return SimpleNamespace(python=FakePythonRegistry())

    class FakeHopsworks:
        @staticmethod
        def login(**kwargs):
            calls["login"] = kwargs
            return FakeProject()

    summary = register_champion_bundle(
        HopsworksConfig(
            project="agentweather_lhr_wajdan",
            api_key="secret",
            host="eu-west.cloud.hopsworks.ai",
        ),
        bundle_path,
        hopsworks_module=FakeHopsworks,
    )

    assert calls["login"]["project"] == "agentweather_lhr_wajdan"
    assert calls["mkdir"] == "Models"
    assert calls["save"] == (str(bundle_path), True)
    assert summary.version == 1


def test_register_skips_bundle_that_is_not_better_than_current(tmp_path):
    bundle_path = _make_bundle(tmp_path)
    calls = {"create_model": 0}

    class ExistingModel:
        name = "agentweather_champions"
        version = 3
        metrics = {"rmse_temperature_c": 0.5, "rmse_uv_index": 0.2}

    class FakePythonRegistry:
        def create_model(self, **kwargs):
            calls["create_model"] += 1
            raise AssertionError("A worse candidate must not be promoted")

    class FakeProject:
        def get_dataset_api(self):
            return SimpleNamespace(path_exists=lambda path: True)

        def get_model_registry(self):
            return SimpleNamespace(
                python=FakePythonRegistry(),
                get_model=lambda name: ExistingModel(),
            )

    class FakeHopsworks:
        @staticmethod
        def login(**kwargs):
            return FakeProject()

    summary = register_champion_bundle(
        HopsworksConfig(project="agentweather", api_key="secret"),
        bundle_path,
        hopsworks_module=FakeHopsworks,
    )

    assert summary.promoted is False
    assert summary.version == 3
    assert calls["create_model"] == 0


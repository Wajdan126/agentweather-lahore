import json

import numpy as np
import pandas as pd
import pytest

from agentweather import forecast
from agentweather.model_training import EXPECTED_CHAMPIONS, TARGET_MAP


@pytest.mark.parametrize('timestamp_unit',['ns','us'])
def test_forecast_aligns_next_day_and_updates_sarimax(tmp_path, monkeypatch, timestamp_unit):
    start = pd.Timestamp("2026-12-21T00:00:00Z")
    features = pd.DataFrame({"timestamp_utc": pd.date_range(start, periods=25, freq="h").as_unit(timestamp_unit)})
    for metric in TARGET_MAP:
        features[metric] = np.arange(len(features), dtype=float)

    manifest = {
        "forecast_horizon_hours": 24,
        "training_end_utc": (start - pd.Timedelta(hours=1)).isoformat(),
        "feature_columns": list(TARGET_MAP),
        "champions": EXPECTED_CHAMPIONS,
        "ridge": {"output_order": list(TARGET_MAP)},
        "sarimax": {
            metric: {"artifact": metric + ".npz"}
            for metric, model in EXPECTED_CHAMPIONS.items()
            if model == "SARIMAX"
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    class RidgeAndScaler:
        def transform(self, frame):
            return frame.to_numpy()

        def predict(self, values):
            return values

    monkeypatch.setattr(forecast.joblib, "load", lambda path: RidgeAndScaler())

    def sarimax(path, steps, newer_observations):
        assert path.stem in manifest["sarimax"]
        np.testing.assert_array_equal(newer_observations, [24.0])
        return np.full(steps, -1.0)

    monkeypatch.setattr(forecast, "forecast_sarimax_artifact", sarimax)
    result = forecast.forecast_next_day(features, tmp_path)

    latest = features.timestamp_utc.iloc[-1]
    assert result.issued_at_utc.eq(latest).all()
    assert result.forecast_for_utc.tolist() == list(pd.date_range(latest + pd.Timedelta(hours=1), periods=24, freq="h"))
    assert result.aqi.tolist() == list(range(1, 25))
    assert result.temperature_c.tolist() == list(range(1, 25))
    assert result.precipitation_probability_pct.eq(0).all()
    assert result.wind_direction_deg.eq(359).all()

    with pytest.raises(ValueError, match="24 consecutive"):
        forecast.forecast_next_day(features.drop(index=10), tmp_path)

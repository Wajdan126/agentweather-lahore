from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from agentweather.features import (
    METRIC_COLUMNS,
    align_hourly,
    engineer_features,
    impute_hourly,
    split_training_and_forecast,
)


class FeaturePipelineTests(unittest.TestCase):
    def setUp(self):
        timestamps = pd.date_range("2026-01-01", periods=96, freq="h", tz="UTC")
        self.weather = pd.DataFrame(
            {
                "timestamp_utc": timestamps,
                "temperature_c": np.linspace(10, 25, 96),
                "humidity_pct": np.linspace(70, 45, 96),
                "precipitation_mm": np.zeros(96),
                "precipitation_probability_pct": np.full(96, 10.0),
                "uv_index": np.tile(np.arange(24), 4) / 3,
                "wind_speed_mps": np.full(96, 2.5),
                "wind_direction_deg": np.full(96, 315.0),
            }
        )
        self.air = pd.DataFrame(
            {
                "timestamp_utc": timestamps,
                "aqi": np.linspace(80, 140, 96),
                "pm25_ug_m3": np.linspace(25, 60, 96),
            }
        )

    def test_alignment_imputation_features_and_targets(self):
        self.weather.loc[10:12, "temperature_c"] = np.nan
        self.air = self.air.drop(index=[20, 21])

        aligned = align_hourly(self.weather, self.air)
        imputed = impute_hourly(aligned)
        featured = engineer_features(imputed)
        training, forecast = split_training_and_forecast(featured)

        self.assertEqual(len(aligned), 96)
        self.assertFalse(imputed[METRIC_COLUMNS].isna().any().any())
        self.assertEqual(int(imputed["temperature_c_was_missing"].sum()), 3)
        self.assertEqual(featured.loc[0, "target_aqi_t_plus_24h"], imputed.loc[24, "aqi"])
        self.assertEqual(len(training), 48)
        self.assertEqual(len(forecast), 24)
        self.assertNotIn("target_aqi_t_plus_24h", forecast.columns)
        self.assertIn("aqi_lag_24h", training.columns)


if __name__ == "__main__":
    unittest.main()


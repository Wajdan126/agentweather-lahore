"""Produce an hourly forecast from the Lahore champion model bundle."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .model_training import TARGET_MAP, forecast_sarimax_artifact
from .provenance import bundle_identity


DEFAULT_BUNDLE = Path("artifacts/production/agentweather_champions")
HORIZON = 24
HOUR = pd.Timedelta(hours=1)
NONNEGATIVE = ("aqi", "precipitation_mm", "uv_index", "wind_speed_mps")
PERCENTAGES = ("humidity_pct", "precipitation_probability_pct")


def forecast_next_day(features: pd.DataFrame, bundle_dir: str | Path) -> pd.DataFrame:
    """Issue a 24-hour forecast as of the latest complete hourly feature row."""
    bundle = Path(bundle_dir)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if manifest["forecast_horizon_hours"] != HORIZON or set(manifest["champions"]) != set(TARGET_MAP):
        raise ValueError("The model bundle must cover all eight metrics at a 24-hour horizon")

    required = [*manifest["feature_columns"], "timestamp_utc"]
    if missing := set(required) - set(features.columns):
        raise ValueError(f"Missing inference columns: {sorted(missing)}")
    stamps=pd.to_datetime(features['timestamp_utc'],utc=True).astype('datetime64[ns, UTC]')
    history = features.set_index(stamps).sort_index()
    if history.empty or history.index.hasnans or history.index.has_duplicates:
        raise ValueError("Provide unique, valid hourly feature timestamps")
    as_of = history.index[-1]
    latest = history.tail(HORIZON)
    expected = pd.date_range(end=as_of, periods=HORIZON, freq="h")
    if as_of != as_of.floor("h") or not latest.index.equals(expected):
        raise ValueError("Forecasting requires the latest 24 consecutive UTC hours")

    # The fitted target series ends 24 hours after the final training feature row.
    # Older bundles only store the feature timestamp in the manifest.
    fitted_through = pd.Timestamp(manifest["training_end_utc"]) + HORIZON * HOUR
    if as_of < fitted_through:
        raise ValueError("The model was trained on observations after the requested forecast time")
    update_hours = pd.date_range(fitted_through + HOUR, as_of, freq="h")
    if not update_hours.isin(history.index).all():
        raise ValueError("Supply continuous observations from the model cutoff to the forecast time")

    x = latest[manifest["feature_columns"]].astype(np.float32)
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("The forecast input contains missing or non-finite features")
    scaler = joblib.load(bundle / "feature_scaler.joblib")
    ridge = joblib.load(bundle / "ridge_multioutput.joblib")
    ridge_predictions = ridge.predict(scaler.transform(x))

    result = pd.DataFrame(
        {
            "issued_at_utc": as_of,
            "forecast_for_utc": latest.index + HORIZON * HOUR,
            "lead_hours": range(1, HORIZON + 1),
        }
    )
    for metric, model in manifest["champions"].items():
        if model == "Ridge":
            result[metric] = ridge_predictions[:, manifest["ridge"]["output_order"].index(metric)]
        elif model == "Naive_24h":
            result[metric] = latest[metric].to_numpy()
        elif model == "RandomForest":
            forest = joblib.load(bundle / "random_forest.joblib")
            result[metric] = forest.predict(x)[:, list(TARGET_MAP).index(metric)]
        elif model == "LSTM":
            import tensorflow as tf
            from .evaluation import sequence
            network = tf.keras.models.load_model(bundle / "lstm.keras", compile=False)
            target_scaler = joblib.load(bundle / "target_scaler.joblib")
            values = scaler.transform(history[manifest['feature_columns']].astype(np.float32))
            if len(values)<47:
                raise ValueError('LSTM inference needs 47 hours of feature history')
            prediction = target_scaler.inverse_transform(network.predict(sequence(values,np.arange(len(values)-24,len(values))),verbose=0))
            result[metric] = prediction[:,list(TARGET_MAP).index(metric)]
        elif model == "SARIMAX":
            newer = history.loc[update_hours, metric].to_numpy(dtype=float)
            if not np.isfinite(newer).all():
                raise ValueError(f"SARIMAX update contains missing observations for {metric}")
            artifact = manifest["sarimax"][metric]["artifact"]
            result[metric] = forecast_sarimax_artifact(bundle / artifact, HORIZON, newer)
        else:
            raise ValueError(f"Unsupported champion for {metric}: {model}")

    metrics = list(TARGET_MAP)
    if not np.isfinite(result[metrics].to_numpy()).all():
        raise ValueError("One or more models returned non-finite predictions")
    result[list(NONNEGATIVE)] = result[list(NONNEGATIVE)].clip(lower=0)
    result[list(PERCENTAGES)] = result[list(PERCENTAGES)].clip(lower=0, upper=100)
    result["wind_direction_deg"] %= 360
    result = result[["issued_at_utc", "forecast_for_utc", "lead_hours", *metrics]]
    bundle_id, version = bundle_identity(bundle)
    result.attrs.update(model_bundle_id=bundle_id, model_version=version, champions=manifest['champions'],
                        validation_rmse={row['metric']:row['rmse'] for row in manifest.get('validation_metrics', [])})
    return result

"""Finalize validated AgentWeather models for production and registration."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX


TARGET_MAP = {
    "aqi": "target_aqi_t_plus_24h",
    "temperature_c": "target_temperature_c_t_plus_24h",
    "precipitation_mm": "target_precipitation_mm_t_plus_24h",
    "precipitation_probability_pct": "target_precipitation_probability_pct_t_plus_24h",
    "humidity_pct": "target_humidity_pct_t_plus_24h",
    "uv_index": "target_uv_index_t_plus_24h",
    "wind_speed_mps": "target_wind_speed_mps_t_plus_24h",
    "wind_direction_deg": "target_wind_direction_deg_t_plus_24h",
}

EXPECTED_CHAMPIONS = {
    "aqi": "Naive_24h",
    "humidity_pct": "Naive_24h",
    "precipitation_mm": "SARIMAX",
    "precipitation_probability_pct": "SARIMAX",
    "temperature_c": "Ridge",
    "uv_index": "Ridge",
    "wind_direction_deg": "SARIMAX",
    "wind_speed_mps": "SARIMAX",
}

SARIMAX_ORDER = (1, 0, 0)
SARIMAX_SEASONAL_ORDER = (1, 0, 0, 24)


def fit_sarimax(endog):
    """Stable seasonal autoregression avoids amplifying mixed-source spikes with an MA term."""
    return SARIMAX(endog, order=SARIMAX_ORDER, seasonal_order=SARIMAX_SEASONAL_ORDER,
                   trend='c', enforce_stationarity=True, enforce_invertibility=True).fit(disp=False, maxiter=100)


@dataclass(frozen=True)
class FinalTrainingSummary:
    rows: int
    feature_count: int
    output_dir: str
    champions: dict[str, str]
    artifacts: list[str]


def load_training_frame(path: str | Path) -> pd.DataFrame:
    """Load chronologically ordered training data and validate its targets."""

    frame = pd.read_csv(path)
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
    frame = (
        frame.sort_values("timestamp_utc")
        .drop_duplicates("timestamp_utc")
        .reset_index(drop=True)
    )
    required = [*TARGET_MAP, *TARGET_MAP.values()]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Training data is missing columns: {missing}")
    if frame[list(TARGET_MAP.values())].isna().any().any():
        raise ValueError("Training targets contain missing values")
    return frame


def numeric_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Return numeric predictors without any future target leakage."""

    target_columns = set(TARGET_MAP.values())
    return [
        column
        for column in frame.select_dtypes(include=[np.number]).columns
        if column not in target_columns
    ]


def load_champion_scores(path: str | Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Load the Kaggle selection table and verify all expected champions."""

    scores = pd.read_csv(path)
    required = {"model", "metric", "rmse", "mae", "r2"}
    if not required.issubset(scores.columns):
        raise ValueError(f"Champion table must contain {sorted(required)}")
    champions = dict(zip(scores["metric"], scores["model"], strict=True))
    if set(champions) != set(TARGET_MAP):
        raise ValueError("Champion selection must cover all eight metrics")
    return scores, champions


def forecast_sarimax_artifact(
    path: str | Path, steps: int = 24, newer_observations: np.ndarray | None = None
) -> np.ndarray:
    """Load a compact SARIMAX parameter bundle and forecast future hours."""

    with np.load(path) as artifact:
        endog = artifact["endog"]
        params = artifact["params"]
        order = tuple(artifact['order'].astype(int)) if 'order' in artifact else (1, 0, 1)
        seasonal_order = tuple(artifact['seasonal_order'].astype(int)) if 'seasonal_order' in artifact else SARIMAX_SEASONAL_ORDER
        constrained = bool(artifact['constrained'].item()) if 'constrained' in artifact else False
    if newer_observations is not None:
        endog = np.concatenate((endog, newer_observations))
    model = SARIMAX(
        endog,
        order=order,
        seasonal_order=seasonal_order,
        trend="c",
        enforce_stationarity=constrained,
        enforce_invertibility=constrained,
    )
    fitted = model.filter(params)
    return np.asarray(fitted.forecast(steps=steps), dtype=float)


def finalize_champion_bundle(
    training_path: str | Path = "data/processed/training.csv",
    report_dir: str | Path = "reports/training",
    output_dir: str | Path = "artifacts/production/agentweather_champions",
) -> FinalTrainingSummary:
    """Fit selected families on the purged training partition and retain the holdout."""

    frame = load_training_frame(training_path)
    report_path = Path(report_dir)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    features = numeric_feature_columns(frame)
    from .evaluation import evaluate, fit_families
    champion_scores, protocol = evaluate(frame, features, report_path)
    champions = dict(zip(champion_scores.metric, champion_scores.model))
    # Retain the validation holdout so tomorrow's incumbent can be compared
    # on the same rolling windows without training on the evaluation labels.
    evaluation_frame = frame.copy()
    frame = frame.iloc[:protocol['training_rows']].copy()
    fit_families(frame, features, destination)
    frame[features].iloc[::max(1,len(frame)//512)].to_csv(destination/'training_reference.csv',index=False)
    targets = list(TARGET_MAP.values())
    x = frame[features].astype(np.float32)
    y = frame[targets].astype(np.float32)

    scaler = StandardScaler().fit(x)
    ridge = Ridge(alpha=10.0).fit(scaler.transform(x), y)
    joblib.dump(scaler, destination / "feature_scaler.joblib")
    joblib.dump(ridge, destination / "ridge_multioutput.joblib")

    sarimax_details: dict[str, dict[str, Any]] = {}
    for metric, selected_model in champions.items():
        if selected_model != "SARIMAX":
            continue
        target = TARGET_MAP[metric]
        endog = frame[target].to_numpy(dtype=float)
        fitted = fit_sarimax(endog)
        if not fitted.mle_retvals.get('converged', False):
            raise ValueError(f'Production SARIMAX did not converge for {metric}')
        artifact_name = f"sarimax_{metric}.npz"
        np.savez_compressed(
            destination / artifact_name,
            endog=endog,
            params=np.asarray(fitted.params, dtype=float),
            order=np.asarray(SARIMAX_ORDER), seasonal_order=np.asarray(SARIMAX_SEASONAL_ORDER),
            constrained=np.asarray(True),
        )
        sarimax_details[metric] = {
            "artifact": artifact_name,
            "target": target,
            "aic_full_data": float(fitted.aic),
            "order": list(SARIMAX_ORDER),
            "seasonal_order": list(SARIMAX_SEASONAL_ORDER),
            "converged": bool(fitted.mle_retvals.get('converged',False)),
        }

    shutil.copy2(
        report_path / "best_models_by_metric.csv",
        destination / "best_models_by_metric.csv",
    )
    shutil.copy2(
        report_path / "model_metrics.csv",
        destination / "model_metrics.csv",
    )

    manifest = {
        "name": "agentweather_champions",
        "city": "Lahore",
        "forecast_horizon_hours": 24,
        "training_rows": len(frame),
        "training_start_utc": frame["timestamp_utc"].min().isoformat(),
        "training_end_utc": frame["timestamp_utc"].max().isoformat(),
        "feature_columns": features,
        "target_map": TARGET_MAP,
        "champions": champions,
        "validation_metrics": champion_scores.to_dict(orient="records"),
        "evaluation_protocol": protocol,
        "schema_version": 3,
        "ridge": {
            "artifacts": ["feature_scaler.joblib", "ridge_multioutput.joblib"],
            "alpha": 10.0,
            "output_order": list(TARGET_MAP),
        },
        "sarimax": sarimax_details,
        "naive": {
            metric: {"source_column": metric, "seasonal_period_hours": 24}
            for metric, model in champions.items()
            if model == "Naive_24h"
        },
    }
    incumbent_dir = Path('artifacts/incumbent')
    if (incumbent_dir/'manifest.json').exists():
        from .forecast import forecast_next_day
        from .evaluation import score
        start = len(evaluation_frame)-protocol['validation_rows']
        predictions=[]
        accepted=[]
        incumbent_manifest=json.loads((incumbent_dir/'manifest.json').read_text())
        incumbent_cutoff=pd.Timestamp(incumbent_manifest['training_end_utc'])+pd.Timedelta(hours=24)
        for block in range(start,len(evaluation_frame),24):
            origin=pd.Timestamp(evaluation_frame.timestamp_utc.iloc[block+23])
            if origin<incumbent_cutoff:
                continue
            predictions.append(forecast_next_day(evaluation_frame.iloc[:block+24],incumbent_dir))
            accepted.extend(range(block,block+24))
        if not predictions:
            raise ValueError('No matured holdout window exists after the incumbent training cutoff; retry when new observations arrive')
        predicted=pd.concat(predictions,ignore_index=True)
        incumbent_scores=[]
        candidate_scores=[]
        validation_predictions=pd.read_csv(report_path/'validation_predictions.csv')
        for metric in TARGET_MAP:
            actual=evaluation_frame.iloc[accepted][TARGET_MAP[metric]].to_numpy()
            incumbent_scores.append({'metric':metric,**score(actual,predicted[metric].to_numpy(),metric)})
            pred=validation_predictions.iloc[np.asarray(accepted)-start][f'{champions[metric]}_{metric}'].to_numpy()
            candidate_scores.append({'metric':metric,**score(actual,pred,metric)})
        pd.DataFrame(incumbent_scores).to_csv(report_path/'incumbent_validation_metrics.csv',index=False)
        comparison=pd.DataFrame(candidate_scores).merge(pd.DataFrame(incumbent_scores),on='metric',suffixes=('_candidate','_incumbent'))
        comparison.to_csv(report_path/'promotion_comparison.csv',index=False)
        ratios=comparison.rmse_candidate/np.maximum(comparison.rmse_incumbent,1e-8)
        manifest['promotion_gate']={'eligible':bool(ratios.mean()<1.0),'mean_rmse_ratio':float(ratios.mean()),
                                    'comparison_rows':len(accepted),
                                    'reason':'identical matured windows after incumbent training cutoff; candidate selection reported separately'}
    else:
        manifest['promotion_gate']={'eligible':True,'reason':'bootstrap: no incumbent bundle'}
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    artifact_names = sorted(path.name for path in destination.iterdir() if path.is_file())
    summary = FinalTrainingSummary(
        rows=len(frame),
        feature_count=len(features),
        output_dir=str(destination),
        champions=champions,
        artifacts=artifact_names,
    )
    (destination / "summary.json").write_text(
        json.dumps(asdict(summary), indent=2), encoding="utf-8"
    )
    return summary


from __future__ import annotations

import pandas as pd

from agentweather.model_training import (
    EXPECTED_CHAMPIONS,
    TARGET_MAP,
    load_champion_scores,
    numeric_feature_columns,
)


def test_numeric_feature_columns_excludes_future_targets():
    frame = pd.DataFrame(
        {
            "timestamp_utc": ["2026-01-01T00:00:00Z"],
            "temperature_c": [20.0],
            "hour": [0],
            **{target: [1.0] for target in TARGET_MAP.values()},
        }
    )

    assert numeric_feature_columns(frame) == ["temperature_c", "hour"]


def test_reviewed_champion_table_is_complete(tmp_path):
    path = tmp_path / "best.csv"
    pd.DataFrame(
        [
            {"metric": metric, "model": model, "rmse": 1.0, "mae": 1.0, "r2": 0.0}
            for metric, model in EXPECTED_CHAMPIONS.items()
        ]
    ).to_csv(path, index=False)

    _, champions = load_champion_scores(path)

    assert champions == EXPECTED_CHAMPIONS


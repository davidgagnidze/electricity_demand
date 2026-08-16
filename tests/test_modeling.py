import numpy as np
import pandas as pd

from electricity_demand.config import parse_modeling_config
from electricity_demand.modeling import (
    build_modeling_features,
    evaluate_baselines,
    select_weather_features,
    target_column_for_horizon,
    target_in_same_split,
    target_status_column_for_horizon,
)


def _config(tmp_path, overrides=None):
    raw = {
        "region": "DAYTON",
        "input": {
            "file": str(tmp_path / "cleaned.parquet"),
            "target_column": "DAYTON_MW",
            "timestamp_column": "timestamp_local",
        },
        "forecast": {"horizons": [1, 24], "headline_horizons": [1, 24]},
        "splits": {
            "train_end": "2020-01-06 23:00:00",
            "validation_start": "2020-01-07 00:00:00",
            "validation_end": "2020-01-08 23:00:00",
            "test_start": "2020-01-09 00:00:00",
        },
        "features": {"load_lags": [1, 24, 168], "rolling_windows": [24, 168]},
        "feature_selection": {
            "hgb_max_iter": 5,
            "permutation_repeats": 1,
            "min_selected_weather": 1,
            "max_selected_weather": 3,
            "selection_horizons": [1],
        },
    }
    if overrides:
        raw.update(overrides)
    return parse_modeling_config(raw, base_dir=tmp_path)


def _hourly_frame(periods=240):
    timestamp = pd.date_range("2020-01-01 00:00:00", periods=periods, freq="h")
    values = np.arange(periods, dtype=float)
    return pd.DataFrame(
        {
            "source_row_id": np.arange(periods),
            "timestamp_local": timestamp,
            "DAYTON_MW": values,
            "temperature_2m": values / 10,
            "relative_humidity_2m": 50 + np.sin(values / 24),
        }
    )


def test_lag_rolling_and_horizon_features_do_not_use_future_target(tmp_path):
    config = _config(tmp_path)
    result = build_modeling_features(_hourly_frame(), config)
    frame = result.frame

    assert frame.loc[168, "sequence_load_lag_168"] == 0
    assert frame.loc[168, "calendar_load_lag_168"] == 0
    assert np.isnan(frame.loc[167, "sequence_load_lag_168"])
    assert np.isnan(frame.loc[167, "calendar_load_lag_168"])
    assert frame.loc[23, "sequence_load_rolling_mean_24"] == np.mean(np.arange(24))
    assert frame.loc[24, "sequence_load_rolling_mean_24"] == np.mean(np.arange(1, 25))
    assert np.isnan(frame.loc[22, "sequence_load_rolling_mean_24"])
    assert frame.loc[0, "load_current"] == 0
    assert frame.loc[0, target_column_for_horizon(1)] == 1
    assert frame.loc[0, target_column_for_horizon(24)] == 24
    assert frame.loc[0, target_status_column_for_horizon(1)] == "ok"


def test_chronological_splits_and_duplicate_flag(tmp_path):
    config = _config(tmp_path)
    frame = _hourly_frame(periods=220)
    duplicate = frame.iloc[[50]].copy()
    duplicate["source_row_id"] = 999
    frame = pd.concat([frame.iloc[:51], duplicate, frame.iloc[51:]], ignore_index=True)

    result = build_modeling_features(frame, config)
    modeled = result.frame

    assert set(modeled["split"]) == {"train", "validation", "test"}
    assert modeled.loc[modeled["timestamp_local"].eq(frame.loc[50, "timestamp_local"]), "is_duplicate_local_timestamp"].sum() == 2
    assert list(
        modeled.loc[
            modeled["timestamp_local"].eq(frame.loc[50, "timestamp_local"]),
            "local_timestamp_occurrence",
        ]
    ) == [1, 2]
    assert len(modeled) == len(frame)


def test_target_in_same_split_rejects_boundary_crossing_targets(tmp_path):
    config = _config(tmp_path)
    modeled = build_modeling_features(_hourly_frame(), config).frame

    same_split_h1 = target_in_same_split(modeled, 1)
    same_split_h24 = target_in_same_split(modeled, 24)

    train_end = modeled["timestamp_local"].eq("2020-01-06 23:00:00")
    validation_end = modeled["timestamp_local"].eq("2020-01-08 23:00:00")
    assert not same_split_h1.loc[train_end].iloc[0]
    assert not same_split_h1.loc[validation_end].iloc[0]
    assert not same_split_h24.loc[train_end].iloc[0]
    assert same_split_h1.loc[modeled["timestamp_local"].eq("2020-01-06 22:00:00")].iloc[0]


def test_calendar_targets_mark_missing_and_duplicated_future_timestamps(tmp_path):
    config = _config(tmp_path)
    source = pd.DataFrame(
        {
            "source_row_id": list(range(7)),
            "timestamp_local": pd.to_datetime(
                [
                    "2020-01-01 00:00:00",
                    "2020-01-01 01:00:00",
                    "2020-01-01 02:00:00",
                    "2020-01-01 03:00:00",
                    "2020-01-01 03:00:00",
                    "2020-01-01 04:00:00",
                    "2020-01-01 06:00:00",
                ]
            ),
            "DAYTON_MW": [100, 101, 102, 130, 131, 104, 106],
            "temperature_2m": 10.0,
        }
    )

    modeled = build_modeling_features(source, config).frame

    row_01 = modeled.loc[modeled["timestamp_local"].eq("2020-01-01 01:00:00")].iloc[0]
    row_02 = modeled.loc[modeled["timestamp_local"].eq("2020-01-01 02:00:00")].iloc[0]
    row_04 = modeled.loc[modeled["timestamp_local"].eq("2020-01-01 04:00:00")].iloc[0]

    assert row_01[target_column_for_horizon(1)] == 102
    assert row_01[target_status_column_for_horizon(1)] == "ok"
    assert np.isnan(row_02[target_column_for_horizon(1)])
    assert row_02[target_status_column_for_horizon(1)] == "ambiguous_future_timestamp"
    assert np.isnan(row_04[target_column_for_horizon(1)])
    assert row_04[target_status_column_for_horizon(1)] == "missing_future_timestamp"


def test_calendar_lags_mark_missing_and_duplicated_past_timestamps(tmp_path):
    config = _config(tmp_path)
    source = pd.DataFrame(
        {
            "source_row_id": list(range(7)),
            "timestamp_local": pd.to_datetime(
                [
                    "2020-01-01 00:00:00",
                    "2020-01-01 01:00:00",
                    "2020-01-01 02:00:00",
                    "2020-01-01 03:00:00",
                    "2020-01-01 03:00:00",
                    "2020-01-01 04:00:00",
                    "2020-01-01 06:00:00",
                ]
            ),
            "DAYTON_MW": [100, 101, 102, 130, 131, 104, 106],
            "temperature_2m": 10.0,
        }
    )

    modeled = build_modeling_features(source, config).frame

    row_02 = modeled.loc[modeled["timestamp_local"].eq("2020-01-01 02:00:00")].iloc[0]
    row_04 = modeled.loc[modeled["timestamp_local"].eq("2020-01-01 04:00:00")].iloc[0]
    row_06 = modeled.loc[modeled["timestamp_local"].eq("2020-01-01 06:00:00")].iloc[0]

    assert row_02["calendar_load_lag_1"] == 101
    assert row_02["calendar_load_lag_1_status"] == "ok"
    assert np.isnan(row_04["calendar_load_lag_1"])
    assert row_04["calendar_load_lag_1_status"] == "ambiguous_lag_timestamp"
    assert np.isnan(row_06["calendar_load_lag_1"])
    assert row_06["calendar_load_lag_1_status"] == "missing_lag_timestamp"
    assert row_06["hours_since_previous_observation"] == 2
    assert row_06["is_gap_after_previous"] == 1


def test_yesterday_baseline_is_perfect_for_24_hour_repeating_load(tmp_path):
    config = _config(tmp_path)
    timestamp = pd.date_range("2020-01-01 00:00:00", periods=240, freq="h")
    daily_pattern = np.tile(np.arange(24, dtype=float), 10)
    source = pd.DataFrame(
        {
            "source_row_id": np.arange(240),
            "timestamp_local": timestamp,
            "DAYTON_MW": daily_pattern,
            "temperature_2m": 10.0,
        }
    )
    modeled = build_modeling_features(source, config).frame

    metrics = evaluate_baselines(modeled, config)
    row = metrics.loc[
        (metrics["model"] == "yesterday_same_hour")
        & (metrics["split"] == "validation")
        & (metrics["horizon"] == 24)
    ].iloc[0]

    assert row["mae"] == 0


def test_feature_selection_uses_train_validation_not_test(tmp_path):
    config = _config(tmp_path)
    frame = _hourly_frame(periods=240)
    frame["constant_in_train"] = 1.0
    frame.loc[frame["timestamp_local"] >= "2020-01-09", "constant_in_train"] = frame["DAYTON_MW"]

    modeled = build_modeling_features(frame, config)
    train = modeled.frame.loc[modeled.frame["split"].eq("train")]
    assert train["is_duplicate_local_timestamp"].nunique() == 1
    assert train["is_gap_after_previous"].nunique() == 1
    selected = select_weather_features(
        modeled.frame,
        modeled.base_feature_columns,
        modeled.weather_columns,
        config,
    )

    assert "constant_in_train" not in selected.full_weather_columns
    assert "constant_in_train" not in selected.chosen_weather_columns


def test_baseline_evaluation_covers_all_24_horizons(tmp_path):
    config = _config(
        tmp_path,
        overrides={"forecast": {"horizons": "1..24", "headline_horizons": [1, 24]}},
    )
    modeled = build_modeling_features(_hourly_frame(periods=260), config).frame

    metrics = evaluate_baselines(modeled, config)

    assert set(metrics["horizon"]) == set(range(1, 25))
    assert set(metrics["model"]) == {
        "persistence",
        "yesterday_same_hour",
        "last_week_same_hour",
    }

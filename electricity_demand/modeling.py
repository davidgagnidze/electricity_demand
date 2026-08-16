from __future__ import annotations

from dataclasses import dataclass
from math import pi
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .config import ModelingConfig


TARGET_PREFIX = "target_h"


@dataclass(frozen=True)
class ModelingFeatureResult:
    frame: pd.DataFrame
    base_feature_columns: list[str]
    weather_columns: list[str]


@dataclass(frozen=True)
class FeatureSelectionResult:
    full_weather_columns: list[str]
    selected_weather_columns: list[str]
    chosen_weather_columns: list[str]
    chosen_feature_set: str
    feature_importance: pd.DataFrame
    selected_features: pd.DataFrame


@dataclass(frozen=True)
class ModelingRunResult:
    features: pd.DataFrame
    metrics: pd.DataFrame
    feature_importance: pd.DataFrame
    selected_features: pd.DataFrame


def load_modeling_input(config: ModelingConfig) -> pd.DataFrame:
    if not config.input_path.exists():
        raise FileNotFoundError(
            f"Missing modeling input dataset: {config.input_path}. "
            "Run the data pipeline first."
        )
    return pd.read_parquet(config.input_path)


def build_modeling_features(
    frame: pd.DataFrame,
    config: ModelingConfig,
) -> ModelingFeatureResult:
    _require_columns(frame, [config.timestamp_column, config.target_column])
    modeled = frame.copy()
    modeled[config.timestamp_column] = pd.to_datetime(
        modeled[config.timestamp_column],
        errors="coerce",
    )
    modeled = modeled.sort_values(
        [config.timestamp_column, "source_row_id"]
        if "source_row_id" in modeled.columns
        else [config.timestamp_column],
        kind="mergesort",
    ).reset_index(drop=True)

    weather_columns = _infer_weather_columns(modeled, config)

    timestamp = modeled[config.timestamp_column]
    duplicate_mask = timestamp.duplicated(keep=False)
    modeled["model_row_id"] = np.arange(len(modeled))
    modeled["local_timestamp_occurrence"] = modeled.groupby(
        config.timestamp_column,
        sort=False,
    ).cumcount() + 1
    modeled["previous_timestamp_local"] = timestamp.shift(1)
    modeled["hours_since_previous_observation"] = (
        timestamp.diff().dt.total_seconds() / 3600
    )
    modeled["is_duplicate_local_timestamp"] = duplicate_mask.astype(int)
    modeled["is_gap_after_previous"] = (
        modeled["hours_since_previous_observation"] > 1
    ).astype(int)
    modeled["is_ambiguous_calendar_hour"] = modeled[
        "is_duplicate_local_timestamp"
    ]
    modeled["hour"] = modeled[config.timestamp_column].dt.hour
    modeled["day_of_week"] = modeled[config.timestamp_column].dt.dayofweek
    modeled["month"] = modeled[config.timestamp_column].dt.month
    modeled["day_of_year"] = modeled[config.timestamp_column].dt.dayofyear
    modeled["is_weekend"] = (modeled["day_of_week"] >= 5).astype(int)
    modeled["hour_sin"] = np.sin(2 * pi * modeled["hour"] / 24)
    modeled["hour_cos"] = np.cos(2 * pi * modeled["hour"] / 24)
    modeled["day_of_week_sin"] = np.sin(2 * pi * modeled["day_of_week"] / 7)
    modeled["day_of_week_cos"] = np.cos(2 * pi * modeled["day_of_week"] / 7)
    modeled["month_sin"] = np.sin(2 * pi * (modeled["month"] - 1) / 12)
    modeled["month_cos"] = np.cos(2 * pi * (modeled["month"] - 1) / 12)

    target = modeled[config.target_column]
    modeled["load_current"] = target
    for lag in config.load_lags:
        modeled[f"sequence_load_lag_{lag}"] = target.shift(lag)
        (
            modeled[f"calendar_load_lag_{lag}"],
            modeled[f"calendar_load_lag_{lag}_status"],
        ) = _calendar_load_at_offset(
            modeled,
            offset_hours=lag,
            config=config,
            missing_label="missing_lag_timestamp",
            ambiguous_label="ambiguous_lag_timestamp",
            allow_current_row=False,
        )
        modeled[f"calendar_load_lag_{lag}_is_missing_or_ambiguous"] = (
            modeled[f"calendar_load_lag_{lag}_status"] != "ok"
        ).astype(int)

    for window in config.rolling_windows:
        modeled[f"sequence_load_rolling_mean_{window}"] = target.rolling(
            window=window,
            min_periods=window,
        ).mean()
        modeled[f"sequence_load_rolling_std_{window}"] = target.rolling(
            window=window,
            min_periods=window,
        ).std()

    target_feature_columns: dict[str, pd.Series] = {}
    for horizon in config.horizons:
        target_timestamp_column = target_timestamp_column_for_horizon(horizon)
        target_status_column = target_status_column_for_horizon(horizon)
        target_timestamps = timestamp + pd.Timedelta(hours=horizon)
        target_values, target_status = _calendar_load_at_lookup_timestamps(
            modeled,
            lookup_timestamps=target_timestamps,
            config=config,
            missing_label="missing_future_timestamp",
            ambiguous_label="ambiguous_future_timestamp",
        )
        target_feature_columns[target_timestamp_column] = target_timestamps
        target_feature_columns[target_column_for_horizon(horizon)] = target_values
        target_feature_columns[target_status_column] = target_status
        target_feature_columns[
            f"{target_column_for_horizon(horizon)}_is_missing_or_ambiguous"
        ] = (target_status != "ok").astype(int)

    modeled = pd.concat(
        [modeled, pd.DataFrame(target_feature_columns, index=modeled.index)],
        axis=1,
    )

    modeled["split"] = assign_split(modeled[config.timestamp_column], config)

    base_feature_columns = [
        "local_timestamp_occurrence",
        "hours_since_previous_observation",
        "is_duplicate_local_timestamp",
        "is_gap_after_previous",
        "is_ambiguous_calendar_hour",
        "hour",
        "day_of_week",
        "month",
        "day_of_year",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "day_of_week_sin",
        "day_of_week_cos",
        "month_sin",
        "month_cos",
        "load_current",
        *[f"sequence_load_lag_{lag}" for lag in config.load_lags],
        *[f"calendar_load_lag_{lag}" for lag in config.load_lags],
        *[
            f"calendar_load_lag_{lag}_is_missing_or_ambiguous"
            for lag in config.load_lags
        ],
        *[
            item
            for window in config.rolling_windows
            for item in (
                f"sequence_load_rolling_mean_{window}",
                f"sequence_load_rolling_std_{window}",
            )
        ],
    ]

    return ModelingFeatureResult(
        frame=modeled,
        base_feature_columns=base_feature_columns,
        weather_columns=weather_columns,
    )


def assign_split(timestamps: pd.Series, config: ModelingConfig) -> pd.Series:
    timestamp_values = pd.to_datetime(timestamps, errors="coerce")
    split = pd.Series("unused", index=timestamps.index, dtype="object")
    split.loc[timestamp_values <= config.train_end] = "train"
    split.loc[
        (timestamp_values >= config.validation_start)
        & (timestamp_values <= config.validation_end)
    ] = "validation"
    split.loc[timestamp_values >= config.test_start] = "test"
    return split


def select_weather_features(
    frame: pd.DataFrame,
    base_feature_columns: list[str],
    weather_columns: list[str],
    config: ModelingConfig,
) -> FeatureSelectionResult:
    full_weather = _remove_constant_weather_columns(frame, weather_columns, config)
    pruned_weather = _prune_correlated_weather_columns(frame, full_weather, config)
    importances = _compute_weather_importances(
        frame,
        base_feature_columns,
        pruned_weather,
        config,
    )
    selected_weather = _choose_weather_by_importance(importances, config)
    selected_mae = _average_validation_hgb_mae(
        frame,
        base_feature_columns + selected_weather,
        config,
    )
    full_mae = _average_validation_hgb_mae(
        frame,
        base_feature_columns + full_weather,
        config,
    )

    tolerance = 1 + config.feature_selection.validation_mae_tolerance
    if np.isfinite(selected_mae) and selected_mae <= full_mae * tolerance:
        chosen_weather = selected_weather
        chosen_feature_set = "selected_weather"
    else:
        chosen_weather = full_weather
        chosen_feature_set = "full_weather"

    selected_features = _selected_features_frame(
        base_feature_columns=base_feature_columns,
        full_weather_columns=full_weather,
        selected_weather_columns=selected_weather,
        chosen_weather_columns=chosen_weather,
        chosen_feature_set=chosen_feature_set,
        selected_validation_mae=selected_mae,
        full_validation_mae=full_mae,
    )

    return FeatureSelectionResult(
        full_weather_columns=full_weather,
        selected_weather_columns=selected_weather,
        chosen_weather_columns=chosen_weather,
        chosen_feature_set=chosen_feature_set,
        feature_importance=importances,
        selected_features=selected_features,
    )


def evaluate_baselines(frame: pd.DataFrame, config: ModelingConfig) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    denominator = mase_denominator(frame, config)
    target = frame[config.target_column]

    for horizon in config.horizons:
        actual = frame[target_column_for_horizon(horizon)]
        yesterday_prediction, _ = _calendar_load_at_offset(
            frame,
            offset_hours=24 - horizon,
            config=config,
            missing_label="missing_baseline_timestamp",
            ambiguous_label="ambiguous_baseline_timestamp",
            allow_current_row=True,
        )
        last_week_prediction, _ = _calendar_load_at_offset(
            frame,
            offset_hours=168 - horizon,
            config=config,
            missing_label="missing_baseline_timestamp",
            ambiguous_label="ambiguous_baseline_timestamp",
            allow_current_row=True,
        )
        predictions = {
            "persistence": target,
            "yesterday_same_hour": yesterday_prediction,
            "last_week_same_hour": last_week_prediction,
        }
        for model_name, prediction in predictions.items():
            for split_name in ["validation", "test"]:
                evaluation_frame = _model_frame(frame, [], horizon, split_name, config)
                evaluation_index = evaluation_frame.index
                rows.append(
                    metrics_row(
                        model=model_name,
                        split=split_name,
                        horizon=horizon,
                        actual=actual.loc[evaluation_index],
                        prediction=prediction.loc[evaluation_index],
                        mase_scale=denominator,
                        feature_set="baseline",
                    )
                )

    return pd.DataFrame(rows)


def evaluate_hgb_models(
    frame: pd.DataFrame,
    base_feature_columns: list[str],
    feature_selection: FeatureSelectionResult,
    config: ModelingConfig,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    denominator = mase_denominator(frame, config)
    feature_set_name = feature_selection.chosen_feature_set
    columns = base_feature_columns + feature_selection.chosen_weather_columns

    for horizon in config.horizons:
        model = fit_hgb(frame, columns, horizon, config)
        for split_name in ["validation", "test"]:
            prediction_frame = _model_frame(frame, columns, horizon, split_name, config)
            if prediction_frame.empty:
                rows.append(
                    _empty_metrics_row(
                        model=f"hgb_{feature_set_name}",
                        split=split_name,
                        horizon=horizon,
                        feature_set=feature_set_name,
                    )
                )
                continue
            prediction = model.predict(prediction_frame[columns])
            rows.append(
                metrics_row(
                    model=f"hgb_{feature_set_name}",
                    split=split_name,
                    horizon=horizon,
                    actual=prediction_frame[target_column_for_horizon(horizon)],
                    prediction=prediction,
                    mase_scale=denominator,
                    feature_set=feature_set_name,
                )
            )

    return pd.DataFrame(rows)


def fit_hgb(
    frame: pd.DataFrame,
    feature_columns: list[str],
    horizon: int,
    config: ModelingConfig,
) -> HistGradientBoostingRegressor:
    train_frame = _model_frame(frame, feature_columns, horizon, "train", config)
    if train_frame.empty:
        raise ValueError(f"No training rows available for horizon {horizon}.")
    model = HistGradientBoostingRegressor(
        max_iter=config.feature_selection.hgb_max_iter,
        learning_rate=0.08,
        max_leaf_nodes=31,
        random_state=config.feature_selection.random_state,
    )
    model.fit(
        train_frame[feature_columns],
        train_frame[target_column_for_horizon(horizon)],
    )
    return model


def run_modeling(config: ModelingConfig) -> ModelingRunResult:
    input_frame = load_modeling_input(config)
    features = build_modeling_features(input_frame, config)
    feature_selection = select_weather_features(
        features.frame,
        features.base_feature_columns,
        features.weather_columns,
        config,
    )
    metrics = pd.concat(
        [
            evaluate_baselines(features.frame, config),
            evaluate_hgb_models(
                features.frame,
                features.base_feature_columns,
                feature_selection,
                config,
            ),
        ],
        ignore_index=True,
    )
    return ModelingRunResult(
        features=features.frame,
        metrics=metrics,
        feature_importance=feature_selection.feature_importance,
        selected_features=feature_selection.selected_features,
    )


def write_modeling_outputs(result: ModelingRunResult, config: ModelingConfig) -> None:
    _ensure_parent(config.modeling_features_path)
    result.features.to_parquet(config.modeling_features_path, index=False)
    _ensure_parent(config.metrics_path)
    result.metrics.to_csv(config.metrics_path, index=False)
    _ensure_parent(config.feature_importance_path)
    result.feature_importance.to_csv(config.feature_importance_path, index=False)
    _ensure_parent(config.selected_features_path)
    result.selected_features.to_csv(config.selected_features_path, index=False)


def target_column_for_horizon(horizon: int) -> str:
    return f"{TARGET_PREFIX}{horizon}"


def target_timestamp_column_for_horizon(horizon: int) -> str:
    return f"{TARGET_PREFIX}{horizon}_timestamp"


def target_status_column_for_horizon(horizon: int) -> str:
    return f"{TARGET_PREFIX}{horizon}_status"


def target_in_same_split(
    frame: pd.DataFrame,
    horizon: int,
    timestamp_column: str = "timestamp_local",
) -> pd.Series:
    """Return whether each target timestamp belongs to the origin row's split."""
    target_timestamp_column = target_timestamp_column_for_horizon(horizon)
    required = [timestamp_column, target_timestamp_column, "split"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing split-boundary columns: {missing}")

    split_by_timestamp = frame[[timestamp_column, "split"]].copy()
    split_by_timestamp[timestamp_column] = pd.to_datetime(
        split_by_timestamp[timestamp_column]
    )
    conflicts = split_by_timestamp.groupby(timestamp_column)["split"].nunique()
    if conflicts.gt(1).any():
        raise ValueError("A local timestamp cannot belong to multiple data splits.")

    split_lookup = (
        split_by_timestamp.drop_duplicates(timestamp_column)
        .set_index(timestamp_column)["split"]
    )
    target_timestamps = pd.to_datetime(frame[target_timestamp_column])
    return target_timestamps.map(split_lookup).eq(frame["split"])


def mase_denominator(frame: pd.DataFrame, config: ModelingConfig, seasonal_period: int = 24) -> float:
    train = frame.loc[frame["split"] == "train"].copy()
    if f"calendar_load_lag_{seasonal_period}" in train.columns:
        seasonal_lag = train[f"calendar_load_lag_{seasonal_period}"]
    else:
        seasonal_lag, _ = _calendar_load_at_offset(
            train,
            offset_hours=seasonal_period,
            config=config,
            missing_label="missing_lag_timestamp",
            ambiguous_label="ambiguous_lag_timestamp",
            allow_current_row=False,
        )
    denominator = (train[config.target_column] - seasonal_lag).abs().dropna().mean()
    return float(denominator) if denominator and np.isfinite(denominator) else np.nan


def metrics_row(
    model: str,
    split: str,
    horizon: int,
    actual: pd.Series | np.ndarray,
    prediction: pd.Series | np.ndarray,
    mase_scale: float,
    feature_set: str,
) -> dict[str, object]:
    actual_series = pd.Series(actual).reset_index(drop=True)
    prediction_series = pd.Series(prediction).reset_index(drop=True)
    valid = actual_series.notna() & prediction_series.notna()
    actual_valid = actual_series.loc[valid].astype(float)
    prediction_valid = prediction_series.loc[valid].astype(float)
    if actual_valid.empty:
        return _empty_metrics_row(model, split, horizon, feature_set)

    mae = mean_absolute_error(actual_valid, prediction_valid)
    rmse = mean_squared_error(actual_valid, prediction_valid) ** 0.5
    nonzero = actual_valid != 0
    mape = (
        (actual_valid.loc[nonzero] - prediction_valid.loc[nonzero]).abs()
        / actual_valid.loc[nonzero].abs()
    ).mean() * 100
    mase = mae / mase_scale if mase_scale and np.isfinite(mase_scale) else np.nan
    return {
        "model": model,
        "feature_set": feature_set,
        "split": split,
        "horizon": horizon,
        "n_obs": int(len(actual_valid)),
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": float(mape),
        "mase": float(mase),
    }


def _empty_metrics_row(
    model: str,
    split: str,
    horizon: int,
    feature_set: str,
) -> dict[str, object]:
    return {
        "model": model,
        "feature_set": feature_set,
        "split": split,
        "horizon": horizon,
        "n_obs": 0,
        "mae": np.nan,
        "rmse": np.nan,
        "mape": np.nan,
        "mase": np.nan,
    }


def _infer_weather_columns(frame: pd.DataFrame, config: ModelingConfig) -> list[str]:
    protected = {
        "source_row_id",
        config.timestamp_column,
        config.target_column,
        "split",
    }
    return [
        column
        for column in frame.columns
        if column not in protected and pd.api.types.is_numeric_dtype(frame[column])
    ]


def _remove_constant_weather_columns(
    frame: pd.DataFrame,
    weather_columns: list[str],
    config: ModelingConfig,
) -> list[str]:
    train = frame.loc[frame["split"] == "train", weather_columns]
    kept = []
    for column in weather_columns:
        series = train[column]
        if series.nunique(dropna=True) <= 1:
            continue
        if float(series.std(skipna=True) or 0.0) <= config.feature_selection.near_constant_std:
            continue
        kept.append(column)
    return kept


def _prune_correlated_weather_columns(
    frame: pd.DataFrame,
    weather_columns: list[str],
    config: ModelingConfig,
) -> list[str]:
    if len(weather_columns) < 2:
        return weather_columns

    train = frame.loc[frame["split"] == "train", weather_columns]
    corr = train.corr(numeric_only=True).abs()
    usefulness = _weather_validation_usefulness(frame, weather_columns, config)
    kept = set(weather_columns)
    threshold = config.feature_selection.correlation_threshold

    pairs: list[tuple[float, str, str]] = []
    for idx, left in enumerate(weather_columns):
        for right in weather_columns[idx + 1 :]:
            value = corr.loc[left, right]
            if pd.notna(value) and value >= threshold:
                pairs.append((float(value), left, right))

    for _, left, right in sorted(pairs, reverse=True):
        if left not in kept or right not in kept:
            continue
        left_score = usefulness.get(left, 0.0)
        right_score = usefulness.get(right, 0.0)
        if left_score > right_score:
            kept.remove(right)
        elif right_score > left_score:
            kept.remove(left)
        else:
            kept.remove(max(left, right))

    return [column for column in weather_columns if column in kept]


def _weather_validation_usefulness(
    frame: pd.DataFrame,
    weather_columns: list[str],
    config: ModelingConfig,
) -> dict[str, float]:
    usefulness: dict[str, float] = {}
    for column in weather_columns:
        scores = []
        for horizon in config.feature_selection.selection_horizons:
            target_column = target_column_for_horizon(horizon)
            subset = _model_frame(
                frame,
                [column],
                horizon,
                "validation",
                config,
            )[[column, target_column]].dropna()
            if len(subset) < 2:
                continue
            corr = subset[column].corr(subset[target_column])
            if pd.notna(corr):
                scores.append(abs(float(corr)))
        usefulness[column] = float(np.mean(scores)) if scores else 0.0
    return usefulness


def _compute_weather_importances(
    frame: pd.DataFrame,
    base_feature_columns: list[str],
    weather_columns: list[str],
    config: ModelingConfig,
) -> pd.DataFrame:
    if not weather_columns:
        return pd.DataFrame(
            columns=[
                "feature",
                "mean_importance",
                "std_importance",
                "horizons_used",
                "rank",
            ]
        )

    records: list[dict[str, object]] = []
    feature_columns = base_feature_columns + weather_columns
    for horizon in config.feature_selection.selection_horizons:
        train_frame = _model_frame(frame, feature_columns, horizon, "train", config)
        validation_frame = _model_frame(
            frame,
            feature_columns,
            horizon,
            "validation",
            config,
        )
        if train_frame.empty or validation_frame.empty:
            continue
        if len(validation_frame) > config.feature_selection.permutation_sample_size:
            validation_frame = validation_frame.sample(
                n=config.feature_selection.permutation_sample_size,
                random_state=config.feature_selection.random_state,
            ).sort_index()
        fit_feature_columns = _informative_training_columns(
            train_frame,
            feature_columns,
        )
        if not fit_feature_columns:
            continue
        model = HistGradientBoostingRegressor(
            max_iter=config.feature_selection.hgb_max_iter,
            learning_rate=0.08,
            max_leaf_nodes=31,
            random_state=config.feature_selection.random_state,
        )
        model.fit(
            train_frame[fit_feature_columns],
            train_frame[target_column_for_horizon(horizon)],
        )
        result = permutation_importance(
            model,
            validation_frame[fit_feature_columns],
            validation_frame[target_column_for_horizon(horizon)],
            scoring="neg_mean_absolute_error",
            n_repeats=config.feature_selection.permutation_repeats,
            random_state=config.feature_selection.random_state,
        )
        for feature, mean, std in zip(
            fit_feature_columns,
            result.importances_mean,
            result.importances_std,
            strict=True,
        ):
            if feature in weather_columns:
                records.append(
                    {
                        "feature": feature,
                        "horizon": horizon,
                        "importance": float(mean),
                        "importance_std": float(std),
                    }
                )

    if not records:
        return pd.DataFrame(
            columns=[
                "feature",
                "mean_importance",
                "std_importance",
                "horizons_used",
                "rank",
            ]
        )

    raw = pd.DataFrame(records)
    grouped = (
        raw.groupby("feature", as_index=False)
        .agg(
            mean_importance=("importance", "mean"),
            std_importance=("importance", "std"),
            horizons_used=("horizon", lambda values: ",".join(str(int(v)) for v in values)),
        )
        .fillna({"std_importance": 0.0})
        .sort_values(["mean_importance", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    grouped["rank"] = np.arange(1, len(grouped) + 1)
    return grouped


def _choose_weather_by_importance(
    importances: pd.DataFrame,
    config: ModelingConfig,
) -> list[str]:
    if importances.empty:
        return []
    ranked = importances.sort_values(
        ["mean_importance", "feature"],
        ascending=[False, True],
    )
    positive = ranked.loc[ranked["mean_importance"] > 0, "feature"].tolist()
    minimum = min(config.feature_selection.min_selected_weather, len(ranked))
    maximum = min(config.feature_selection.max_selected_weather, len(ranked))
    selected = positive[:maximum]
    if len(selected) < minimum:
        selected = ranked["feature"].head(minimum).tolist()
    return selected


def _average_validation_hgb_mae(
    frame: pd.DataFrame,
    feature_columns: list[str],
    config: ModelingConfig,
) -> float:
    scores = []
    for horizon in config.feature_selection.selection_horizons:
        train_frame = _model_frame(frame, feature_columns, horizon, "train", config)
        validation_frame = _model_frame(
            frame,
            feature_columns,
            horizon,
            "validation",
            config,
        )
        if train_frame.empty or validation_frame.empty:
            continue
        fit_feature_columns = _informative_training_columns(
            train_frame,
            feature_columns,
        )
        target_column = target_column_for_horizon(horizon)
        if not fit_feature_columns:
            prediction = np.full(
                len(validation_frame),
                train_frame[target_column].mean(),
            )
            scores.append(
                mean_absolute_error(
                    validation_frame[target_column],
                    prediction,
                )
            )
            continue
        model = HistGradientBoostingRegressor(
            max_iter=config.feature_selection.hgb_max_iter,
            learning_rate=0.08,
            max_leaf_nodes=31,
            random_state=config.feature_selection.random_state,
        )
        model.fit(
            train_frame[fit_feature_columns],
            train_frame[target_column],
        )
        prediction = model.predict(validation_frame[fit_feature_columns])
        scores.append(
            mean_absolute_error(
                validation_frame[target_column],
                prediction,
            )
        )
    return float(np.mean(scores)) if scores else np.inf


def _informative_training_columns(
    train_frame: pd.DataFrame,
    feature_columns: list[str],
) -> list[str]:
    """Keep columns with at least two observed training values."""
    return [
        column
        for column in feature_columns
        if train_frame[column].nunique(dropna=True) > 1
    ]


def _selected_features_frame(
    base_feature_columns: list[str],
    full_weather_columns: list[str],
    selected_weather_columns: list[str],
    chosen_weather_columns: list[str],
    chosen_feature_set: str,
    selected_validation_mae: float,
    full_validation_mae: float,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for feature in base_feature_columns:
        rows.append(
            {
                "feature": feature,
                "kind": "base",
                "in_full_weather_set": True,
                "in_selected_weather_set": True,
                "in_chosen_set": True,
                "chosen_feature_set": chosen_feature_set,
                "selected_validation_mae": selected_validation_mae,
                "full_validation_mae": full_validation_mae,
            }
        )
    for feature in full_weather_columns:
        rows.append(
            {
                "feature": feature,
                "kind": "weather",
                "in_full_weather_set": True,
                "in_selected_weather_set": feature in selected_weather_columns,
                "in_chosen_set": feature in chosen_weather_columns,
                "chosen_feature_set": chosen_feature_set,
                "selected_validation_mae": selected_validation_mae,
                "full_validation_mae": full_validation_mae,
            }
        )
    return pd.DataFrame(rows)


def _model_frame(
    frame: pd.DataFrame,
    feature_columns: list[str],
    horizon: int,
    split_name: str,
    config: ModelingConfig,
) -> pd.DataFrame:
    target_column = target_column_for_horizon(horizon)
    target_timestamp_column = target_timestamp_column_for_horizon(horizon)
    needed = feature_columns + [target_column, "split"]
    if target_timestamp_column in frame.columns:
        needed.append(target_timestamp_column)
    subset = frame.loc[frame["split"] == split_name, needed]
    subset = subset.loc[subset[target_column].notna()]
    if target_timestamp_column in subset.columns:
        if split_name == "train":
            subset = subset.loc[subset[target_timestamp_column] <= config.train_end]
        elif split_name == "validation":
            subset = subset.loc[
                (subset[target_timestamp_column] >= config.validation_start)
                & (subset[target_timestamp_column] <= config.validation_end)
            ]
        elif split_name == "test":
            subset = subset.loc[subset[target_timestamp_column] >= config.test_start]
    return subset


def _calendar_load_at_offset(
    frame: pd.DataFrame,
    offset_hours: int,
    config: ModelingConfig,
    missing_label: str,
    ambiguous_label: str,
    allow_current_row: bool,
) -> tuple[pd.Series, pd.Series]:
    if offset_hours == 0 and allow_current_row:
        values = frame[config.target_column].copy()
        status = pd.Series("ok", index=frame.index, dtype="object")
        return values, status

    lookup_timestamps = pd.to_datetime(frame[config.timestamp_column]) - pd.Timedelta(
        hours=offset_hours
    )
    return _calendar_load_at_lookup_timestamps(
        frame=frame,
        lookup_timestamps=lookup_timestamps,
        config=config,
        missing_label=missing_label,
        ambiguous_label=ambiguous_label,
    )


def _calendar_load_at_lookup_timestamps(
    frame: pd.DataFrame,
    lookup_timestamps: pd.Series,
    config: ModelingConfig,
    missing_label: str,
    ambiguous_label: str,
) -> tuple[pd.Series, pd.Series]:
    timestamps = pd.to_datetime(frame[config.timestamp_column])
    lookup = pd.Series(pd.to_datetime(lookup_timestamps), index=frame.index)
    counts_by_timestamp = timestamps.value_counts(sort=False)
    unique_timestamp_mask = ~timestamps.duplicated(keep=False)
    load_by_unique_timestamp = pd.Series(
        frame.loc[unique_timestamp_mask, config.target_column].to_numpy(),
        index=timestamps.loc[unique_timestamp_mask],
    )

    lookup_counts = lookup.map(counts_by_timestamp).fillna(0).astype(int)
    values = lookup.map(load_by_unique_timestamp).astype(float)
    status = pd.Series(missing_label, index=frame.index, dtype="object")
    status.loc[lookup_counts == 1] = "ok"
    status.loc[lookup_counts > 1] = ambiguous_label
    values.loc[status != "ok"] = np.nan
    return values, status


def _require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

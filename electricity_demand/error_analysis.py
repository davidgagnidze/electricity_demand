from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import ErrorAnalysisConfig
from .modeling import target_status_column_for_horizon, target_timestamp_column_for_horizon


CONTEXT_COLUMNS = [
    "hour",
    "day_of_week",
    "month",
    "day_of_year",
    "is_weekend",
    "is_duplicate_local_timestamp",
    "is_gap_after_previous",
    "is_ambiguous_calendar_hour",
]

BASELINE_LOOKBACK_HOURS = {
    "yesterday_same_hour": 24,
    "last_week_same_hour": 168,
}

MODEL_NAMES = {
    "final_xgboost": "XGBoost",
    "persistence": "Persistence",
    "yesterday_same_hour": "Yesterday same hour",
    "last_week_same_hour": "Last week same hour",
}

OUTLIER_WEATHER_CONTEXT = [
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "rain",
    "snowfall",
    "cloud_cover",
    "wind_speed_10m",
    "weather_code",
]


@dataclass(frozen=True)
class ErrorAnalysisResult:
    enriched_errors: pd.DataFrame
    summary: pd.DataFrame
    by_hour: pd.DataFrame
    by_month: pd.DataFrame
    by_load_bin: pd.DataFrame
    outliers: pd.DataFrame
    model_comparison: pd.DataFrame
    alert_thresholds: pd.DataFrame


def run_error_analysis(config: ErrorAnalysisConfig) -> ErrorAnalysisResult:
    features, predictions = load_error_analysis_inputs(config)
    errors = build_enriched_error_rows(features, predictions, config)
    summary = summarize_errors(errors, config)
    by_hour = summarize_by_group(errors, ["horizon", "hour"])
    by_month = summarize_by_group(errors, ["horizon", "month"])
    by_load_bin = summarize_by_load_bin(errors)
    outliers = top_outliers(errors, config.top_outliers)
    model_comparison = summarize_model_comparison(errors, config)
    alert_thresholds = summarize_alert_thresholds(features, config)
    return ErrorAnalysisResult(
        enriched_errors=errors,
        summary=summary,
        by_hour=by_hour,
        by_month=by_month,
        by_load_bin=by_load_bin,
        outliers=outliers,
        model_comparison=model_comparison,
        alert_thresholds=alert_thresholds,
    )


def load_error_analysis_inputs(
    config: ErrorAnalysisConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not config.modeling_features_path.exists():
        raise FileNotFoundError(
            f"Missing modeling features: {config.modeling_features_path}. "
            "Run the modeling pipeline first."
        )
    if not config.predictions_path.exists():
        raise FileNotFoundError(
            f"Missing final XGBoost predictions: {config.predictions_path}. "
            "Run final XGBoost training first."
        )
    features = pd.read_parquet(config.modeling_features_path)
    predictions = pd.read_parquet(config.predictions_path)
    features[config.timestamp_column] = pd.to_datetime(
        features[config.timestamp_column],
        errors="coerce",
    )
    predictions["timestamp_local"] = pd.to_datetime(
        predictions["timestamp_local"],
        errors="coerce",
    )
    return features, predictions


def build_enriched_error_rows(
    features: pd.DataFrame,
    predictions: pd.DataFrame,
    config: ErrorAnalysisConfig,
) -> pd.DataFrame:
    _require_columns(features, ["model_row_id", config.timestamp_column, "load_current"])
    _require_columns(
        predictions,
        [
            "model_stage",
            "split",
            "horizon",
            "model_row_id",
            "timestamp_local",
            "actual",
            "prediction",
        ],
    )

    filtered_predictions = predictions.loc[
        predictions["model_stage"].eq(config.model_stage)
        & predictions["split"].eq(config.split)
        & predictions["horizon"].isin(config.horizons)
    ].copy()
    if filtered_predictions.empty:
        raise ValueError(
            "No prediction rows matched "
            f"model_stage={config.model_stage!r}, split={config.split!r}, "
            f"horizons={config.horizons}."
        )
    filtered_predictions["timestamp_local"] = pd.to_datetime(
        filtered_predictions["timestamp_local"],
        errors="coerce",
    )

    target_context = []
    for horizon in config.horizons:
        for column in [
            target_timestamp_column_for_horizon(horizon),
            target_status_column_for_horizon(horizon),
        ]:
            if column in features.columns:
                target_context.append(column)

    context_columns = [
        "model_row_id",
        config.timestamp_column,
        config.target_column,
        "load_current",
        "split",
        *[column for column in CONTEXT_COLUMNS if column in features.columns],
        *target_context,
        *[column for column in OUTLIER_WEATHER_CONTEXT if column in features.columns],
    ]
    context = features.loc[:, list(dict.fromkeys(context_columns))].copy()
    context[config.timestamp_column] = pd.to_datetime(
        context[config.timestamp_column],
        errors="coerce",
    )
    merged = filtered_predictions.merge(
        context,
        on="model_row_id",
        how="left",
        suffixes=("", "_feature"),
        validate="many_to_one",
    )

    feature_timestamp_column = f"{config.timestamp_column}_feature"
    if feature_timestamp_column in merged.columns:
        mismatch = (
            merged["timestamp_local"].notna()
            & merged[feature_timestamp_column].notna()
            & merged["timestamp_local"].ne(merged[feature_timestamp_column])
        )
        if bool(mismatch.any()):
            raise ValueError(
                "Prediction timestamps do not match modeling-feature timestamps "
                f"for {int(mismatch.sum())} rows."
            )
        merged = merged.drop(columns=[feature_timestamp_column])

    target_timestamps = pd.Series(pd.NaT, index=merged.index, dtype="datetime64[ns]")
    target_status = pd.Series("", index=merged.index, dtype="object")
    for horizon in config.horizons:
        horizon_mask = merged["horizon"].eq(horizon)
        timestamp_column = target_timestamp_column_for_horizon(horizon)
        status_column = target_status_column_for_horizon(horizon)
        if timestamp_column in merged.columns:
            target_timestamps.loc[horizon_mask] = pd.to_datetime(
                merged.loc[horizon_mask, timestamp_column],
                errors="coerce",
            )
        if status_column in merged.columns:
            target_status.loc[horizon_mask] = merged.loc[horizon_mask, status_column]

    merged["target_timestamp"] = target_timestamps
    merged["target_status"] = target_status.replace("", np.nan)
    merged["persistence_prediction"] = merged["load_current"].astype(float)
    merged["persistence_status"] = np.where(
        merged["persistence_prediction"].notna(),
        "ok",
        "missing_baseline_value",
    )
    for baseline_name, lookback_hours in BASELINE_LOOKBACK_HOURS.items():
        baseline_lookup = merged["target_timestamp"] - pd.Timedelta(
            hours=lookback_hours,
        )
        values, status = _lookup_load_by_timestamp(features, baseline_lookup, config)
        merged[f"{baseline_name}_prediction"] = values
        merged[f"{baseline_name}_status"] = status

    merged["xgb_residual"] = merged["prediction"].astype(float) - merged["actual"].astype(float)
    merged["xgb_abs_error"] = merged["xgb_residual"].abs()
    merged["xgb_pct_error"] = _percentage_error(
        merged["actual"],
        merged["prediction"],
    )
    merged["persistence_residual"] = (
        merged["persistence_prediction"].astype(float) - merged["actual"].astype(float)
    )
    merged["persistence_abs_error"] = merged["persistence_residual"].abs()
    merged["persistence_pct_error"] = _percentage_error(
        merged["actual"],
        merged["persistence_prediction"],
    )
    for baseline_name in BASELINE_LOOKBACK_HOURS:
        prediction_column = f"{baseline_name}_prediction"
        merged[f"{baseline_name}_residual"] = (
            merged[prediction_column].astype(float) - merged["actual"].astype(float)
        )
        merged[f"{baseline_name}_abs_error"] = merged[
            f"{baseline_name}_residual"
        ].abs()
        merged[f"{baseline_name}_pct_error"] = _percentage_error(
            merged["actual"],
            merged[prediction_column],
        )
    merged["abs_error_improvement_mw"] = (
        merged["persistence_abs_error"] - merged["xgb_abs_error"]
    )
    merged["relative_abs_error_reduction"] = np.where(
        merged["persistence_abs_error"] > 0,
        merged["abs_error_improvement_mw"] / merged["persistence_abs_error"],
        np.nan,
    )
    merged["xgb_beats_persistence"] = (
        merged["xgb_abs_error"] < merged["persistence_abs_error"]
    ).astype(int)

    return merged.sort_values(["horizon", "timestamp_local"]).reset_index(drop=True)


def summarize_errors(errors: pd.DataFrame, config: ErrorAnalysisConfig) -> pd.DataFrame:
    rows = []
    for horizon, group in errors.groupby("horizon", sort=True):
        row = _summary_row(group)
        row.update({"horizon": int(horizon)})
        for threshold in config.thresholds_mw:
            threshold_key = _threshold_key(threshold)
            row[f"xgb_abs_error_gt_{threshold_key}_count"] = int(
                group["xgb_abs_error"].gt(threshold).sum()
            )
            row[f"xgb_abs_error_gt_{threshold_key}_rate"] = float(
                group["xgb_abs_error"].gt(threshold).mean()
            )
            row[f"persistence_abs_error_gt_{threshold_key}_count"] = int(
                group["persistence_abs_error"].gt(threshold).sum()
            )
            row[f"persistence_abs_error_gt_{threshold_key}_rate"] = float(
                group["persistence_abs_error"].gt(threshold).mean()
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("horizon").reset_index(drop=True)


def summarize_by_group(errors: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    rows = []
    for values, group in errors.groupby(group_columns, sort=True, observed=True):
        if not isinstance(values, tuple):
            values = (values,)
        row = {column: value for column, value in zip(group_columns, values, strict=True)}
        row.update(_compact_group_metrics(group))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_by_load_bin(errors: pd.DataFrame, bins: int = 5) -> pd.DataFrame:
    frames = []
    for horizon, group in errors.groupby("horizon", sort=True):
        group = group.copy()
        unique_actuals = group["actual"].nunique(dropna=True)
        if unique_actuals < 2:
            continue
        bin_count = min(bins, unique_actuals)
        group["actual_load_bin"] = pd.qcut(
            group["actual"],
            q=bin_count,
            duplicates="drop",
        )
        grouped = summarize_by_group(group, ["horizon", "actual_load_bin"])
        grouped["actual_min"] = [
            float(interval.left) for interval in grouped["actual_load_bin"]
        ]
        grouped["actual_max"] = [
            float(interval.right) for interval in grouped["actual_load_bin"]
        ]
        grouped["actual_load_bin"] = grouped["actual_load_bin"].astype(str)
        frames.append(grouped)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def summarize_model_comparison(
    errors: pd.DataFrame,
    config: ErrorAnalysisConfig,
) -> pd.DataFrame:
    rows = []
    for horizon, horizon_frame in errors.groupby("horizon", sort=True):
        xgb_metrics = _model_metrics(
            horizon_frame,
            model_key="final_xgboost",
            prediction_column="prediction",
            residual_column="xgb_residual",
            abs_error_column="xgb_abs_error",
            pct_error_column="xgb_pct_error",
            status_column=None,
            thresholds_mw=config.thresholds_mw,
        )
        xgb_mae = xgb_metrics["mae"]
        rows.append({"horizon": int(horizon), **xgb_metrics})

        for baseline_name in ["persistence", *BASELINE_LOOKBACK_HOURS.keys()]:
            metrics = _model_metrics(
                horizon_frame,
                model_key=baseline_name,
                prediction_column=f"{baseline_name}_prediction",
                residual_column=f"{baseline_name}_residual",
                abs_error_column=f"{baseline_name}_abs_error",
                pct_error_column=f"{baseline_name}_pct_error",
                status_column=f"{baseline_name}_status",
                thresholds_mw=config.thresholds_mw,
            )
            metrics["mae_delta_vs_xgb"] = (
                metrics["mae"] - xgb_mae
                if np.isfinite(metrics["mae"]) and np.isfinite(xgb_mae)
                else np.nan
            )
            metrics["xgb_mae_reduction_vs_model_pct"] = (
                (metrics["mae"] - xgb_mae) / metrics["mae"] * 100
                if metrics["mae"]
                and np.isfinite(metrics["mae"])
                and np.isfinite(xgb_mae)
                else np.nan
            )
            rows.append({"horizon": int(horizon), **metrics})

    comparison = pd.DataFrame(rows)
    if comparison.empty:
        return comparison
    return comparison.sort_values(["horizon", "mae", "model_key"]).reset_index(
        drop=True,
    )


def summarize_alert_thresholds(
    features: pd.DataFrame,
    config: ErrorAnalysisConfig,
) -> pd.DataFrame:
    _require_columns(features, [config.target_column, "split"])
    load = pd.to_numeric(
        features.loc[features["split"].eq("train"), config.target_column],
        errors="coerce",
    ).dropna()
    if load.empty:
        raise ValueError("Cannot compute alert thresholds because train split is empty.")
    rows = [
        {"scope": "train", "threshold": "min", "load_mw": float(load.min())},
        {
            "scope": "train",
            "threshold": "p50",
            "load_mw": float(load.quantile(0.50)),
        },
        {
            "scope": "train",
            "threshold": "p75",
            "load_mw": float(load.quantile(0.75)),
        },
        {
            "scope": "train",
            "threshold": "p90",
            "load_mw": float(load.quantile(0.90)),
        },
        {
            "scope": "train",
            "threshold": "p95",
            "load_mw": float(load.quantile(0.95)),
        },
        {
            "scope": "train",
            "threshold": "p99",
            "load_mw": float(load.quantile(0.99)),
        },
        {"scope": "train", "threshold": "max", "load_mw": float(load.max())},
        {"scope": "train", "threshold": "mean", "load_mw": float(load.mean())},
    ]
    return pd.DataFrame(rows)


def top_outliers(errors: pd.DataFrame, top_n: int) -> pd.DataFrame:
    rows = []
    context_columns = [
        "horizon",
        "timestamp_local",
        "target_timestamp",
        "actual",
        "prediction",
        "xgb_residual",
        "xgb_abs_error",
        "persistence_prediction",
        "persistence_residual",
        "persistence_abs_error",
        "yesterday_same_hour_prediction",
        "yesterday_same_hour_abs_error",
        "last_week_same_hour_prediction",
        "last_week_same_hour_abs_error",
        "abs_error_improvement_mw",
        "xgb_beats_persistence",
        "hour",
        "day_of_week",
        "month",
        "is_weekend",
        "is_duplicate_local_timestamp",
        "is_gap_after_previous",
        "is_ambiguous_calendar_hour",
        *OUTLIER_WEATHER_CONTEXT,
    ]
    for horizon, group in errors.groupby("horizon", sort=True):
        subset = (
            group.sort_values("xgb_abs_error", ascending=False)
            .head(top_n)
            .copy()
        )
        subset["outlier_rank"] = np.arange(1, len(subset) + 1)
        columns = ["outlier_rank", *[column for column in context_columns if column in subset.columns]]
        rows.append(subset.loc[:, columns])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def write_error_analysis_outputs(
    result: ErrorAnalysisResult,
    config: ErrorAnalysisConfig,
) -> None:
    _ensure_parent(config.enriched_errors_path)
    result.enriched_errors.to_parquet(config.enriched_errors_path, index=False)
    _ensure_parent(config.summary_path)
    result.summary.to_csv(config.summary_path, index=False)
    _ensure_parent(config.by_hour_path)
    result.by_hour.to_csv(config.by_hour_path, index=False)
    _ensure_parent(config.by_month_path)
    result.by_month.to_csv(config.by_month_path, index=False)
    _ensure_parent(config.by_load_bin_path)
    result.by_load_bin.to_csv(config.by_load_bin_path, index=False)
    _ensure_parent(config.outliers_path)
    result.outliers.to_csv(config.outliers_path, index=False)
    _ensure_parent(config.model_comparison_path)
    result.model_comparison.to_csv(config.model_comparison_path, index=False)
    _ensure_parent(config.alert_thresholds_path)
    result.alert_thresholds.to_csv(
        config.alert_thresholds_path,
        index=False,
    )


def _summary_row(group: pd.DataFrame) -> dict[str, Any]:
    row = _compact_group_metrics(group)
    row.update(
        {
            "actual_mean_mw": float(group["actual"].mean()),
            "actual_std_mw": float(group["actual"].std()),
            "actual_min_mw": float(group["actual"].min()),
            "actual_max_mw": float(group["actual"].max()),
            "xgb_p50_abs_error": _quantile(group["xgb_abs_error"], 0.50),
            "xgb_p75_abs_error": _quantile(group["xgb_abs_error"], 0.75),
            "xgb_p90_abs_error": _quantile(group["xgb_abs_error"], 0.90),
            "xgb_p95_abs_error": _quantile(group["xgb_abs_error"], 0.95),
            "xgb_p99_abs_error": _quantile(group["xgb_abs_error"], 0.99),
            "xgb_max_abs_error": float(group["xgb_abs_error"].max()),
            "persistence_p50_abs_error": _quantile(
                group["persistence_abs_error"],
                0.50,
            ),
            "persistence_p75_abs_error": _quantile(
                group["persistence_abs_error"],
                0.75,
            ),
            "persistence_p90_abs_error": _quantile(
                group["persistence_abs_error"],
                0.90,
            ),
            "persistence_p95_abs_error": _quantile(
                group["persistence_abs_error"],
                0.95,
            ),
            "persistence_p99_abs_error": _quantile(
                group["persistence_abs_error"],
                0.99,
            ),
            "persistence_max_abs_error": float(group["persistence_abs_error"].max()),
        }
    )
    return row


def _compact_group_metrics(group: pd.DataFrame) -> dict[str, Any]:
    persistence_mae = float(group["persistence_abs_error"].mean())
    xgb_mae = float(group["xgb_abs_error"].mean())
    mae_reduction = persistence_mae - xgb_mae
    return {
        "n_obs": int(len(group)),
        "xgb_mae": xgb_mae,
        "xgb_rmse": _rmse(group["xgb_residual"]),
        "xgb_bias": float(group["xgb_residual"].mean()),
        "xgb_mape": float(group["xgb_pct_error"].mean()),
        "persistence_mae": persistence_mae,
        "persistence_rmse": _rmse(group["persistence_residual"]),
        "persistence_bias": float(group["persistence_residual"].mean()),
        "persistence_mape": float(group["persistence_pct_error"].mean()),
        "mae_reduction_mw": mae_reduction,
        "mae_reduction_pct": (
            float(mae_reduction / persistence_mae * 100)
            if persistence_mae
            else np.nan
        ),
        "xgb_beats_persistence_rate": float(group["xgb_beats_persistence"].mean()),
        "mean_abs_error_improvement_mw": float(
            group["abs_error_improvement_mw"].mean()
        ),
    }


def _percentage_error(actual: pd.Series, prediction: pd.Series) -> pd.Series:
    actual_values = actual.astype(float)
    prediction_values = prediction.astype(float)
    return np.where(
        actual_values.ne(0),
        (prediction_values - actual_values).abs() / actual_values.abs() * 100,
        np.nan,
    )


def _model_metrics(
    frame: pd.DataFrame,
    model_key: str,
    prediction_column: str,
    residual_column: str,
    abs_error_column: str,
    pct_error_column: str,
    status_column: str | None,
    thresholds_mw: list[float],
) -> dict[str, Any]:
    _require_columns(
        frame,
        [
            "actual",
            prediction_column,
            residual_column,
            abs_error_column,
            pct_error_column,
        ],
    )
    valid = frame["actual"].notna() & frame[prediction_column].notna()
    valid_frame = frame.loc[valid]
    total_rows = len(frame)
    row: dict[str, Any] = {
        "model_key": model_key,
        "model_name": MODEL_NAMES[model_key],
        "n_possible": int(total_rows),
        "n_obs": int(len(valid_frame)),
        "coverage_rate": float(len(valid_frame) / total_rows) if total_rows else np.nan,
    }
    if status_column is not None and status_column in frame.columns:
        status_counts = frame[status_column].fillna("missing").value_counts()
        row["ok_status_count"] = int(status_counts.get("ok", 0))
        row["missing_status_count"] = int(
            status_counts.get("missing_baseline_timestamp", 0)
        )
        row["ambiguous_status_count"] = int(
            status_counts.get("ambiguous_baseline_timestamp", 0)
        )
    else:
        row["ok_status_count"] = int(len(valid_frame))
        row["missing_status_count"] = 0
        row["ambiguous_status_count"] = 0

    row["mae_delta_vs_xgb"] = 0.0 if model_key == "final_xgboost" else np.nan
    row["xgb_mae_reduction_vs_model_pct"] = (
        0.0 if model_key == "final_xgboost" else np.nan
    )
    if valid_frame.empty:
        row.update(
            {
                "mae": np.nan,
                "rmse": np.nan,
                "bias": np.nan,
                "mape": np.nan,
                "p50_abs_error": np.nan,
                "p90_abs_error": np.nan,
                "p95_abs_error": np.nan,
                "p99_abs_error": np.nan,
                "max_abs_error": np.nan,
            }
        )
        return row

    abs_error = valid_frame[abs_error_column].astype(float)
    residual = valid_frame[residual_column].astype(float)
    row.update(
        {
            "mae": float(abs_error.mean()),
            "rmse": _rmse(residual),
            "bias": float(residual.mean()),
            "mape": float(valid_frame[pct_error_column].mean()),
            "p50_abs_error": _quantile(abs_error, 0.50),
            "p90_abs_error": _quantile(abs_error, 0.90),
            "p95_abs_error": _quantile(abs_error, 0.95),
            "p99_abs_error": _quantile(abs_error, 0.99),
            "max_abs_error": float(abs_error.max()),
        }
    )
    for threshold in thresholds_mw:
        key = _threshold_key(threshold)
        row[f"abs_error_gt_{key}_count"] = int(abs_error.gt(threshold).sum())
        row[f"abs_error_gt_{key}_rate"] = float(abs_error.gt(threshold).mean())
    return row


def _lookup_load_by_timestamp(
    features: pd.DataFrame,
    lookup_timestamps: pd.Series,
    config: ErrorAnalysisConfig,
) -> tuple[pd.Series, pd.Series]:
    _require_columns(features, [config.timestamp_column, config.target_column])
    timestamps = pd.to_datetime(features[config.timestamp_column])
    lookup = pd.Series(pd.to_datetime(lookup_timestamps), index=lookup_timestamps.index)
    counts_by_timestamp = timestamps.value_counts(sort=False)
    unique_timestamp_mask = ~timestamps.duplicated(keep=False)
    load_by_unique_timestamp = pd.Series(
        pd.to_numeric(
            features.loc[unique_timestamp_mask, config.target_column],
            errors="coerce",
        ).to_numpy(),
        index=timestamps.loc[unique_timestamp_mask],
    )

    lookup_counts = lookup.map(counts_by_timestamp).fillna(0).astype(int)
    values = lookup.map(load_by_unique_timestamp).astype(float)
    status = pd.Series("missing_baseline_timestamp", index=lookup.index, dtype="object")
    status.loc[lookup_counts == 1] = "ok"
    status.loc[lookup_counts > 1] = "ambiguous_baseline_timestamp"
    values.loc[status != "ok"] = np.nan
    return values, status


def _rmse(residual: pd.Series) -> float:
    return float(np.sqrt(np.mean(np.square(residual.astype(float)))))


def _quantile(series: pd.Series, value: float) -> float:
    return float(series.quantile(value))


def _threshold_key(threshold: float) -> str:
    if float(threshold).is_integer():
        return f"{int(threshold)}mw"
    return f"{str(threshold).replace('.', '_')}mw"


def _require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

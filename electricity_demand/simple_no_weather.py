from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .modeling import target_in_same_split


DEFAULT_FEATURES_PATH = Path("data/modeling/dayton_modeling_features.parquet")
DEFAULT_THRESHOLDS_PATH = Path("data/modeling/final_xgboost_alert_thresholds.csv")
DEFAULT_OUTPUT_PATH = Path("data/modeling/simple_no_weather_trial_metrics.csv")
DEFAULT_HORIZONS = [1, 24]


FEATURE_SETS = {
    "current_hour": ["load_current", "hour_sin", "hour_cos"],
    "tiny_load_time": [
        "load_current",
        "hour_sin",
        "hour_cos",
        "day_of_week_sin",
        "day_of_week_cos",
        "is_weekend",
        "month_sin",
        "month_cos",
    ],
    "load_calendar_no_weather": [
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
        "sequence_load_lag_1",
        "sequence_load_lag_24",
        "sequence_load_lag_168",
        "calendar_load_lag_1",
        "calendar_load_lag_24",
        "calendar_load_lag_168",
        "calendar_load_lag_1_is_missing_or_ambiguous",
        "calendar_load_lag_24_is_missing_or_ambiguous",
        "calendar_load_lag_168_is_missing_or_ambiguous",
        "sequence_load_rolling_mean_24",
        "sequence_load_rolling_std_24",
        "sequence_load_rolling_mean_168",
        "sequence_load_rolling_std_168",
    ],
}


@dataclass(frozen=True)
class BenchmarkResult:
    metrics: pd.DataFrame


def run_simple_no_weather_benchmark(
    features: pd.DataFrame,
    thresholds: pd.DataFrame,
    horizons: Iterable[int] = DEFAULT_HORIZONS,
) -> BenchmarkResult:
    p95 = _threshold_value(thresholds, "p95")
    p99 = _threshold_value(thresholds, "p99")
    _validate_feature_sets(features)

    rows: list[dict[str, object]] = []
    for horizon in horizons:
        for feature_set, columns in FEATURE_SETS.items():
            splits = _split_frames(features, horizon, columns)
            rows.extend(_evaluate_persistence(splits, horizon, feature_set, columns, p95, p99))
            rows.extend(_evaluate_ridge_delta(splits, horizon, feature_set, columns, p95, p99))
            rows.extend(_evaluate_hgb(splits, horizon, feature_set, columns, p95, p99))
            rows.extend(_evaluate_xgboost(splits, horizon, feature_set, columns, p95, p99))
    return BenchmarkResult(metrics=pd.DataFrame(rows))


def load_inputs(
    features_path: Path = DEFAULT_FEATURES_PATH,
    thresholds_path: Path = DEFAULT_THRESHOLDS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not features_path.exists():
        raise FileNotFoundError(f"Missing modeling features: {features_path}")
    if not thresholds_path.exists():
        raise FileNotFoundError(f"Missing alert thresholds: {thresholds_path}")
    return pd.read_parquet(features_path), pd.read_csv(thresholds_path)


def write_outputs(result: BenchmarkResult, output_path: Path = DEFAULT_OUTPUT_PATH) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.metrics.to_csv(output_path, index=False)


def _split_frames(
    features: pd.DataFrame,
    horizon: int,
    columns: list[str],
) -> dict[str, pd.DataFrame]:
    target = _target_column(horizon)
    status = _target_status_column(horizon)
    mask = (
        features[status].eq("ok")
        & features[target].notna()
        & features[columns].notna().all(axis=1)
        & target_in_same_split(features, horizon)
    )
    frame = features.loc[mask].copy()
    splits = {name: frame.loc[frame["split"].eq(name)].copy() for name in ["train", "validation", "test"]}
    if any(split.empty for split in splits.values()):
        raise ValueError(f"Not enough rows for h{horizon} with feature set {columns}.")
    return splits


def _evaluate_persistence(
    splits: dict[str, pd.DataFrame],
    horizon: int,
    feature_set: str,
    columns: list[str],
    p95: float,
    p99: float,
) -> list[dict[str, object]]:
    rows = []
    for split in ["validation", "test"]:
        frame = splits[split]
        rows.append(
            _metric_row(
                actual=frame[_target_column(horizon)].astype(float),
                predicted=frame["load_current"].astype(float),
                horizon=horizon,
                model="persistence",
                feature_set=feature_set,
                split=split,
                feature_count=len(columns),
                fit_seconds=0.0,
                p95=p95,
                p99=p99,
            )
        )
    return rows


def _evaluate_ridge_delta(
    splits: dict[str, pd.DataFrame],
    horizon: int,
    feature_set: str,
    columns: list[str],
    p95: float,
    p99: float,
) -> list[dict[str, object]]:
    train = splits["train"]
    target = _target_column(horizon)
    start = time.perf_counter()
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-3, 4, 16)),
    )
    model.fit(train[columns], train[target].astype(float) - train["load_current"].astype(float))
    fit_seconds = time.perf_counter() - start
    return _evaluate_model(
        model=model,
        splits=splits,
        horizon=horizon,
        model_name="ridge_delta",
        feature_set=feature_set,
        columns=columns,
        fit_seconds=fit_seconds,
        p95=p95,
        p99=p99,
        target_mode="delta",
    )


def _evaluate_hgb(
    splits: dict[str, pd.DataFrame],
    horizon: int,
    feature_set: str,
    columns: list[str],
    p95: float,
    p99: float,
) -> list[dict[str, object]]:
    rows = []
    for target_mode in ["direct", "delta"]:
        train = splits["train"]
        target = _target_column(horizon)
        y_train = train[target].astype(float)
        if target_mode == "delta":
            y_train = y_train - train["load_current"].astype(float)
        start = time.perf_counter()
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingRegressor(
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=31,
                random_state=42,
            ),
        )
        model.fit(train[columns], y_train)
        fit_seconds = time.perf_counter() - start
        rows.extend(
            _evaluate_model(
                model=model,
                splits=splits,
                horizon=horizon,
                model_name=f"hgb_{target_mode}",
                feature_set=feature_set,
                columns=columns,
                fit_seconds=fit_seconds,
                p95=p95,
                p99=p99,
                target_mode=target_mode,
            )
        )
    return rows


def _evaluate_xgboost(
    splits: dict[str, pd.DataFrame],
    horizon: int,
    feature_set: str,
    columns: list[str],
    p95: float,
    p99: float,
) -> list[dict[str, object]]:
    try:
        from xgboost import XGBRegressor
    except ImportError:
        return []

    rows = []
    for target_mode in ["direct", "delta"]:
        train = splits["train"]
        validation = splits["validation"]
        target = _target_column(horizon)
        y_train = train[target].astype(float)
        y_validation = validation[target].astype(float)
        if target_mode == "delta":
            y_train = y_train - train["load_current"].astype(float)
            y_validation = y_validation - validation["load_current"].astype(float)
        start = time.perf_counter()
        model = XGBRegressor(
            objective="reg:squarederror",
            eval_metric="mae",
            n_estimators=800,
            learning_rate=0.03,
            max_depth=3,
            min_child_weight=3.0,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=3.0,
            reg_alpha=0.01,
            tree_method="hist",
            random_state=42,
            n_jobs=2,
            early_stopping_rounds=50,
        )
        model.fit(
            train[columns],
            y_train,
            eval_set=[(validation[columns], y_validation)],
            verbose=False,
        )
        fit_seconds = time.perf_counter() - start
        rows.extend(
            _evaluate_model(
                model=model,
                splits=splits,
                horizon=horizon,
                model_name=f"xgboost_{target_mode}",
                feature_set=feature_set,
                columns=columns,
                fit_seconds=fit_seconds,
                p95=p95,
                p99=p99,
                target_mode=target_mode,
            )
        )
    return rows


def _evaluate_model(
    model,
    splits: dict[str, pd.DataFrame],
    horizon: int,
    model_name: str,
    feature_set: str,
    columns: list[str],
    fit_seconds: float,
    p95: float,
    p99: float,
    target_mode: str,
) -> list[dict[str, object]]:
    rows = []
    for split in ["validation", "test"]:
        frame = splits[split]
        predicted = model.predict(frame[columns])
        if target_mode == "delta":
            predicted = frame["load_current"].astype(float).to_numpy() + predicted
        rows.append(
            _metric_row(
                actual=frame[_target_column(horizon)].astype(float),
                predicted=predicted,
                horizon=horizon,
                model=model_name,
                feature_set=feature_set,
                split=split,
                feature_count=len(columns),
                fit_seconds=fit_seconds,
                p95=p95,
                p99=p99,
            )
        )
    return rows


def _metric_row(
    actual: pd.Series,
    predicted,
    horizon: int,
    model: str,
    feature_set: str,
    split: str,
    feature_count: int,
    fit_seconds: float,
    p95: float,
    p99: float,
) -> dict[str, object]:
    actual_values = actual.astype(float).to_numpy()
    prediction_values = np.asarray(predicted, dtype=float)
    error = prediction_values - actual_values
    abs_error = np.abs(error)
    p95_risk = _risk_counts(actual_values, prediction_values, p95)
    p99_risk = _risk_counts(actual_values, prediction_values, p99)
    return {
        "horizon": horizon,
        "model": model,
        "feature_set": feature_set,
        "split": split,
        "n_obs": len(actual_values),
        "feature_count": feature_count,
        "fit_seconds": fit_seconds,
        "mae": float(mean_absolute_error(actual_values, prediction_values)),
        "rmse": float(math.sqrt(mean_squared_error(actual_values, prediction_values))),
        "bias": float(error.mean()),
        "p95_abs_error": float(np.quantile(abs_error, 0.95)),
        "p99_abs_error": float(np.quantile(abs_error, 0.99)),
        **{f"p95_{key}": value for key, value in p95_risk.items()},
        **{f"p99_{key}": value for key, value in p99_risk.items()},
    }


def _risk_counts(actual: np.ndarray, predicted: np.ndarray, threshold: float) -> dict[str, float]:
    actual_high = actual >= threshold
    predicted_high = predicted >= threshold
    true_positive = int((actual_high & predicted_high).sum())
    false_positive = int((~actual_high & predicted_high).sum())
    false_negative = int((actual_high & ~predicted_high).sum())
    predicted_count = true_positive + false_positive
    actual_count = true_positive + false_negative
    return {
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "precision": true_positive / predicted_count if predicted_count else 0.0,
        "recall": true_positive / actual_count if actual_count else 0.0,
    }


def _threshold_value(thresholds: pd.DataFrame, threshold: str) -> float:
    match = thresholds.loc[
        thresholds["scope"].eq("train") & thresholds["threshold"].eq(threshold),
        "load_mw",
    ]
    if match.empty:
        raise ValueError(f"Missing threshold row: {threshold}")
    return float(match.iloc[0])


def _validate_feature_sets(features: pd.DataFrame) -> None:
    missing = {
        name: [column for column in columns if column not in features.columns]
        for name, columns in FEATURE_SETS.items()
    }
    missing = {name: columns for name, columns in missing.items() if columns}
    if missing:
        raise ValueError(f"Missing required no-weather features: {missing}")


def _target_column(horizon: int) -> str:
    return f"target_h{horizon}"


def _target_status_column(horizon: int) -> str:
    return f"target_h{horizon}_status"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m electricity_demand.simple_no_weather",
        description="Run simple no-weather Dayton forecasting benchmarks.",
    )
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--horizons", nargs="+", type=int, default=DEFAULT_HORIZONS)
    args = parser.parse_args(argv)

    try:
        features, thresholds = load_inputs(args.features, args.thresholds)
        result = run_simple_no_weather_benchmark(features, thresholds, args.horizons)
        write_outputs(result, args.output)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    test = result.metrics.loc[result.metrics["split"].eq("test")]
    best = test.sort_values(["horizon", "mae"]).groupby("horizon").head(3)
    print(best[["horizon", "model", "feature_set", "mae", "rmse", "p95_abs_error"]].to_string(index=False))
    print(f"Wrote metrics: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

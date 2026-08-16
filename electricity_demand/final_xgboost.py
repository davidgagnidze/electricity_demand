from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import ParameterSampler

from .config import FinalXGBoostConfig
from .modeling import (
    target_column_for_horizon,
    target_in_same_split,
    target_status_column_for_horizon,
    target_timestamp_column_for_horizon,
)


FINAL_XGBOOST_MODEL_NAME = "final_xgboost_selected_weather"
FINAL_XGBOOST_FEATURE_SET = "selected_weather"
INT_PARAMS = {"n_estimators", "max_depth", "max_bin"}


def load_xgboost_inputs(
    config: FinalXGBoostConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not config.modeling_features_path.exists():
        raise FileNotFoundError(
            f"Missing modeling features: {config.modeling_features_path}. "
            "Run the modeling pipeline first."
        )
    if not config.selected_features_path.exists():
        raise FileNotFoundError(
            f"Missing selected features: {config.selected_features_path}. "
            "Run the modeling pipeline first."
        )
    features = pd.read_parquet(config.modeling_features_path)
    features[config.timestamp_column] = pd.to_datetime(features[config.timestamp_column])
    return features, pd.read_csv(config.selected_features_path)


def xgboost_feature_columns(
    features: pd.DataFrame,
    selected_features: pd.DataFrame,
) -> list[str]:
    _require_columns(selected_features, ["feature", "in_chosen_set"])
    chosen = selected_features.loc[_as_bool_mask(selected_features["in_chosen_set"])]
    columns = []
    for column in chosen["feature"].drop_duplicates():
        name = str(column)
        if name not in features.columns:
            continue
        if name.startswith("target_") or name.endswith(("_status", "_timestamp")):
            continue
        if pd.api.types.is_numeric_dtype(features[name]):
            columns.append(name)
    if not columns:
        raise ValueError("No usable XGBoost feature columns were found.")
    return columns


@dataclass(frozen=True)
class FinalXGBoostRunResult:
    metrics: pd.DataFrame
    hpo_trials: pd.DataFrame
    predictions: pd.DataFrame
    feature_importance: pd.DataFrame
    selected_params: pd.DataFrame
    feature_columns: pd.DataFrame
    manifest: dict[str, Any]
    model_paths: list[Path]


def run_final_xgboost_training(config: FinalXGBoostConfig) -> FinalXGBoostRunResult:
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise ImportError(
            "xgboost is required for final training. Install it with `pip install xgboost`."
        ) from exc

    features, selected_features = load_xgboost_inputs(config)
    feature_columns = xgboost_feature_columns(features, selected_features)
    mase_scale = _mase_denominator(features, config)

    metric_rows: list[dict[str, Any]] = []
    hpo_rows: list[dict[str, Any]] = []
    prediction_rows: list[pd.DataFrame] = []
    importance_rows: list[dict[str, Any]] = []
    selected_param_rows: list[dict[str, Any]] = []
    model_paths: list[Path] = []

    for horizon in config.horizons:
        train = _model_frame(features, feature_columns, horizon, "train", config)
        validation = _model_frame(features, feature_columns, horizon, "validation", config)
        test = _model_frame(features, feature_columns, horizon, "test", config)
        if train.empty or validation.empty or test.empty:
            raise ValueError(
                f"Not enough train/validation/test rows for final XGBoost h{horizon}."
            )

        candidates = build_hpo_candidates(config)
        fitted_candidates: list[tuple[pd.Series, Any]] = []

        for candidate in candidates:
            params = candidate["params"]
            trial_row = {
                "horizon": horizon,
                "trial_id": candidate["trial_id"],
                "candidate_source": candidate["candidate_source"],
                "status": "ok",
                "error": "",
                **params,
            }
            try:
                model = XGBRegressor(
                    **_xgb_constructor_params(
                        params,
                        config,
                        early_stopping=True,
                    )
                )
                model.fit(
                    train[feature_columns],
                    train[target_column_for_horizon(horizon)],
                    eval_set=[
                        (
                            validation[feature_columns],
                            validation[target_column_for_horizon(horizon)],
                        )
                    ],
                    verbose=False,
                )
                validation_prediction = _predict(model, validation[feature_columns])
                metrics = _metrics_values(
                    validation[target_column_for_horizon(horizon)].astype(float),
                    pd.Series(validation_prediction, index=validation.index),
                    mase_scale=mase_scale,
                )
                trial_row.update(
                    {
                        "validation_n_obs": int(len(validation)),
                        "validation_mae": metrics["mae"],
                        "validation_rmse": metrics["rmse"],
                        "validation_mape": metrics["mape"],
                        "validation_mase": metrics["mase"],
                        "best_iteration": _best_iteration(model),
                        "best_score": _best_score(model),
                    }
                )
                fitted_candidates.append((pd.Series(trial_row), model))
            except Exception as exc:  # noqa: BLE001 - record failed HPO candidates.
                trial_row.update(
                    {
                        "status": "candidate_failed",
                        "error": str(exc),
                        "validation_n_obs": 0,
                        "validation_mae": np.nan,
                        "validation_rmse": np.nan,
                        "validation_mape": np.nan,
                        "validation_mase": np.nan,
                        "best_iteration": np.nan,
                        "best_score": np.nan,
                    }
                )
            hpo_rows.append(trial_row)

        if not fitted_candidates:
            raise ValueError(f"All final XGBoost HPO candidates failed for h{horizon}.")

        best_trial = select_best_hpo_trial(
            pd.DataFrame([row for row, _ in fitted_candidates])
        )
        selected_trial_id = int(best_trial["trial_id"])
        selection_model = _model_for_trial(fitted_candidates, selected_trial_id)
        selected_params = {
            key: best_trial[key]
            for key in config.training.baseline_params
            if key in best_trial
        }
        selected_params = _normalize_params(selected_params)
        deployment_n_estimators = int(best_trial["best_iteration"]) + 1
        selected_params["n_estimators"] = deployment_n_estimators

        for split_name, split_frame in [("validation", validation), ("test", test)]:
            prediction = _predict(selection_model, split_frame[feature_columns])
            metric_rows.append(
                _metrics_row(
                    model_stage="selection_model",
                    split_name=split_name,
                    horizon=horizon,
                    actual=split_frame[target_column_for_horizon(horizon)].astype(float),
                    predicted=pd.Series(prediction, index=split_frame.index),
                    mase_scale=mase_scale,
                )
            )
            prediction_rows.append(
                _prediction_frame(
                    model_stage="selection_model",
                    split_name=split_name,
                    horizon=horizon,
                    frame=split_frame,
                    actual=split_frame[target_column_for_horizon(horizon)].astype(float),
                    prediction=prediction,
                    config=config,
                )
            )

        train_validation = pd.concat([train, validation], ignore_index=True)
        final_model = XGBRegressor(
            **_xgb_constructor_params(
                selected_params,
                config,
                early_stopping=False,
            )
        )
        final_model.fit(
            train_validation[feature_columns],
            train_validation[target_column_for_horizon(horizon)],
            verbose=False,
        )

        final_model_path = config.model_dir / f"xgboost_h{horizon}.json"
        _ensure_parent(final_model_path)
        final_model.get_booster().save_model(final_model_path)
        model_paths.append(final_model_path)

        final_prediction = _predict(final_model, test[feature_columns])
        metric_rows.append(
            _metrics_row(
                model_stage="final_refit_model",
                split_name="test",
                horizon=horizon,
                actual=test[target_column_for_horizon(horizon)].astype(float),
                predicted=pd.Series(final_prediction, index=test.index),
                mase_scale=mase_scale,
            )
        )
        prediction_rows.append(
            _prediction_frame(
                model_stage="final_refit_model",
                split_name="test",
                horizon=horizon,
                frame=test,
                actual=test[target_column_for_horizon(horizon)].astype(float),
                prediction=final_prediction,
                config=config,
            )
        )

        for feature, importance in zip(feature_columns, final_model.feature_importances_):
            importance_rows.append(
                {
                    "model": FINAL_XGBOOST_MODEL_NAME,
                    "feature_set": FINAL_XGBOOST_FEATURE_SET,
                    "model_stage": "final_refit_model",
                    "horizon": horizon,
                    "feature": feature,
                    "importance": float(importance),
                    "selected_trial_id": selected_trial_id,
                    "model_path": _artifact_path(final_model_path, _artifact_base(config)),
                }
            )

        selected_param_rows.append(
            {
                "horizon": horizon,
                "selected_trial_id": selected_trial_id,
                "selection_validation_mae": float(best_trial["validation_mae"]),
                "selection_validation_rmse": float(best_trial["validation_rmse"]),
                "selection_best_iteration": int(best_trial["best_iteration"]),
                "deployment_n_estimators": deployment_n_estimators,
                "model_path": _artifact_path(final_model_path, _artifact_base(config)),
                **selected_params,
            }
        )

    metrics = pd.DataFrame(metric_rows)
    hpo_trials = pd.DataFrame(hpo_rows)
    selected_params_frame = pd.DataFrame(selected_param_rows)
    feature_columns_frame = pd.DataFrame(
        {
            "feature": feature_columns,
            "position": np.arange(len(feature_columns)),
        }
    )
    feature_importance = pd.DataFrame(importance_rows)
    predictions = (
        pd.concat(prediction_rows, ignore_index=True)
        if prediction_rows
        else pd.DataFrame()
    )
    manifest = build_final_xgboost_manifest(
        config=config,
        metrics=metrics,
        selected_params=selected_params_frame,
        feature_columns=feature_columns,
        model_paths=model_paths,
    )

    return FinalXGBoostRunResult(
        metrics=metrics,
        hpo_trials=hpo_trials,
        predictions=predictions,
        feature_importance=feature_importance,
        selected_params=selected_params_frame,
        feature_columns=feature_columns_frame,
        manifest=manifest,
        model_paths=model_paths,
    )


def build_hpo_candidates(config: FinalXGBoostConfig) -> list[dict[str, Any]]:
    baseline = _normalize_params(config.training.baseline_params)
    sampled = list(
        ParameterSampler(
            config.training.search_space,
            n_iter=max(config.training.n_trials, 0),
            random_state=config.training.random_state,
        )
    )
    candidates = [baseline, *[_normalize_params(params) for params in sampled]]
    unique: list[dict[str, Any]] = []
    seen = set()
    for params in candidates:
        key = tuple(sorted(params.items()))
        if key in seen:
            continue
        seen.add(key)
        unique.append(params)
    return [
        {
            "trial_id": trial_id,
            "candidate_source": "baseline" if trial_id == 0 else "random_search",
            "params": params,
        }
        for trial_id, params in enumerate(unique)
    ]


def select_best_hpo_trial(trials: pd.DataFrame) -> pd.Series:
    ok = trials.copy()
    if "status" in ok.columns:
        ok = ok.loc[ok["status"].eq("ok")]
    if ok.empty:
        raise ValueError("No successful HPO trials to select from.")
    return ok.sort_values(
        ["validation_mae", "validation_rmse", "best_iteration", "trial_id"],
        na_position="last",
    ).iloc[0]


def _model_for_trial(fitted_candidates: list[tuple[pd.Series, Any]], trial_id: int):
    for row, model in fitted_candidates:
        if int(row["trial_id"]) == trial_id:
            return model
    raise ValueError(f"No fitted model found for selected trial {trial_id}.")


def build_final_xgboost_manifest(
    config: FinalXGBoostConfig,
    metrics: pd.DataFrame,
    selected_params: pd.DataFrame,
    feature_columns: list[str],
    model_paths: list[Path],
) -> dict[str, Any]:
    artifact_base = _artifact_base(config)
    metric_records = metrics[
        [
            "model_stage",
            "split",
            "horizon",
            "n_obs",
            "mae",
            "rmse",
            "mape",
            "mase",
        ]
    ].to_dict(orient="records")
    return _json_safe(
        {
            "region": config.region,
            "phase": "final_xgboost_training",
            "horizons": config.horizons,
            "model_name": FINAL_XGBOOST_MODEL_NAME,
            "feature_set": FINAL_XGBOOST_FEATURE_SET,
            "objective": "reg:squarederror",
            "eval_metric": "mae",
            "model_selection": {
                "hpo_method": "bounded_random_search",
                "hpo_trials_per_horizon": config.training.n_trials + 1,
                "selection_split": "validation",
                "selection_metric": "mae",
                "test_usage": "reported_after_hpo_selection",
                "final_refit": "train_plus_validation_with_selected_best_iteration",
            },
            "models": [
                {
                    "horizon": int(row["horizon"]),
                    "model_path": _artifact_path(row["model_path"], artifact_base),
                    "deployment_n_estimators": int(row["deployment_n_estimators"]),
                    "selected_trial_id": int(row["selected_trial_id"]),
                    "selection_validation_mae": float(row["selection_validation_mae"]),
                    "selection_validation_rmse": float(row["selection_validation_rmse"]),
                }
                for _, row in selected_params.iterrows()
            ],
            "metrics": metric_records,
            "feature_columns": feature_columns,
            "model_paths": [_artifact_path(path, artifact_base) for path in model_paths],
            "leakage_notes": [
                "Targets are calendar-aware target_h1 and target_h24 only.",
                "Rows with missing or ambiguous target status are excluded.",
                "Target timestamps must remain inside the origin row's split.",
                "Feature columns exclude target_*, *_status, and *_timestamp columns.",
                "Hyperparameter selection uses training and validation only.",
                "Final refit uses train plus validation and is evaluated once on test.",
                "Forecast origins assume load_current is already observed.",
            ],
        }
    )


def write_final_xgboost_outputs(
    result: FinalXGBoostRunResult,
    config: FinalXGBoostConfig,
) -> None:
    _ensure_parent(config.metrics_path)
    result.metrics.to_csv(config.metrics_path, index=False)
    _ensure_parent(config.hpo_trials_path)
    result.hpo_trials.to_csv(config.hpo_trials_path, index=False)
    _ensure_parent(config.predictions_path)
    result.predictions.to_parquet(config.predictions_path, index=False)
    _ensure_parent(config.feature_importance_path)
    result.feature_importance.to_csv(config.feature_importance_path, index=False)
    _ensure_parent(config.selected_params_path)
    result.selected_params.to_csv(config.selected_params_path, index=False)
    _ensure_parent(config.feature_columns_path)
    result.feature_columns.to_csv(config.feature_columns_path, index=False)
    _ensure_parent(config.manifest_path)
    config.manifest_path.write_text(
        json.dumps(result.manifest, indent=2),
        encoding="utf-8",
    )


def _model_frame(
    features: pd.DataFrame,
    feature_columns: list[str],
    horizon: int,
    split_name: str,
    config: FinalXGBoostConfig,
) -> pd.DataFrame:
    target_column = target_column_for_horizon(horizon)
    target_status_column = target_status_column_for_horizon(horizon)
    target_timestamp_column = target_timestamp_column_for_horizon(horizon)
    needed = [
        "model_row_id",
        "split",
        config.timestamp_column,
        target_column,
        target_timestamp_column,
        target_status_column,
        *feature_columns,
    ]
    _require_columns(features, needed)
    same_split = target_in_same_split(
        features,
        horizon,
        timestamp_column=config.timestamp_column,
    )
    subset = features.loc[
        features["split"].eq(split_name)
        & features[target_status_column].eq("ok")
        & features[target_column].notna()
        & same_split,
        needed,
    ].copy()
    return subset.reset_index(drop=True)


def _xgb_constructor_params(
    params: dict[str, Any],
    config: FinalXGBoostConfig,
    early_stopping: bool,
) -> dict[str, Any]:
    constructor_params = {
        **_normalize_params(params),
        "objective": "reg:squarederror",
        "eval_metric": "mae",
        "random_state": config.training.random_state,
        "n_jobs": config.training.n_jobs,
        "tree_method": config.training.tree_method,
        "missing": np.nan,
    }
    if early_stopping:
        constructor_params["early_stopping_rounds"] = (
            config.training.early_stopping_rounds
        )
    return constructor_params


def _normalize_params(params: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(params)
    for key in INT_PARAMS:
        if key in normalized:
            normalized[key] = int(normalized[key])
    for key, value in list(normalized.items()):
        if isinstance(value, np.integer):
            normalized[key] = int(value)
        elif isinstance(value, np.floating):
            normalized[key] = float(value)
    return normalized


def _predict(model, frame: pd.DataFrame) -> np.ndarray:
    best_iteration = _best_iteration(model)
    if best_iteration is not None:
        return model.predict(frame, iteration_range=(0, best_iteration + 1))
    return model.predict(frame)


def _metrics_row(
    model_stage: str,
    split_name: str,
    horizon: int,
    actual: pd.Series,
    predicted: pd.Series,
    mase_scale: float,
) -> dict[str, Any]:
    values = _metrics_values(actual, predicted, mase_scale)
    return {
        "model": FINAL_XGBOOST_MODEL_NAME,
        "feature_set": FINAL_XGBOOST_FEATURE_SET,
        "model_stage": model_stage,
        "split": split_name,
        "horizon": horizon,
        "n_obs": values["n_obs"],
        "mae": values["mae"],
        "rmse": values["rmse"],
        "mape": values["mape"],
        "mase": values["mase"],
    }


def _metrics_values(
    actual: pd.Series,
    predicted: pd.Series,
    mase_scale: float,
) -> dict[str, Any]:
    valid = actual.notna() & predicted.notna()
    actual_valid = actual.loc[valid].astype(float)
    predicted_valid = predicted.loc[valid].astype(float)
    if actual_valid.empty:
        return {
            "n_obs": 0,
            "mae": np.nan,
            "rmse": np.nan,
            "mape": np.nan,
            "mase": np.nan,
        }
    mae = mean_absolute_error(actual_valid, predicted_valid)
    rmse = mean_squared_error(actual_valid, predicted_valid) ** 0.5
    nonzero = actual_valid.ne(0)
    mape = (
        (actual_valid.loc[nonzero] - predicted_valid.loc[nonzero]).abs()
        / actual_valid.loc[nonzero].abs()
    ).mean() * 100
    return {
        "n_obs": int(len(actual_valid)),
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": float(mape),
        "mase": float(mae / mase_scale) if mase_scale else np.nan,
    }


def _prediction_frame(
    model_stage: str,
    split_name: str,
    horizon: int,
    frame: pd.DataFrame,
    actual: pd.Series,
    prediction: np.ndarray,
    config: FinalXGBoostConfig,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": FINAL_XGBOOST_MODEL_NAME,
            "feature_set": FINAL_XGBOOST_FEATURE_SET,
            "model_stage": model_stage,
            "split": split_name,
            "horizon": horizon,
            "model_row_id": frame["model_row_id"].to_numpy(),
            "timestamp_local": frame[config.timestamp_column].to_numpy(),
            "actual": actual.to_numpy(),
            "prediction": prediction,
        }
    )


def _mase_denominator(features: pd.DataFrame, config: FinalXGBoostConfig) -> float:
    train = features.loc[features["split"].eq("train")]
    if "calendar_load_lag_24" in train.columns:
        lag = train["calendar_load_lag_24"]
    else:
        lag = train[config.target_column].shift(24)
    denominator = (train[config.target_column] - lag).abs().dropna().mean()
    return float(denominator) if denominator and np.isfinite(denominator) else np.nan


def _best_iteration(model) -> int | None:
    try:
        value = model.best_iteration
    except AttributeError:
        return None
    if value is None:
        return None
    return int(value)


def _best_score(model) -> float | None:
    try:
        value = model.best_score
    except AttributeError:
        return None
    if value is None:
        return None
    return float(value)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if pd.isna(value):
        return None
    return value


def _require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _as_bool_mask(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float).ne(0)
    normalized = series.fillna("").astype(str).str.strip().str.lower()
    return normalized.isin({"true", "1", "yes", "y"})


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _artifact_base(config: FinalXGBoostConfig) -> Path:
    paths = [
        config.modeling_features_path,
        config.selected_features_path,
        config.metrics_path,
        config.manifest_path,
        config.model_dir,
    ]
    try:
        return Path(os.path.commonpath([str(path.resolve()) for path in paths]))
    except ValueError:
        return Path.cwd().resolve()


def _artifact_path(path: str | Path, base: Path) -> str:
    candidate = Path(path)
    if not candidate.is_absolute():
        return candidate.as_posix()
    resolved = candidate.resolve()
    try:
        return resolved.relative_to(base.resolve()).as_posix()
    except ValueError:
        return str(resolved)

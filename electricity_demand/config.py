from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


DEFAULT_REQUIRED_WEATHER_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "apparent_temperature",
    "pressure_msl",
    "surface_pressure",
    "precipitation",
    "rain",
    "snowfall",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "direct_normal_irradiance",
    "sunshine_duration",
    "wind_speed_10m",
    "wind_speed_100m",
    "wind_direction_10m",
    "wind_direction_100m",
    "et0_fao_evapotranspiration",
    "weather_code",
    "vapour_pressure_deficit",
    "soil_temperature_0_to_7cm",
    "soil_temperature_7_to_28cm",
    "soil_temperature_28_to_100cm",
    "soil_temperature_100_to_255cm",
    "soil_moisture_0_to_7cm",
    "soil_moisture_7_to_28cm",
    "soil_moisture_28_to_100cm",
    "soil_moisture_100_to_255cm",
]

DEFAULT_OPTIONAL_WEATHER_VARIABLES = ["wind_gusts_10m", "snow_depth"]


@dataclass(frozen=True)
class UnitConfig:
    temperature_unit: str = "celsius"
    wind_speed_unit: str = "ms"
    precipitation_unit: str = "mm"


@dataclass(frozen=True)
class PipelineConfig:
    region: str
    load_file: Path
    target_column: str
    datetime_column: str
    latitude: float
    longitude: float
    timezone: str
    api_url: str
    weather_model: str
    cache_dir: Path
    output_parquet: Path
    modeling_input_parquet: Path
    output_csv: Path | None
    write_csv: bool = False
    units: UnitConfig = field(default_factory=UnitConfig)
    required_weather_variables: list[str] = field(
        default_factory=lambda: list(DEFAULT_REQUIRED_WEATHER_VARIABLES)
    )
    optional_weather_variables: list[str] = field(
        default_factory=lambda: list(DEFAULT_OPTIONAL_WEATHER_VARIABLES)
    )


@dataclass(frozen=True)
class FeatureSelectionConfig:
    near_constant_std: float = 1e-12
    correlation_threshold: float = 0.98
    max_selected_weather: int = 12
    min_selected_weather: int = 5
    validation_mae_tolerance: float = 0.01
    selection_horizons: list[int] = field(default_factory=lambda: [1, 24])
    permutation_repeats: int = 3
    permutation_sample_size: int = 2000
    random_state: int = 42
    hgb_max_iter: int = 20


@dataclass(frozen=True)
class ModelingConfig:
    region: str
    input_path: Path
    target_column: str
    timestamp_column: str
    horizons: list[int]
    headline_horizons: list[int]
    train_end: datetime
    validation_start: datetime
    validation_end: datetime
    test_start: datetime
    load_lags: list[int]
    rolling_windows: list[int]
    modeling_features_path: Path
    metrics_path: Path
    feature_importance_path: Path
    selected_features_path: Path
    feature_selection: FeatureSelectionConfig = field(default_factory=FeatureSelectionConfig)


@dataclass(frozen=True)
class FinalXGBoostTrainingConfig:
    n_trials: int = 20
    early_stopping_rounds: int = 50
    random_state: int = 42
    n_jobs: int = 2
    tree_method: str = "hist"
    baseline_params: dict[str, Any] = field(
        default_factory=lambda: {
            "n_estimators": 600,
            "learning_rate": 0.03,
            "max_depth": 4,
            "min_child_weight": 1.0,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "gamma": 0.0,
            "reg_alpha": 0.0,
            "reg_lambda": 1.0,
            "max_bin": 256,
        }
    )
    search_space: dict[str, list[Any]] = field(
        default_factory=lambda: {
            "n_estimators": [500, 800, 1200, 1600],
            "learning_rate": [0.015, 0.025, 0.03, 0.04, 0.06],
            "max_depth": [2, 3, 4, 5, 6],
            "min_child_weight": [1.0, 3.0, 5.0, 10.0],
            "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0],
            "gamma": [0.0, 0.1, 0.5, 1.0, 3.0],
            "reg_alpha": [0.0, 0.01, 0.1, 1.0],
            "reg_lambda": [0.5, 1.0, 3.0, 10.0],
            "max_bin": [256, 512],
        }
    )


@dataclass(frozen=True)
class FinalXGBoostConfig:
    region: str
    modeling_features_path: Path
    selected_features_path: Path
    target_column: str
    timestamp_column: str
    horizons: list[int]
    metrics_path: Path
    hpo_trials_path: Path
    predictions_path: Path
    feature_importance_path: Path
    selected_params_path: Path
    feature_columns_path: Path
    manifest_path: Path
    model_dir: Path
    training: FinalXGBoostTrainingConfig = field(
        default_factory=FinalXGBoostTrainingConfig
    )


@dataclass(frozen=True)
class ErrorAnalysisConfig:
    region: str
    modeling_features_path: Path
    predictions_path: Path
    target_column: str
    timestamp_column: str
    horizons: list[int]
    model_stage: str
    split: str
    top_outliers: int
    thresholds_mw: list[float]
    enriched_errors_path: Path
    summary_path: Path
    by_hour_path: Path
    by_month_path: Path
    by_load_bin_path: Path
    outliers_path: Path
    model_comparison_path: Path
    alert_thresholds_path: Path


def _load_yaml(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return raw, config_path.parent.parent


def load_config(path: str | Path) -> PipelineConfig:
    raw, base = _load_yaml(path)
    return parse_config(raw, base_dir=base)


def load_modeling_config(path: str | Path) -> ModelingConfig:
    raw, base = _load_yaml(path)
    return parse_modeling_config(raw, base_dir=base)


def load_final_xgboost_config(path: str | Path) -> FinalXGBoostConfig:
    raw, base = _load_yaml(path)
    return parse_final_xgboost_config(raw, base_dir=base)


def load_error_analysis_config(path: str | Path) -> ErrorAnalysisConfig:
    raw, base = _load_yaml(path)
    return parse_error_analysis_config(raw, base_dir=base)


def parse_config(raw: dict[str, Any], base_dir: Path | None = None) -> PipelineConfig:
    base = Path.cwd() if base_dir is None else Path(base_dir)
    load = raw.get("load", {})
    weather = raw.get("weather", {})
    units = weather.get("units", {})
    outputs = raw.get("outputs", {})

    load_file = load.get("file", raw.get("load_file"))
    target_column = load.get("target_column", raw.get("target_column"))
    datetime_column = load.get("datetime_column", raw.get("datetime_column", "Datetime"))
    output_csv = outputs.get("csv")

    _require(raw.get("region"), "region")
    _require(load_file, "load.file")
    _require(target_column, "load.target_column")
    _require(weather.get("latitude"), "weather.latitude")
    _require(weather.get("longitude"), "weather.longitude")
    _require(weather.get("timezone"), "weather.timezone")

    return PipelineConfig(
        region=str(raw["region"]),
        load_file=_resolve_path(load_file, base),
        target_column=str(target_column),
        datetime_column=str(datetime_column),
        latitude=float(weather["latitude"]),
        longitude=float(weather["longitude"]),
        timezone=str(weather["timezone"]),
        api_url=str(
            weather.get("api_url", "https://archive-api.open-meteo.com/v1/archive")
        ),
        weather_model=str(weather.get("model", "era5")),
        cache_dir=_resolve_path(weather.get("cache_dir", "data/cache/weather"), base),
        output_parquet=_resolve_path(
            outputs.get("merged_parquet", outputs.get("parquet", "data/processed/dayton_usage_weather.parquet")),
            base,
        ),
        modeling_input_parquet=_resolve_path(
            outputs.get(
                "modeling_input_parquet",
                "data/processed/dayton_usage_weather_cleaned.parquet",
            ),
            base,
        ),
        output_csv=_resolve_path(output_csv, base) if output_csv else None,
        write_csv=bool(outputs.get("write_csv", False)),
        units=UnitConfig(
            temperature_unit=str(units.get("temperature_unit", "celsius")),
            wind_speed_unit=str(units.get("wind_speed_unit", "ms")),
            precipitation_unit=str(units.get("precipitation_unit", "mm")),
        ),
        required_weather_variables=list(
            weather.get("required_variables", DEFAULT_REQUIRED_WEATHER_VARIABLES)
        ),
        optional_weather_variables=list(
            weather.get("optional_variables", DEFAULT_OPTIONAL_WEATHER_VARIABLES)
        ),
    )


def parse_modeling_config(
    raw: dict[str, Any],
    base_dir: Path | None = None,
) -> ModelingConfig:
    base = Path.cwd() if base_dir is None else Path(base_dir)
    input_config = raw.get("input", {})
    forecast = raw.get("forecast", {})
    splits = raw.get("splits", {})
    features = raw.get("features", {})
    outputs = raw.get("outputs", {})
    selection = raw.get("feature_selection", {})

    input_path = input_config.get("file", raw.get("input_path"))
    target_column = input_config.get("target_column", raw.get("target_column"))
    timestamp_column = input_config.get(
        "timestamp_column", raw.get("timestamp_column", "timestamp_local")
    )

    _require(raw.get("region"), "region")
    _require(input_path, "input.file")
    _require(target_column, "input.target_column")
    _require(timestamp_column, "input.timestamp_column")
    for name in ["train_end", "validation_start", "validation_end", "test_start"]:
        _require(splits.get(name), f"splits.{name}")

    horizons = _expand_horizons(forecast.get("horizons", [1, 24]))
    headline_horizons = _expand_horizons(forecast.get("headline_horizons", [1, 24]))

    return ModelingConfig(
        region=str(raw["region"]),
        input_path=_resolve_path(input_path, base),
        target_column=str(target_column),
        timestamp_column=str(timestamp_column),
        horizons=horizons,
        headline_horizons=headline_horizons,
        train_end=_parse_datetime(splits["train_end"], "splits.train_end"),
        validation_start=_parse_datetime(
            splits["validation_start"], "splits.validation_start"
        ),
        validation_end=_parse_datetime(
            splits["validation_end"], "splits.validation_end"
        ),
        test_start=_parse_datetime(splits["test_start"], "splits.test_start"),
        load_lags=[int(value) for value in features.get("load_lags", [1, 24, 168])],
        rolling_windows=[
            int(value) for value in features.get("rolling_windows", [24, 168])
        ],
        modeling_features_path=_resolve_path(
            outputs.get(
                "modeling_features", "data/modeling/dayton_modeling_features.parquet"
            ),
            base,
        ),
        metrics_path=_resolve_path(
            outputs.get("metrics", "data/modeling/dayton_baseline_metrics.csv"),
            base,
        ),
        feature_importance_path=_resolve_path(
            outputs.get(
                "feature_importance",
                "data/modeling/dayton_weather_feature_importance.csv",
            ),
            base,
        ),
        selected_features_path=_resolve_path(
            outputs.get(
                "selected_features", "data/modeling/dayton_selected_features.csv"
            ),
            base,
        ),
        feature_selection=FeatureSelectionConfig(
            near_constant_std=float(selection.get("near_constant_std", 1e-12)),
            correlation_threshold=float(selection.get("correlation_threshold", 0.98)),
            max_selected_weather=int(selection.get("max_selected_weather", 12)),
            min_selected_weather=int(selection.get("min_selected_weather", 5)),
            validation_mae_tolerance=float(
                selection.get("validation_mae_tolerance", 0.01)
            ),
            selection_horizons=_expand_horizons(
                selection.get("selection_horizons", headline_horizons)
            ),
            permutation_repeats=int(selection.get("permutation_repeats", 3)),
            permutation_sample_size=int(
                selection.get("permutation_sample_size", 2000)
            ),
            random_state=int(selection.get("random_state", 42)),
            hgb_max_iter=int(selection.get("hgb_max_iter", 20)),
        ),
    )


def parse_final_xgboost_config(
    raw: dict[str, Any],
    base_dir: Path | None = None,
) -> FinalXGBoostConfig:
    base = Path.cwd() if base_dir is None else Path(base_dir)
    input_config = raw.get("input", {})
    forecast = raw.get("forecast", {})
    outputs = raw.get("outputs", {})
    training = raw.get("training", {})

    modeling_features = input_config.get("modeling_features")
    selected_features = input_config.get("selected_features")
    target_column = input_config.get("target_column", raw.get("target_column"))
    timestamp_column = input_config.get(
        "timestamp_column", raw.get("timestamp_column", "timestamp_local")
    )
    _require(raw.get("region"), "region")
    _require(modeling_features, "input.modeling_features")
    _require(selected_features, "input.selected_features")
    _require(target_column, "input.target_column")

    return FinalXGBoostConfig(
        region=str(raw["region"]),
        modeling_features_path=_resolve_path(modeling_features, base),
        selected_features_path=_resolve_path(selected_features, base),
        target_column=str(target_column),
        timestamp_column=str(timestamp_column),
        horizons=_expand_horizons(forecast.get("horizons", [1, 24])),
        metrics_path=_resolve_path(
            outputs.get("metrics", "data/modeling/final_xgboost_metrics.csv"), base
        ),
        hpo_trials_path=_resolve_path(
            outputs.get("hpo_trials", "data/modeling/final_xgboost_hpo_trials.csv"),
            base,
        ),
        predictions_path=_resolve_path(
            outputs.get(
                "predictions", "data/modeling/final_xgboost_predictions.parquet"
            ),
            base,
        ),
        feature_importance_path=_resolve_path(
            outputs.get(
                "feature_importance",
                "data/modeling/final_xgboost_feature_importance.csv",
            ),
            base,
        ),
        selected_params_path=_resolve_path(
            outputs.get(
                "selected_params", "data/modeling/final_xgboost_selected_params.csv"
            ),
            base,
        ),
        feature_columns_path=_resolve_path(
            outputs.get(
                "feature_columns", "data/modeling/final_xgboost_feature_columns.csv"
            ),
            base,
        ),
        manifest_path=_resolve_path(
            outputs.get("manifest", "models/final/xgboost_manifest.json"), base
        ),
        model_dir=_resolve_path(outputs.get("model_dir", "models/final"), base),
        training=FinalXGBoostTrainingConfig(
            n_trials=int(training.get("n_trials", 20)),
            early_stopping_rounds=int(training.get("early_stopping_rounds", 50)),
            random_state=int(training.get("random_state", 42)),
            n_jobs=int(training.get("n_jobs", 2)),
            tree_method=str(training.get("tree_method", "hist")),
            baseline_params=dict(
                training.get(
                    "baseline_params", FinalXGBoostTrainingConfig().baseline_params
                )
            ),
            search_space={
                key: list(value)
                for key, value in dict(
                    training.get(
                        "search_space", FinalXGBoostTrainingConfig().search_space
                    )
                ).items()
            },
        ),
    )


def parse_error_analysis_config(
    raw: dict[str, Any],
    base_dir: Path | None = None,
) -> ErrorAnalysisConfig:
    base = Path.cwd() if base_dir is None else Path(base_dir)
    input_config = raw.get("input", {})
    forecast = raw.get("forecast", {})
    analysis = raw.get("analysis", {})
    outputs = raw.get("outputs", {})

    modeling_features = input_config.get("modeling_features")
    predictions = input_config.get("predictions")
    target_column = input_config.get("target_column", raw.get("target_column"))
    timestamp_column = input_config.get(
        "timestamp_column", raw.get("timestamp_column", "timestamp_local")
    )
    _require(raw.get("region"), "region")
    _require(modeling_features, "input.modeling_features")
    _require(predictions, "input.predictions")
    _require(target_column, "input.target_column")

    return ErrorAnalysisConfig(
        region=str(raw["region"]),
        modeling_features_path=_resolve_path(modeling_features, base),
        predictions_path=_resolve_path(predictions, base),
        target_column=str(target_column),
        timestamp_column=str(timestamp_column),
        horizons=_expand_horizons(forecast.get("horizons", [1, 24])),
        model_stage=str(analysis.get("model_stage", "final_refit_model")),
        split=str(analysis.get("split", "test")),
        top_outliers=int(analysis.get("top_outliers", 25)),
        thresholds_mw=[
            float(value) for value in analysis.get("thresholds_mw", [25, 50, 100, 200])
        ],
        enriched_errors_path=_resolve_path(
            outputs.get(
                "enriched_errors", "data/modeling/final_xgboost_error_rows.parquet"
            ),
            base,
        ),
        summary_path=_resolve_path(
            outputs.get("summary", "data/modeling/final_xgboost_error_summary.csv"),
            base,
        ),
        by_hour_path=_resolve_path(
            outputs.get("by_hour", "data/modeling/final_xgboost_error_by_hour.csv"),
            base,
        ),
        by_month_path=_resolve_path(
            outputs.get("by_month", "data/modeling/final_xgboost_error_by_month.csv"),
            base,
        ),
        by_load_bin_path=_resolve_path(
            outputs.get(
                "by_load_bin", "data/modeling/final_xgboost_error_by_load_bin.csv"
            ),
            base,
        ),
        outliers_path=_resolve_path(
            outputs.get("outliers", "data/modeling/final_xgboost_error_outliers.csv"),
            base,
        ),
        model_comparison_path=_resolve_path(
            outputs.get(
                "model_comparison",
                "data/modeling/final_xgboost_model_comparison.csv",
            ),
            base,
        ),
        alert_thresholds_path=_resolve_path(
            outputs.get(
                "alert_thresholds",
                "data/modeling/final_xgboost_alert_thresholds.csv",
            ),
            base,
        ),
    )


def _resolve_path(value: str | Path | None, base_dir: Path) -> Path:
    if value is None:
        return Path()
    path = Path(value)
    return path if path.is_absolute() else (base_dir / path).resolve()


def _require(value: Any, name: str) -> None:
    if value is None or value == "":
        raise ValueError(f"Missing required config value: {name}")


def _parse_datetime(value: Any, name: str) -> datetime:
    parsed = datetime.fromisoformat(str(value))
    if parsed.tzinfo is not None:
        raise ValueError(f"{name} must be a local timestamp without timezone info.")
    return parsed


def _expand_horizons(value: Any) -> list[int]:
    if isinstance(value, str) and ".." in value:
        start, end = value.split("..", maxsplit=1)
        return list(range(int(start), int(end) + 1))
    return [int(item) for item in value]

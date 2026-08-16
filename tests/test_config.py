from electricity_demand.config import (
    parse_config,
    parse_error_analysis_config,
    parse_final_xgboost_config,
    parse_modeling_config,
)


def test_parse_data_config_defaults(tmp_path):
    config = parse_config(
        {
            "region": "DAYTON",
            "load": {
                "file": "data/raw/load/DAYTON_hourly.csv",
                "target_column": "DAYTON_MW",
            },
            "weather": {
                "latitude": 39.7589,
                "longitude": -84.1916,
                "timezone": "America/New_York",
            },
        },
        base_dir=tmp_path,
    )

    assert config.region == "DAYTON"
    assert config.load_file == tmp_path / "data/raw/load/DAYTON_hourly.csv"
    assert config.weather_model == "era5"
    assert "temperature_2m" in config.required_weather_variables
    assert config.output_parquet == tmp_path / "data/processed/dayton_usage_weather.parquet"
    assert config.modeling_input_parquet == (
        tmp_path / "data/processed/dayton_usage_weather_cleaned.parquet"
    )
    assert not config.write_csv


def test_parse_modeling_config(tmp_path):
    config = parse_modeling_config(
        {
            "region": "DAYTON",
            "input": {
                "file": "data/processed/dayton_usage_weather_cleaned.parquet",
                "target_column": "DAYTON_MW",
            },
            "forecast": {"horizons": [1, 24], "headline_horizons": [1, 24]},
            "splits": {
                "train_end": "2015-12-31 23:00:00",
                "validation_start": "2016-01-01 00:00:00",
                "validation_end": "2016-12-31 23:00:00",
                "test_start": "2017-01-01 00:00:00",
            },
        },
        base_dir=tmp_path,
    )

    assert config.input_path == (
        tmp_path / "data/processed/dayton_usage_weather_cleaned.parquet"
    )
    assert config.horizons == [1, 24]
    assert config.modeling_features_path == (
        tmp_path / "data/modeling/dayton_modeling_features.parquet"
    )
    assert config.metrics_path == tmp_path / "data/modeling/dayton_baseline_metrics.csv"


def test_parse_final_xgboost_config(tmp_path):
    config = parse_final_xgboost_config(
        {
            "region": "DAYTON",
            "input": {
                "modeling_features": "data/modeling/dayton_modeling_features.parquet",
                "selected_features": "data/modeling/dayton_selected_features.csv",
                "target_column": "DAYTON_MW",
            },
            "forecast": {"horizons": [1, 24]},
            "training": {
                "n_trials": 3,
                "early_stopping_rounds": 4,
                "baseline_params": {
                    "n_estimators": 10,
                    "learning_rate": 0.1,
                    "max_depth": 2,
                },
                "search_space": {
                    "n_estimators": [10, 20],
                    "learning_rate": [0.1],
                    "max_depth": [2, 3],
                },
            },
        },
        base_dir=tmp_path,
    )

    assert config.horizons == [1, 24]
    assert config.metrics_path == tmp_path / "data/modeling/final_xgboost_metrics.csv"
    assert config.model_dir == tmp_path / "models/final"
    assert config.training.n_trials == 3
    assert config.training.baseline_params["n_estimators"] == 10


def test_parse_evaluation_config_uses_train_alert_thresholds(tmp_path):
    config = parse_error_analysis_config(
        {
            "region": "DAYTON",
            "input": {
                "modeling_features": "data/modeling/dayton_modeling_features.parquet",
                "predictions": "data/modeling/final_xgboost_predictions.parquet",
                "target_column": "DAYTON_MW",
            },
            "forecast": {"horizons": [1, 24]},
            "analysis": {
                "model_stage": "final_refit_model",
                "split": "test",
                "top_outliers": 10,
                "thresholds_mw": [25, 50],
            },
        },
        base_dir=tmp_path,
    )

    assert config.horizons == [1, 24]
    assert config.thresholds_mw == [25.0, 50.0]
    assert config.alert_thresholds_path == (
        tmp_path / "data/modeling/final_xgboost_alert_thresholds.csv"
    )

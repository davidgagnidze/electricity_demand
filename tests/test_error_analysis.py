import numpy as np
import pandas as pd

from electricity_demand.config import parse_error_analysis_config
from electricity_demand.error_analysis import (
    build_enriched_error_rows,
    run_error_analysis,
    summarize_alert_thresholds,
    summarize_errors,
    summarize_model_comparison,
    top_outliers,
    write_error_analysis_outputs,
)


def _config(tmp_path):
    return parse_error_analysis_config(
        {
            "region": "DAYTON",
            "input": {
                "modeling_features": str(tmp_path / "features.parquet"),
                "predictions": str(tmp_path / "predictions.parquet"),
                "target_column": "DAYTON_MW",
                "timestamp_column": "timestamp_local",
            },
            "forecast": {"horizons": [1, 24]},
            "analysis": {
                "model_stage": "final_refit_model",
                "split": "test",
                "top_outliers": 2,
                "thresholds_mw": [10, 50],
            },
            "outputs": {
                "enriched_errors": str(tmp_path / "errors.parquet"),
                "summary": str(tmp_path / "summary.csv"),
                "by_hour": str(tmp_path / "by_hour.csv"),
                "by_month": str(tmp_path / "by_month.csv"),
                "by_load_bin": str(tmp_path / "by_load_bin.csv"),
                "outliers": str(tmp_path / "outliers.csv"),
                "model_comparison": str(tmp_path / "model_comparison.csv"),
                "alert_thresholds": str(tmp_path / "thresholds.csv"),
            },
        },
        base_dir=tmp_path,
    )


def _features():
    timestamp = pd.Series(
        [
            *pd.date_range("2021-01-01", periods=5, freq="h"),
            *pd.date_range("2020-01-01", periods=2, freq="h"),
        ]
    )
    return pd.DataFrame(
        {
            "model_row_id": np.arange(7),
            "timestamp_local": timestamp,
            "split": ["test"] * 5 + ["train"] * 2,
            "DAYTON_MW": [100.0, 110.0, 130.0, 125.0, 140.0, 80.0, 200.0],
            "load_current": [100.0, 110.0, 130.0, 125.0, 140.0, 80.0, 200.0],
            "hour": timestamp.dt.hour,
            "day_of_week": timestamp.dt.dayofweek,
            "month": timestamp.dt.month,
            "is_weekend": [0] * 7,
            "target_h1_timestamp": timestamp + pd.Timedelta(hours=1),
            "target_h1_status": ["ok"] * 7,
            "target_h24_timestamp": timestamp + pd.Timedelta(hours=24),
            "target_h24_status": ["ok"] * 7,
            "temperature_2m": [4.0, 4.5, 5.0, 5.5, 6.0, 2.0, 8.0],
        }
    )


def _predictions():
    return pd.DataFrame(
        {
            "model": ["final_xgboost_selected_weather"] * 6,
            "feature_set": ["selected_weather"] * 6,
            "model_stage": ["final_refit_model"] * 6,
            "split": ["test"] * 6,
            "horizon": [1, 1, 1, 24, 24, 24],
            "model_row_id": [0, 1, 2, 0, 1, 2],
            "timestamp_local": [
                "2021-01-01 00:00:00",
                "2021-01-01 01:00:00",
                "2021-01-01 02:00:00",
                "2021-01-01 00:00:00",
                "2021-01-01 01:00:00",
                "2021-01-01 02:00:00",
            ],
            "actual": [110.0, 130.0, 125.0, 150.0, 170.0, 160.0],
            "prediction": [112.0, 126.0, 124.0, 140.0, 160.0, 150.0],
        }
    )


def test_enriched_errors_compare_xgboost_to_persistence(tmp_path):
    config = _config(tmp_path)

    errors = build_enriched_error_rows(_features(), _predictions(), config)

    first = errors.loc[
        errors["horizon"].eq(1) & errors["model_row_id"].eq(0)
    ].iloc[0]
    assert first["persistence_prediction"] == 100.0
    assert first["xgb_abs_error"] == 2.0
    assert first["persistence_abs_error"] == 10.0
    assert first["abs_error_improvement_mw"] == 8.0
    assert first["target_timestamp"] == pd.Timestamp("2021-01-01 01:00:00")
    assert errors["timestamp_local"].dtype.kind == "M"
    h24_first = errors.loc[
        errors["horizon"].eq(24) & errors["model_row_id"].eq(0)
    ].iloc[0]
    assert h24_first["yesterday_same_hour_prediction"] == 100.0
    assert h24_first["yesterday_same_hour_status"] == "ok"
    assert h24_first["last_week_same_hour_status"] == "missing_baseline_timestamp"


def test_error_summary_has_tail_and_threshold_metrics(tmp_path):
    config = _config(tmp_path)
    errors = build_enriched_error_rows(_features(), _predictions(), config)

    summary = summarize_errors(errors, config)

    h1 = summary.loc[summary["horizon"].eq(1)].iloc[0]
    assert h1["n_obs"] == 3
    assert h1["xgb_mae"] < h1["persistence_mae"]
    assert h1["xgb_abs_error_gt_10mw_count"] == 0
    assert h1["persistence_abs_error_gt_10mw_count"] == 1


def test_model_comparison_adds_multiple_baselines(tmp_path):
    config = _config(tmp_path)
    errors = build_enriched_error_rows(_features(), _predictions(), config)

    comparison = summarize_model_comparison(errors, config)

    assert set(comparison["model_key"]) == {
        "final_xgboost",
        "persistence",
        "yesterday_same_hour",
        "last_week_same_hour",
    }
    h24_yesterday = comparison.loc[
        comparison["horizon"].eq(24)
        & comparison["model_key"].eq("yesterday_same_hour")
    ].iloc[0]
    assert h24_yesterday["coverage_rate"] == 1.0
    assert h24_yesterday["mae_delta_vs_xgb"] > 0


def test_alert_thresholds_use_train_split_only(tmp_path):
    config = _config(tmp_path)

    thresholds = summarize_alert_thresholds(_features(), config)

    assert set(thresholds["threshold"]) == {
        "min",
        "p50",
        "p75",
        "p90",
        "p95",
        "p99",
        "max",
        "mean",
    }
    assert set(thresholds["scope"]) == {"train"}
    assert thresholds.loc[thresholds["threshold"].eq("max"), "load_mw"].iloc[0] == 200.0


def test_top_outliers_are_per_horizon(tmp_path):
    config = _config(tmp_path)
    errors = build_enriched_error_rows(_features(), _predictions(), config)

    outliers = top_outliers(errors, top_n=1)

    assert set(outliers["horizon"]) == {1, 24}
    assert outliers.groupby("horizon").size().eq(1).all()


def test_error_analysis_writes_outputs(tmp_path):
    config = _config(tmp_path)
    _features().to_parquet(config.modeling_features_path, index=False)
    _predictions().to_parquet(config.predictions_path, index=False)

    result = run_error_analysis(config)
    write_error_analysis_outputs(result, config)

    assert config.enriched_errors_path.exists()
    assert config.summary_path.exists()
    assert config.by_hour_path.exists()
    assert config.by_month_path.exists()
    assert config.by_load_bin_path.exists()
    assert config.outliers_path.exists()
    assert config.model_comparison_path.exists()
    assert config.alert_thresholds_path.exists()

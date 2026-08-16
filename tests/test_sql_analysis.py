from pathlib import Path

import pandas as pd
import pytest

from electricity_demand.sql_analysis import (
    QUERY_FILES,
    load_query,
    open_connection,
    resolve_artifacts,
    run_query,
)


def _write_analytics_artifacts(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    errors = pd.DataFrame(
        {
            "horizon": [1, 1, 1, 1, 24, 24],
            "timestamp_local": pd.date_range("2021-01-01", periods=6, freq="h"),
            "target_timestamp": pd.date_range(
                "2021-01-01 01:00",
                periods=6,
                freq="h",
            ),
            "actual": [90.0, 110.0, 120.0, 80.0, 100.0, 130.0],
            "prediction": [95.0, 105.0, 85.0, 130.0, 105.0, 120.0],
            "persistence_prediction": [92.0, 100.0, 100.0, 90.0, 90.0, 110.0],
        }
    )
    thresholds = pd.DataFrame(
        {
            "scope": ["train", "train", "test"],
            "threshold": ["p95", "p99", "p95"],
            "load_mw": [100.0, 120.0, 999.0],
        }
    )
    errors.to_parquet(directory / "final_xgboost_error_rows.parquet", index=False)
    thresholds.to_csv(
        directory / "final_xgboost_alert_thresholds.csv",
        index=False,
    )


def test_resolve_artifacts_prefers_full_then_falls_back_to_demo(tmp_path):
    demo_dir = tmp_path / "data" / "demo"
    _write_analytics_artifacts(demo_dir)

    demo = resolve_artifacts(tmp_path)
    assert demo.source_mode == "demo"
    assert demo.errors_path.parent == demo_dir

    full_dir = tmp_path / "data" / "modeling"
    _write_analytics_artifacts(full_dir)

    full = resolve_artifacts(tmp_path)
    assert full.source_mode == "full"
    assert full.errors_path.parent == full_dir


def test_resolve_artifacts_reports_both_missing_sources(tmp_path):
    with pytest.raises(FileNotFoundError, match="full.*demo"):
        resolve_artifacts(tmp_path)


def test_all_versioned_queries_run_against_demo_artifacts(tmp_path):
    pytest.importorskip("duckdb")
    _write_analytics_artifacts(tmp_path / "data" / "demo")
    connection, artifacts = open_connection(tmp_path)

    try:
        results = {
            name: run_query(name, connection=connection)
            for name in QUERY_FILES
        }
    finally:
        connection.close()

    assert artifacts.source_mode == "demo"
    assert set(results) == set(QUERY_FILES)
    assert all(not frame.empty for frame in results.values())
    assert {
        "horizon",
        "target_month",
        "xgboost_mae",
        "persistence_mae",
        "mae_improvement_pct",
    }.issubset(results["performance_by_month"].columns)
    assert {
        "target_date",
        "xgboost_rolling_30d_mae",
        "persistence_rolling_30d_mae",
    }.issubset(results["rolling_model_performance"].columns)


def test_peak_alert_query_uses_train_thresholds_and_safe_metrics(tmp_path):
    pytest.importorskip("duckdb")
    _write_analytics_artifacts(tmp_path / "data" / "demo")

    result = run_query("peak_alert_confusion", root=tmp_path)
    h1_p95 = result.loc[
        result["horizon"].eq(1) & result["threshold"].eq("p95")
    ].iloc[0]

    assert h1_p95["rows_evaluated"] == 4
    assert h1_p95["true_positive"] == 1
    assert h1_p95["false_positive"] == 1
    assert h1_p95["false_negative"] == 1
    assert h1_p95["true_negative"] == 1
    assert h1_p95["precision"] == pytest.approx(0.5)
    assert h1_p95["recall"] == pytest.approx(0.5)
    assert set(result["threshold"]) == {"p95", "p99"}


def test_query_loader_rejects_unknown_names():
    with pytest.raises(ValueError, match="Unknown SQL query"):
        load_query("../../arbitrary")

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import streamlit_app as app


def _write_dashboard_artifacts(directory: Path, filenames: dict[str, str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    errors = pd.DataFrame(
        {
            "horizon": [1, 1, 24, 24],
            "timestamp_local": pd.date_range("2021-01-01", periods=4, freq="h"),
            "target_timestamp": pd.date_range("2021-01-01 01:00", periods=4, freq="h"),
            "actual": [90.0, 110.0, 80.0, 130.0],
            "prediction": [95.0, 105.0, 120.0, 125.0],
        }
    )
    comparison = pd.DataFrame(
        {
            "horizon": [1],
            "model_key": ["final_xgboost"],
            "model_name": ["Final XGBoost"],
            "mae": [10.0],
            "rmse": [12.0],
            "p95_abs_error": [20.0],
            "p99_abs_error": [30.0],
        }
    )
    thresholds = pd.DataFrame(
        {
            "scope": ["train", "train"],
            "threshold": ["p95", "p99"],
            "load_mw": [100.0, 120.0],
        }
    )
    feature_importance = pd.DataFrame(
        {
            "horizon": [1],
            "feature": ["load_current"],
            "importance": [0.9],
        }
    )
    errors.to_parquet(directory / filenames["errors"], index=False)
    comparison.to_csv(directory / filenames["comparison"], index=False)
    thresholds.to_csv(directory / filenames["thresholds"], index=False)
    feature_importance.to_csv(directory / filenames["feature_importance"], index=False)


def _patch_artifact_dirs(monkeypatch, tmp_path):
    full_dir = tmp_path / "data" / "modeling"
    demo_dir = tmp_path / "data" / "demo"
    monkeypatch.setattr(app, "ROOT", tmp_path)
    monkeypatch.setattr(app, "FULL_ARTIFACT_DIR", full_dir)
    monkeypatch.setattr(app, "DEMO_ARTIFACT_DIR", demo_dir)
    return full_dir, demo_dir


def test_load_artifacts_prefers_full_artifacts(monkeypatch, tmp_path):
    full_dir, demo_dir = _patch_artifact_dirs(monkeypatch, tmp_path)
    _write_dashboard_artifacts(full_dir, app.FULL_ARTIFACT_FILES)
    _write_dashboard_artifacts(demo_dir, app.DEMO_ARTIFACT_FILES)

    artifacts = app.load_artifacts.__wrapped__()

    assert artifacts.source_mode == "full"
    assert artifacts.source_dir == full_dir
    assert len(artifacts.errors) == 4
    assert not artifacts.feature_importance.empty


def test_load_artifacts_falls_back_to_demo(monkeypatch, tmp_path):
    _, demo_dir = _patch_artifact_dirs(monkeypatch, tmp_path)
    _write_dashboard_artifacts(demo_dir, app.DEMO_ARTIFACT_FILES)

    artifacts = app.load_artifacts.__wrapped__()

    assert artifacts.source_mode == "demo"
    assert artifacts.source_dir == demo_dir
    assert artifacts.errors["target_timestamp"].dtype.kind == "M"


def test_load_artifacts_raises_clear_error_when_missing(monkeypatch, tmp_path):
    _patch_artifact_dirs(monkeypatch, tmp_path)

    with pytest.raises(FileNotFoundError, match="Full artifacts missing"):
        app.load_artifacts.__wrapped__()


def test_risk_confusion_matrix_and_precision_recall():
    frame = pd.DataFrame(
        {
            "actual": [90.0, 110.0, 120.0, 80.0],
            "prediction": [95.0, 105.0, 85.0, 130.0],
        }
    )

    matrix = app._risk_confusion_matrix(frame, 100.0)
    stats = app._risk_confusion_stats(matrix)

    assert matrix.tolist() == [[1, 1], [1, 1]]
    assert stats["tp"] == 1
    assert stats["fp"] == 1
    assert stats["fn"] == 1
    assert stats["tn"] == 1
    assert stats["precision"] == 0.5
    assert stats["recall"] == 0.5


def test_risk_confusion_stats_handles_zero_predicted_high():
    matrix = np.array([[2, 0], [3, 0]])

    stats = app._risk_confusion_stats(matrix)

    assert stats["predicted_high"] == 0
    assert stats["actual_high"] == 3
    assert stats["precision"] == 0.0
    assert stats["recall"] == 0.0

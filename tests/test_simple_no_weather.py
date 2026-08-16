import numpy as np
import pandas as pd
import pytest

import electricity_demand.simple_no_weather as simple


def _thresholds():
    return pd.DataFrame(
        {
            "scope": ["train", "train"],
            "threshold": ["p95", "p99"],
            "load_mw": [115.0, 125.0],
        }
    )


def _tiny_features(periods=120):
    idx = np.arange(periods, dtype=float)
    load = 100 + idx * 0.25 + 3 * np.sin(idx / 4)
    hour = idx % 24
    frame = pd.DataFrame(
        {
            "timestamp_local": pd.date_range("2020-01-01", periods=periods, freq="h"),
            "split": np.where(idx < 70, "train", np.where(idx < 95, "validation", "test")),
            "load_current": load,
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
        }
    )
    frame["target_h1"] = frame["load_current"].shift(-1)
    frame["target_h1_timestamp"] = frame["timestamp_local"] + pd.Timedelta(hours=1)
    frame["target_h1_status"] = np.where(
        frame["target_h1"].notna(),
        "ok",
        "missing_future_timestamp",
    )
    return frame


def test_risk_counts_handles_confusion_cases_and_zero_predictions():
    counts = simple._risk_counts(
        actual=np.array([90.0, 110.0, 130.0, 140.0]),
        predicted=np.array([95.0, 120.0, 100.0, 150.0]),
        threshold=115.0,
    )

    assert counts["tp"] == 1
    assert counts["fp"] == 1
    assert counts["fn"] == 1
    assert counts["precision"] == 0.5
    assert counts["recall"] == 0.5

    zero_predicted_high = simple._risk_counts(
        actual=np.array([130.0, 140.0]),
        predicted=np.array([100.0, 105.0]),
        threshold=115.0,
    )

    assert zero_predicted_high["precision"] == 0.0
    assert zero_predicted_high["recall"] == 0.0


def test_validate_feature_sets_reports_missing_columns(monkeypatch):
    monkeypatch.setattr(
        simple,
        "FEATURE_SETS",
        {"small": ["load_current", "hour_sin"]},
    )

    with pytest.raises(ValueError, match="Missing required no-weather features"):
        simple.run_simple_no_weather_benchmark(
            pd.DataFrame({"load_current": [100.0]}),
            _thresholds(),
            horizons=[1],
        )


def test_run_simple_no_weather_benchmark_smoke_without_xgboost(monkeypatch):
    monkeypatch.setattr(
        simple,
        "FEATURE_SETS",
        {"current_hour": ["load_current", "hour_sin", "hour_cos"]},
    )
    monkeypatch.setattr(simple, "_evaluate_xgboost", lambda *args, **kwargs: [])

    result = simple.run_simple_no_weather_benchmark(
        _tiny_features(),
        _thresholds(),
        horizons=[1],
    )

    assert set(result.metrics["split"]) == {"validation", "test"}
    assert set(result.metrics["model"]) == {
        "persistence",
        "ridge_delta",
        "hgb_direct",
        "hgb_delta",
    }
    assert set(result.metrics["feature_set"]) == {"current_hour"}
    assert result.metrics["mae"].notna().all()

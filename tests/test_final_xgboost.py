from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from electricity_demand.config import parse_final_xgboost_config
from electricity_demand.final_xgboost import (
    build_hpo_candidates,
    run_final_xgboost_training,
    select_best_hpo_trial,
    write_final_xgboost_outputs,
)


def _config(tmp_path, horizons=None):
    return parse_final_xgboost_config(
        {
            "region": "DAYTON",
            "input": {
                "modeling_features": str(tmp_path / "features.parquet"),
                "selected_features": str(tmp_path / "selected.csv"),
                "target_column": "DAYTON_MW",
                "timestamp_column": "timestamp_local",
            },
            "forecast": {"horizons": horizons or [1, 2]},
            "training": {
                "n_trials": 2,
                "early_stopping_rounds": 2,
                "random_state": 42,
                "n_jobs": 1,
                "baseline_params": {
                    "n_estimators": 8,
                    "learning_rate": 0.1,
                    "max_depth": 2,
                    "min_child_weight": 1.0,
                    "subsample": 1.0,
                    "colsample_bytree": 1.0,
                    "gamma": 0.0,
                    "reg_alpha": 0.0,
                    "reg_lambda": 1.0,
                    "max_bin": 256,
                },
                "search_space": {
                    "n_estimators": [8, 12],
                    "learning_rate": [0.05, 0.1],
                    "max_depth": [2, 3],
                    "min_child_weight": [1.0],
                    "subsample": [1.0],
                    "colsample_bytree": [1.0],
                    "gamma": [0.0],
                    "reg_alpha": [0.0],
                    "reg_lambda": [1.0],
                    "max_bin": [256],
                },
            },
            "outputs": {
                "metrics": str(tmp_path / "final_metrics.csv"),
                "hpo_trials": str(tmp_path / "hpo_trials.csv"),
                "predictions": str(tmp_path / "predictions.parquet"),
                "feature_importance": str(tmp_path / "importance.csv"),
                "selected_params": str(tmp_path / "selected_params.csv"),
                "feature_columns": str(tmp_path / "feature_columns.csv"),
                "manifest": str(tmp_path / "manifest.json"),
                "model_dir": str(tmp_path / "final_models"),
            },
        },
        base_dir=tmp_path,
    )


def _selected_features():
    return pd.DataFrame(
        {
            "feature": [
                "load_current",
                "sequence_load_lag_1",
                "temperature_2m",
                "target_h1",
                "target_h2_status",
            ],
            "kind": ["base", "base", "weather", "base", "base"],
            "in_chosen_set": [True, True, True, True, True],
        }
    )


def _features(periods=90):
    idx = np.arange(periods, dtype=float)
    timestamp = pd.date_range("2020-01-01", periods=periods, freq="h")
    load = 100 + idx * 0.3 + 2 * np.sin(idx / 5)
    frame = pd.DataFrame(
        {
            "model_row_id": np.arange(periods),
            "timestamp_local": timestamp,
            "split": np.where(idx < 50, "train", np.where(idx < 68, "validation", "test")),
            "DAYTON_MW": load,
            "calendar_load_lag_24": pd.Series(load).shift(24),
            "load_current": load,
            "sequence_load_lag_1": pd.Series(load).shift(1),
            "temperature_2m": 12 + np.sin(idx / 8),
        }
    )
    for horizon in [1, 2]:
        frame[f"target_h{horizon}"] = frame["DAYTON_MW"].shift(-horizon)
        frame[f"target_h{horizon}_timestamp"] = timestamp + pd.Timedelta(hours=horizon)
        frame[f"target_h{horizon}_status"] = np.where(
            frame[f"target_h{horizon}"].notna(),
            "ok",
            "missing_future_timestamp",
        )
    return frame


def test_hpo_candidates_include_baseline_first_and_are_unique(tmp_path):
    config = _config(tmp_path)

    candidates = build_hpo_candidates(config)

    assert candidates[0]["candidate_source"] == "baseline"
    assert candidates[0]["params"]["n_estimators"] == 8
    unique_keys = {tuple(sorted(candidate["params"].items())) for candidate in candidates}
    assert len(unique_keys) == len(candidates)


def test_select_best_hpo_trial_uses_validation_mae():
    trials = pd.DataFrame(
        {
            "trial_id": [0, 1, 2],
            "status": ["ok", "ok", "candidate_failed"],
            "validation_mae": [5.0, 4.0, 1.0],
            "validation_rmse": [6.0, 7.0, 2.0],
            "best_iteration": [3, 4, 1],
        }
    )

    selected = select_best_hpo_trial(trials)

    assert selected["trial_id"] == 1


def test_final_xgboost_training_smoke_writes_final_models(tmp_path):
    pytest.importorskip("xgboost")
    config = _config(tmp_path)
    _features().to_parquet(config.modeling_features_path, index=False)
    _selected_features().to_csv(config.selected_features_path, index=False)

    result = run_final_xgboost_training(config)
    write_final_xgboost_outputs(result, config)

    assert set(result.selected_params["horizon"]) == {1, 2}
    assert set(result.metrics["model_stage"]) == {"selection_model", "final_refit_model"}
    assert set(result.metrics["horizon"]) == {1, 2}
    assert not result.hpo_trials.empty
    assert not result.feature_importance.empty
    assert not result.predictions.empty
    assert "target_h1" not in set(result.feature_columns["feature"])
    assert "target_h2_status" not in set(result.feature_columns["feature"])
    assert all(path.exists() for path in result.model_paths)
    assert config.metrics_path.exists()
    assert config.hpo_trials_path.exists()
    assert config.predictions_path.exists()
    assert config.feature_importance_path.exists()
    assert config.selected_params_path.exists()
    assert config.feature_columns_path.exists()
    assert config.manifest_path.exists()
    assert all(
        not Path(model["model_path"]).is_absolute()
        for model in result.manifest["models"]
    )
    assert "Target timestamps must remain inside the origin row's split." in (
        result.manifest["leakage_notes"]
    )

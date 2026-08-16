from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .config import FinalXGBoostConfig, load_final_xgboost_config
from .final_xgboost import (
    FinalXGBoostRunResult,
    run_final_xgboost_training,
    write_final_xgboost_outputs,
)


def run_from_config(config_path: str | Path) -> FinalXGBoostRunResult:
    config = load_final_xgboost_config(config_path)
    result = run_final_xgboost_training(config)
    write_final_xgboost_outputs(result, config)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m electricity_demand.final_xgboost_pipeline",
        description="Run final Dayton XGBoost HPO and training.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="Run final XGBoost training.")
    run_parser.add_argument(
        "--config",
        required=True,
        help="Path to the YAML final XGBoost config.",
    )
    args = parser.parse_args(argv)

    if args.command == "run":
        try:
            config: FinalXGBoostConfig = load_final_xgboost_config(args.config)
            result = run_final_xgboost_training(config)
            write_final_xgboost_outputs(result, config)
        except (FileNotFoundError, ValueError, ImportError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        headline = result.metrics.loc[
            result.metrics["model_stage"].eq("final_refit_model"),
            ["horizon", "split", "n_obs", "mae", "mase"],
        ]
        print(
            "Built final XGBoost models for "
            f"{config.region}: {len(result.model_paths)} model files, "
            f"{len(result.feature_columns)} features. Manifest: {config.manifest_path}."
        )
        if not headline.empty:
            print("Final refit test metrics:")
            print(headline.to_string(index=False))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .config import ErrorAnalysisConfig, load_error_analysis_config
from .error_analysis import (
    ErrorAnalysisResult,
    run_error_analysis,
    write_error_analysis_outputs,
)


def run_from_config(config_path: str | Path) -> ErrorAnalysisResult:
    config = load_error_analysis_config(config_path)
    result = run_error_analysis(config)
    write_error_analysis_outputs(result, config)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m electricity_demand.error_analysis_pipeline",
        description="Analyze final XGBoost errors against simple baselines.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="Run final error analysis.")
    run_parser.add_argument(
        "--config",
        required=True,
        help="Path to the YAML error-analysis config.",
    )
    args = parser.parse_args(argv)

    if args.command == "run":
        try:
            config: ErrorAnalysisConfig = load_error_analysis_config(args.config)
            result = run_error_analysis(config)
            write_error_analysis_outputs(result, config)
        except (FileNotFoundError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        headline = result.summary[
            [
                "horizon",
                "n_obs",
                "xgb_mae",
                "persistence_mae",
                "mae_reduction_mw",
                "mae_reduction_pct",
                "xgb_p95_abs_error",
            ]
        ]
        print(
            "Built final XGBoost error analysis for "
            f"{config.region}: {len(result.enriched_errors)} forecast rows. "
            f"Summary: {config.summary_path}. "
            f"Comparison: {config.model_comparison_path}."
        )
        print(headline.to_string(index=False))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

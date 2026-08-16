from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .config import ModelingConfig, load_modeling_config
from .modeling import ModelingRunResult, run_modeling, write_modeling_outputs


def run_from_config(config_path: str | Path) -> ModelingRunResult:
    config = load_modeling_config(config_path)
    result = run_modeling(config)
    write_modeling_outputs(result, config)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m electricity_demand.modeling_pipeline",
        description="Build timestamp-aware features, select weather inputs, and run baselines.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="Build modeling features.")
    run_parser.add_argument(
        "--config",
        required=True,
        help="Path to the YAML modeling config.",
    )
    args = parser.parse_args(argv)

    if args.command == "run":
        try:
            config: ModelingConfig = load_modeling_config(args.config)
            result = run_modeling(config)
            write_modeling_outputs(result, config)
        except (FileNotFoundError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        comparable_validation = result.metrics.loc[
            result.metrics["split"].eq("validation")
        ]
        best_validation = (
            comparable_validation
            .sort_values(["horizon", "mae"])
            .groupby("horizon", as_index=False)
            .first()
        )
        print(
            "Built modeling features for "
            f"{config.region}: {len(result.features):,} rows x "
            f"{len(result.features.columns):,} columns. "
            f"Metrics: {config.metrics_path}."
        )
        if not best_validation.empty:
            headline = best_validation.loc[
                best_validation["horizon"].isin(config.headline_horizons),
                ["horizon", "model", "mae"],
            ]
            print("Best full-period validation models:")
            print(headline.to_string(index=False))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

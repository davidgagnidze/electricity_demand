from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
import sys

import pandas as pd

from .config import PipelineConfig, load_config
from .load import read_load_data
from .merge import merge_usage_and_weather, prepare_modeling_input
from .weather import OpenMeteoError, WeatherFetchResult, fetch_weather

WeatherFetcher = Callable[[PipelineConfig, object, object], WeatherFetchResult]


def build_dataset(
    config: PipelineConfig,
    weather_fetcher: WeatherFetcher = fetch_weather,
) -> pd.DataFrame:
    load_result = read_load_data(config)
    if load_result.frame.empty:
        raise ValueError("Load file produced no valid hourly rows.")

    start_date = load_result.frame["timestamp_local"].min().date()
    end_date = load_result.frame["timestamp_local"].max().date()
    weather_result = weather_fetcher(config, start_date, end_date)

    return merge_usage_and_weather(
        load_frame=load_result.frame,
        weather_frame=weather_result.frame,
    )


def write_outputs(
    frame: pd.DataFrame,
    config: PipelineConfig,
) -> None:
    config.output_parquet.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(config.output_parquet, index=False)

    modeling_input = prepare_modeling_input(
        frame,
        target_column=config.target_column,
        source_datetime_column=config.datetime_column,
    )
    config.modeling_input_parquet.parent.mkdir(parents=True, exist_ok=True)
    modeling_input.to_parquet(config.modeling_input_parquet, index=False)

    if config.write_csv and config.output_csv is not None:
        config.output_csv.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(config.output_csv, index=False)


def build_from_config(config_path: str | Path) -> pd.DataFrame:
    config = load_config(config_path)
    frame = build_dataset(config)
    write_outputs(frame, config)
    return frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m electricity_demand.data_pipeline",
        description="Build Dayton electricity usage plus Open-Meteo weather dataset.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser(
        "build",
        help="Build the merged dataset and row-preserving modeling input.",
    )
    build_parser.add_argument(
        "--config",
        required=True,
        help="Path to the YAML pipeline config.",
    )
    args = parser.parse_args(argv)

    if args.command == "build":
        try:
            config = load_config(args.config)
            frame = build_dataset(config)
            write_outputs(frame, config)
        except (FileNotFoundError, ValueError, OpenMeteoError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(
            "Built "
            f"{len(frame):,} rows x {len(frame.columns):,} columns for {config.region}. "
            f"Merged data: {config.output_parquet}. "
            f"Modeling input: {config.modeling_input_parquet}."
        )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

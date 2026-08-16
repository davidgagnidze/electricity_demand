from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import PipelineConfig


@dataclass(frozen=True)
class LoadDataResult:
    frame: pd.DataFrame


def read_load_data(config: PipelineConfig) -> LoadDataResult:
    if not config.load_file.exists():
        raise FileNotFoundError(
            "Missing Dayton load file. Download the Kaggle Hourly Energy Consumption "
            f"dataset and place DAYTON_hourly.csv at {config.load_file}."
        )

    raw = pd.read_csv(config.load_file)
    datetime_column = _resolve_datetime_column(raw, config.datetime_column)
    if config.target_column not in raw.columns:
        raise ValueError(
            f"Expected target column {config.target_column!r} in {config.load_file}; "
            f"found columns: {list(raw.columns)}"
        )

    frame = raw.copy()
    frame.insert(0, "source_row_id", range(len(frame)))
    frame["timestamp_local"] = pd.to_datetime(frame[datetime_column], errors="coerce")
    frame[config.target_column] = pd.to_numeric(frame[config.target_column], errors="coerce")
    return LoadDataResult(frame=frame)


def _resolve_datetime_column(frame: pd.DataFrame, configured: str) -> str:
    if configured in frame.columns:
        return configured
    lowered = {column.lower(): column for column in frame.columns}
    for candidate in (configured.lower(), "datetime", "date", "timestamp", "time"):
        if candidate in lowered:
            return lowered[candidate]
    raise ValueError(
        f"Could not find datetime column {configured!r}; found columns: {list(frame.columns)}"
    )

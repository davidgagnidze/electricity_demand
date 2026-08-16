from __future__ import annotations

import pandas as pd


def merge_usage_and_weather(
    load_frame: pd.DataFrame,
    weather_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Preserve raw load rows and attach same-time local weather values."""
    if "timestamp_local" not in load_frame.columns:
        raise ValueError("Load frame must contain timestamp_local.")
    if "timestamp_local" not in weather_frame.columns:
        raise ValueError("Weather frame must contain timestamp_local.")

    weather = weather_frame.drop_duplicates(subset=["timestamp_local"], keep="first")
    return load_frame.merge(
        weather,
        on="timestamp_local",
        how="left",
        sort=False,
    )


def prepare_modeling_input(
    merged: pd.DataFrame,
    target_column: str,
    source_datetime_column: str,
) -> pd.DataFrame:
    """Apply only row-preserving cleanup needed by the modeling pipeline."""
    required = {"source_row_id", "timestamp_local", target_column}
    missing = sorted(required.difference(merged.columns))
    if missing:
        raise ValueError(f"Merged frame is missing required columns: {missing}")

    cleaned = merged.copy()
    cleaned["timestamp_local"] = pd.to_datetime(
        cleaned["timestamp_local"], errors="coerce"
    )

    if source_datetime_column in cleaned.columns:
        source_timestamp = pd.to_datetime(
            cleaned[source_datetime_column], errors="coerce"
        )
        timestamps_match = source_timestamp.eq(cleaned["timestamp_local"]) | (
            source_timestamp.isna() & cleaned["timestamp_local"].isna()
        )
        if timestamps_match.all():
            cleaned = cleaned.drop(columns=source_datetime_column)

    protected = {"source_row_id", "timestamp_local", target_column}
    all_null = [
        column
        for column in cleaned.columns
        if column not in protected and cleaned[column].isna().all()
    ]
    if all_null:
        cleaned = cleaned.drop(columns=all_null)

    cleaned = cleaned.sort_values(
        ["timestamp_local", "source_row_id"], kind="mergesort"
    ).reset_index(drop=True)
    leading = ["source_row_id", "timestamp_local", target_column]
    trailing = [column for column in cleaned.columns if column not in leading]
    cleaned = cleaned[leading + trailing]

    if len(cleaned) != len(merged):
        raise AssertionError("Modeling-input cleanup changed the row count.")
    if set(cleaned["source_row_id"]) != set(merged["source_row_id"]):
        raise AssertionError("Modeling-input cleanup changed source row IDs.")
    return cleaned

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha1
import json
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

from .config import PipelineConfig


class OpenMeteoError(RuntimeError):
    """Raised when Open-Meteo cannot satisfy a weather request."""


@dataclass(frozen=True)
class WeatherFetchResult:
    frame: pd.DataFrame
    skipped_variables: list[dict[str, str]]
    cache_files: list[str]
    requested_variables: list[str]


class OpenMeteoClient:
    def __init__(self, timeout_seconds: int = 60) -> None:
        self.timeout_seconds = timeout_seconds

    def fetch_json(self, url: str, params: dict[str, object]) -> dict[str, object]:
        try:
            response = requests.get(url, params=params, timeout=self.timeout_seconds)
        except requests.RequestException as exc:
            raise OpenMeteoError(f"Open-Meteo request failed: {exc}") from exc
        try:
            payload = response.json()
        except ValueError as exc:
            raise OpenMeteoError(f"Open-Meteo returned non-JSON response: {exc}") from exc
        if response.status_code >= 400 or payload.get("error"):
            reason = payload.get("reason", response.text[:300])
            raise OpenMeteoError(str(reason))
        return payload


def fetch_weather(
    config: PipelineConfig,
    start_date: date,
    end_date: date,
    client: OpenMeteoClient | None = None,
) -> WeatherFetchResult:
    client = client or OpenMeteoClient()
    config.cache_dir.mkdir(parents=True, exist_ok=True)

    chunks: list[pd.DataFrame] = []
    skipped: list[dict[str, str]] = []
    cache_files: list[str] = []
    requested = list(config.required_weather_variables)

    for chunk_start, chunk_end in _year_chunks(start_date, end_date):
        required_payload, required_cache = _read_or_fetch_chunk(
            config=config,
            variables=config.required_weather_variables,
            start_date=chunk_start,
            end_date=chunk_end,
            cache_label="required",
            client=client,
        )
        cache_files.append(str(required_cache))
        chunk_frame = flatten_open_meteo_payload(required_payload, config.timezone)

        for variable in config.optional_weather_variables:
            requested.append(variable)
            try:
                optional_payload, optional_cache = _read_or_fetch_chunk(
                    config=config,
                    variables=[variable],
                    start_date=chunk_start,
                    end_date=chunk_end,
                    cache_label=f"optional_{variable}",
                    client=client,
                )
                cache_files.append(str(optional_cache))
            except OpenMeteoError as exc:
                skipped.append({"variable": variable, "reason": str(exc)})
                continue

            optional_frame = flatten_open_meteo_payload(optional_payload, config.timezone)
            optional_columns = ["timestamp_local", variable]
            chunk_frame = chunk_frame.merge(
                optional_frame[optional_columns],
                on="timestamp_local",
                how="left",
            )

        chunks.append(chunk_frame)

    if not chunks:
        frame = pd.DataFrame(columns=["timestamp_local"])
    else:
        frame = (
            pd.concat(chunks, ignore_index=True)
            .drop_duplicates(subset=["timestamp_local"], keep="last")
            .sort_values("timestamp_local")
            .reset_index(drop=True)
        )
    return WeatherFetchResult(
        frame=frame,
        skipped_variables=skipped,
        cache_files=cache_files,
        requested_variables=requested,
    )


def flatten_open_meteo_payload(payload: dict[str, object], timezone: str) -> pd.DataFrame:
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise ValueError("Open-Meteo payload does not contain hourly.time")

    times = hourly["time"]
    if not isinstance(times, list):
        raise ValueError("Open-Meteo hourly.time must be a list")

    data: dict[str, object] = {
        "timestamp_local": pd.to_datetime(times, errors="coerce"),
    }
    row_count = len(times)
    for key, values in hourly.items():
        if key == "time":
            continue
        if not isinstance(values, list):
            continue
        if len(values) != row_count:
            raise ValueError(
                f"Open-Meteo hourly.{key} length {len(values)} does not match time length {row_count}"
            )
        data[key] = values

    frame = pd.DataFrame(data).dropna(subset=["timestamp_local"])
    return frame.sort_values("timestamp_local").reset_index(drop=True)


def _read_or_fetch_chunk(
    config: PipelineConfig,
    variables: list[str],
    start_date: date,
    end_date: date,
    cache_label: str,
    client: OpenMeteoClient,
) -> tuple[dict[str, object], Path]:
    cache_path = _cache_path(config, variables, start_date, end_date, cache_label)
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as handle:
            return json.load(handle), cache_path

    params = _archive_params(config, variables, start_date, end_date)
    payload = client.fetch_json(config.api_url, params)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    return payload, cache_path


def _archive_params(
    config: PipelineConfig,
    variables: Iterable[str],
    start_date: date,
    end_date: date,
) -> dict[str, object]:
    params: dict[str, object] = {
        "latitude": config.latitude,
        "longitude": config.longitude,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": ",".join(variables),
        "timezone": config.timezone,
        "temperature_unit": config.units.temperature_unit,
        "wind_speed_unit": config.units.wind_speed_unit,
        "precipitation_unit": config.units.precipitation_unit,
    }
    if config.weather_model:
        params["models"] = config.weather_model
    return params


def _cache_path(
    config: PipelineConfig,
    variables: list[str],
    start_date: date,
    end_date: date,
    cache_label: str,
) -> Path:
    digest_source = "|".join(
        [
            config.api_url,
            config.region,
            str(config.latitude),
            str(config.longitude),
            config.timezone,
            config.weather_model,
            ",".join(sorted(variables)),
            start_date.isoformat(),
            end_date.isoformat(),
        ]
    )
    digest = sha1(digest_source.encode("utf-8")).hexdigest()[:12]
    filename = (
        f"{config.region.lower()}_{start_date:%Y%m%d}_{end_date:%Y%m%d}_"
        f"{cache_label}_{digest}.json"
    )
    return config.cache_dir / filename


def _year_chunks(start_date: date, end_date: date) -> list[tuple[date, date]]:
    if end_date < start_date:
        raise ValueError("end_date must be on or after start_date")

    chunks: list[tuple[date, date]] = []
    current = start_date
    while current <= end_date:
        chunk_end = min(date(current.year, 12, 31), end_date)
        chunks.append((current, chunk_end))
        current = date(current.year + 1, 1, 1)
    return chunks

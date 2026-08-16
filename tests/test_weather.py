import pandas as pd
import pytest

from electricity_demand.config import parse_config
from electricity_demand.weather import OpenMeteoClient, OpenMeteoError, fetch_weather, flatten_open_meteo_payload


def test_flatten_open_meteo_payload():
    payload = {
        "hourly": {
            "time": ["2020-01-01T00:00", "2020-01-01T01:00"],
            "temperature_2m": [2.0, 3.0],
            "weather_code": [0, 1],
        }
    }

    frame = flatten_open_meteo_payload(payload, "America/New_York")

    assert list(frame["temperature_2m"]) == [2.0, 3.0]
    assert list(frame["weather_code"]) == [0, 1]
    assert list(frame["timestamp_local"]) == [
        pd.Timestamp("2020-01-01 00:00"),
        pd.Timestamp("2020-01-01 01:00"),
    ]


def test_fetch_weather_skips_unsupported_optional_variable(tmp_path):
    class FakeClient(OpenMeteoClient):
        def fetch_json(self, url, params):
            hourly = params["hourly"]
            if hourly == "snow_depth":
                raise OpenMeteoError("Variable snow_depth is not valid")
            return {
                "hourly": {
                    "time": ["2020-01-01T00:00", "2020-01-01T01:00"],
                    hourly: [1.0, 2.0],
                }
            }

    config = parse_config(
        {
            "region": "DAYTON",
            "load": {
                "file": "unused.csv",
                "target_column": "DAYTON_MW",
            },
            "weather": {
                "latitude": 39.7589,
                "longitude": -84.1916,
                "timezone": "America/New_York",
                "cache_dir": str(tmp_path / "cache"),
                "required_variables": ["temperature_2m"],
                "optional_variables": ["snow_depth"],
            },
        },
        base_dir=tmp_path,
    )

    result = fetch_weather(
        config,
        start_date=__import__("datetime").date(2020, 1, 1),
        end_date=__import__("datetime").date(2020, 1, 1),
        client=FakeClient(),
    )

    assert "temperature_2m" in result.frame.columns
    assert result.skipped_variables == [
        {"variable": "snow_depth", "reason": "Variable snow_depth is not valid"}
    ]


@pytest.mark.live
def test_live_open_meteo_smoke(monkeypatch, tmp_path):
    import datetime as dt
    import os

    if os.environ.get("LIVE_OPEN_METEO") != "1":
        pytest.skip("Set LIVE_OPEN_METEO=1 to call Open-Meteo.")

    config = parse_config(
        {
            "region": "DAYTON",
            "load": {
                "file": "unused.csv",
                "target_column": "DAYTON_MW",
            },
            "weather": {
                "latitude": 39.7589,
                "longitude": -84.1916,
                "timezone": "America/New_York",
                "cache_dir": str(tmp_path / "cache"),
                "required_variables": ["temperature_2m", "relative_humidity_2m"],
                "optional_variables": [],
            },
        },
        base_dir=tmp_path,
    )

    result = fetch_weather(
        config,
        start_date=dt.date(2020, 1, 1),
        end_date=dt.date(2020, 1, 7),
    )

    assert not result.frame.empty
    assert {"temperature_2m", "relative_humidity_2m"}.issubset(result.frame.columns)

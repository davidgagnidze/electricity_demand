import numpy as np
import pandas as pd

from electricity_demand.config import parse_config
from electricity_demand.data_pipeline import build_dataset, write_outputs
from electricity_demand.weather import WeatherFetchResult


def test_full_pipeline_with_fixture_weather(tmp_path):
    load_path = tmp_path / "data/raw/load/DAYTON_hourly.csv"
    load_path.parent.mkdir(parents=True)
    local_times = pd.date_range("2020-01-01", periods=200, freq="h")
    pd.DataFrame(
        {
            "Datetime": local_times.strftime("%Y-%m-%d %H:%M:%S"),
            "DAYTON_MW": np.arange(1000, 1200, dtype=float),
        }
    ).to_csv(load_path, index=False)

    config = parse_config(
        {
            "region": "DAYTON",
            "load": {
                "file": str(load_path),
                "target_column": "DAYTON_MW",
            },
            "weather": {
                "latitude": 39.7589,
                "longitude": -84.1916,
                "timezone": "America/New_York",
                "required_variables": ["temperature_2m", "relative_humidity_2m"],
                "optional_variables": [],
            },
            "outputs": {
                "merged_parquet": str(tmp_path / "processed/usage_weather.parquet"),
                "modeling_input_parquet": str(
                    tmp_path / "processed/usage_weather_cleaned.parquet"
                ),
                "csv": str(tmp_path / "processed/usage_weather.csv"),
                "write_csv": True,
            },
        },
        base_dir=tmp_path,
    )

    def fixture_weather_fetcher(_config, _start_date, _end_date):
        return WeatherFetchResult(
            frame=pd.DataFrame(
                {
                    "timestamp_local": local_times,
                    "temperature_2m": np.full(200, 20.0),
                    "relative_humidity_2m": np.full(200, 55.0),
                }
            ),
            skipped_variables=[],
            cache_files=[],
            requested_variables=["temperature_2m", "relative_humidity_2m"],
        )

    frame = build_dataset(config, weather_fetcher=fixture_weather_fetcher)
    write_outputs(frame, config)

    assert frame.shape[0] == 200
    assert set(frame.columns) == {
        "source_row_id",
        "Datetime",
        "DAYTON_MW",
        "timestamp_local",
        "temperature_2m",
        "relative_humidity_2m",
    }
    assert list(frame["source_row_id"].head(3)) == [0, 1, 2]
    assert config.output_parquet.exists()
    assert config.modeling_input_parquet.exists()
    assert config.output_csv and config.output_csv.exists()

    modeling_input = pd.read_parquet(config.modeling_input_parquet)
    assert len(modeling_input) == len(frame)
    assert "Datetime" not in modeling_input.columns
    assert modeling_input["timestamp_local"].is_monotonic_increasing

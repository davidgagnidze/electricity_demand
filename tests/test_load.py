import pandas as pd

from electricity_demand.config import parse_config
from electricity_demand.load import read_load_data


def test_read_load_data_parses_dayton_fixture(tmp_path):
    load_path = tmp_path / "data/raw/load/DAYTON_hourly.csv"
    load_path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "Datetime": ["2020-01-01 00:00:00", "2020-01-01 01:00:00"],
            "DAYTON_MW": [1000, 1010],
        }
    ).to_csv(load_path, index=False)

    config = parse_config(
        {
            "region": "DAYTON",
            "load": {"file": str(load_path), "target_column": "DAYTON_MW"},
            "weather": {
                "latitude": 39.7589,
                "longitude": -84.1916,
                "timezone": "America/New_York",
            },
        },
        base_dir=tmp_path,
    )

    result = read_load_data(config)

    assert list(result.frame["DAYTON_MW"]) == [1000, 1010]
    assert list(result.frame["source_row_id"]) == [0, 1]
    assert list(result.frame["Datetime"]) == ["2020-01-01 00:00:00", "2020-01-01 01:00:00"]
    assert list(result.frame["timestamp_local"]) == [
        pd.Timestamp("2020-01-01 00:00:00"),
        pd.Timestamp("2020-01-01 01:00:00"),
    ]


def test_read_load_data_preserves_duplicate_local_timestamps(tmp_path):
    load_path = tmp_path / "data/raw/load/DAYTON_hourly.csv"
    load_path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "Datetime": [
                "2017-11-05 02:00:00",
                "2017-11-05 02:00:00",
                "2017-11-05 03:00:00",
            ],
            "DAYTON_MW": [1331, 1449, 1500],
        }
    ).to_csv(load_path, index=False)

    config = parse_config(
        {
            "region": "DAYTON",
            "load": {"file": str(load_path), "target_column": "DAYTON_MW"},
            "weather": {
                "latitude": 39.7589,
                "longitude": -84.1916,
                "timezone": "America/New_York",
            },
        },
        base_dir=tmp_path,
    )

    result = read_load_data(config)

    assert len(result.frame) == 3
    assert list(result.frame["source_row_id"]) == [0, 1, 2]
    assert list(result.frame["DAYTON_MW"]) == [1331, 1449, 1500]
    assert result.frame["timestamp_local"].duplicated(keep=False).sum() == 2


def test_read_load_data_fails_clearly_when_csv_missing(tmp_path):
    config = parse_config(
        {
            "region": "DAYTON",
            "load": {
                "file": "data/raw/load/DAYTON_hourly.csv",
                "target_column": "DAYTON_MW",
            },
            "weather": {
                "latitude": 39.7589,
                "longitude": -84.1916,
                "timezone": "America/New_York",
            },
        },
        base_dir=tmp_path,
    )

    try:
        read_load_data(config)
    except FileNotFoundError as exc:
        assert "place DAYTON_hourly.csv" in str(exc)
    else:
        raise AssertionError("Expected FileNotFoundError")

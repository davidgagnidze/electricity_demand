from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUERY_DIR = PROJECT_ROOT / "sql"

ERRORS_FILENAME = "final_xgboost_error_rows.parquet"
THRESHOLDS_FILENAME = "final_xgboost_alert_thresholds.csv"

QUERY_FILES = {
    "performance_by_month": "performance_by_month.sql",
    "performance_by_hour": "performance_by_hour.sql",
    "peak_alert_confusion": "peak_alert_confusion.sql",
    "rolling_model_performance": "rolling_model_performance.sql",
}


@dataclass(frozen=True)
class AnalyticsArtifacts:
    errors_path: Path
    thresholds_path: Path
    source_mode: str


def resolve_artifacts(root: Path = PROJECT_ROOT) -> AnalyticsArtifacts:
    """Prefer complete local artifacts, then fall back to the public demo set."""
    candidates = [
        (root / "data" / "modeling", "full"),
        (root / "data" / "demo", "demo"),
    ]
    missing_by_mode: dict[str, list[Path]] = {}

    for directory, source_mode in candidates:
        errors_path = directory / ERRORS_FILENAME
        thresholds_path = directory / THRESHOLDS_FILENAME
        missing = [
            path for path in [errors_path, thresholds_path] if not path.exists()
        ]
        if not missing:
            return AnalyticsArtifacts(
                errors_path=errors_path,
                thresholds_path=thresholds_path,
                source_mode=source_mode,
            )
        missing_by_mode[source_mode] = missing

    details = "; ".join(
        f"{mode}: {', '.join(str(path) for path in paths)}"
        for mode, paths in missing_by_mode.items()
    )
    raise FileNotFoundError(f"SQL analysis artifacts are missing ({details}).")


def open_connection(
    root: Path = PROJECT_ROOT,
) -> tuple[Any, AnalyticsArtifacts]:
    """Open an in-memory DuckDB connection with the analytics views registered."""
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError(
            'DuckDB is required for SQL analysis. Install it with pip install -e ".[analysis]".'
        ) from exc

    artifacts = resolve_artifacts(root)
    connection = duckdb.connect(database=":memory:")
    connection.read_parquet(str(artifacts.errors_path)).create_view(
        "forecast_errors",
        replace=True,
    )
    connection.read_csv(str(artifacts.thresholds_path)).create_view(
        "alert_thresholds",
        replace=True,
    )
    return connection, artifacts


def load_query(query_name: str, query_dir: Path = QUERY_DIR) -> str:
    """Load one approved query by name without accepting arbitrary file paths."""
    try:
        filename = QUERY_FILES[query_name]
    except KeyError as exc:
        available = ", ".join(QUERY_FILES)
        raise ValueError(
            f"Unknown SQL query {query_name!r}. Available queries: {available}."
        ) from exc
    return (query_dir / filename).read_text(encoding="utf-8")


def run_query(
    query_name: str,
    *,
    connection: Any | None = None,
    root: Path = PROJECT_ROOT,
    query_dir: Path = QUERY_DIR,
) -> pd.DataFrame:
    """Execute a named analytics query and return its result as a DataFrame."""
    owns_connection = connection is None
    if owns_connection:
        connection, _ = open_connection(root)

    try:
        return connection.sql(load_query(query_name, query_dir)).df()
    finally:
        if owns_connection:
            connection.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run DuckDB analytics against final forecast artifacts."
    )
    parser.add_argument(
        "--query",
        choices=[*QUERY_FILES, "all"],
        default="all",
        help="Named query to run (default: all).",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=12,
        help="Maximum rows to print per query (default: 12).",
    )
    args = parser.parse_args(argv)
    if args.rows < 1:
        parser.error("--rows must be at least 1")

    connection, artifacts = open_connection()
    query_names = list(QUERY_FILES) if args.query == "all" else [args.query]
    try:
        print(f"Artifact source: {artifacts.source_mode} ({artifacts.errors_path.parent})")
        for query_name in query_names:
            result = run_query(query_name, connection=connection)
            print(f"\n[{query_name}] rows={len(result)}")
            print(result.head(args.rows).to_string(index=False))
    finally:
        connection.close()


if __name__ == "__main__":
    main()

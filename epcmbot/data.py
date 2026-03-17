"""Data loading and validation helpers for EPCM local input tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from epcmbot.schemas import MarketSchemaConfig

SUPPORTED_SUFFIXES = {".csv", ".parquet"}


def load_market_frame(path: str | Path, schema_config: MarketSchemaConfig | None = None) -> pd.DataFrame:
    """Load a local market table and validate the required schema.

    Args:
        path: Local CSV or Parquet path.
        schema_config: Optional schema configuration.

    Returns:
        A validated pandas DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file type or table schema is invalid.
    """

    schema = schema_config or MarketSchemaConfig()
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Market data file not found: {source}")
    if source.suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type: {source.suffix}")

    if source.suffix == ".csv":
        frame = pd.read_csv(source)
    else:
        frame = pd.read_parquet(source)

    missing_columns = [column for column in schema.required_columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    frame = frame.loc[:, list(schema.required_columns)].copy()
    frame[schema.timestamp_column] = pd.to_datetime(frame[schema.timestamp_column], utc=True)

    if frame[schema.timestamp_column].isna().any():
        raise ValueError("Timestamp column contains invalid values.")
    if frame[schema.timestamp_column].duplicated().any():
        raise ValueError("Timestamp column contains duplicates.")
    if schema.enforce_monotonic_time and not frame[schema.timestamp_column].is_monotonic_increasing:
        raise ValueError("Timestamp column must be strictly increasing.")
    if schema.enforce_second_granularity:
        sub_second_mask = frame[schema.timestamp_column].dt.microsecond.ne(0) | frame[
            schema.timestamp_column
        ].dt.nanosecond.ne(0)
        if sub_second_mask.any():
            raise ValueError("Input data must be aligned to whole seconds.")

    numeric_columns = [
        column for column in frame.columns if column not in {schema.timestamp_column, schema.symbol_column}
    ]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[numeric_columns].isna().any().any():
        raise ValueError("Numeric columns contain invalid or missing values.")
    if (frame["bid_price"] <= 0).any() or (frame["ask_price"] <= 0).any():
        raise ValueError("Bid and ask prices must be positive.")
    if (frame["ask_price"] < frame["bid_price"]).any():
        raise ValueError("Ask price must be greater than or equal to bid price.")

    return frame.reset_index(drop=True)

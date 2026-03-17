from pathlib import Path

import pandas as pd
import pytest

from epcmbot.data import load_market_frame


def test_load_market_frame_reads_binance_fixture(fixture_path: Path) -> None:
    frame = load_market_frame(fixture_path)

    assert list(frame.columns) == [
        "timestamp",
        "symbol",
        "bid_price",
        "ask_price",
        "bid_size",
        "ask_size",
        "buy_volume",
        "sell_volume",
        "buy_vwap",
        "sell_vwap",
    ]
    assert frame["timestamp"].is_monotonic_increasing
    assert frame["symbol"].nunique() == 1
    assert len(frame) == 420


def test_load_market_frame_rejects_unsorted_timestamps(tmp_path: Path, fixture_path: Path) -> None:
    frame = pd.read_csv(fixture_path).iloc[[1, 0, 2]].copy()
    broken_path = tmp_path / "unsorted.csv"
    frame.to_csv(broken_path, index=False)

    with pytest.raises(ValueError, match="strictly increasing"):
        load_market_frame(broken_path)

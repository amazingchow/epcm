import zipfile
from datetime import date

import pandas as pd

from epcmbot.binance_dataset import (
    _render_progress_line,
    aggregate_book_ticker,
    aggregate_trades,
    build_daily_zip_url,
    date_range,
    ensure_zip_file,
    format_bytes,
    is_valid_zip,
    merge_book_and_trades,
    read_csv_from_zip,
)


def test_build_daily_zip_url_for_btc() -> None:
    url = build_daily_zip_url("BTCUSDT", "um", "trades", date(2024, 1, 15))
    assert url.endswith("/data/futures/um/daily/trades/BTCUSDT/BTCUSDT-trades-2024-01-15.zip")


def test_date_range_is_inclusive() -> None:
    days = date_range(date(2024, 1, 1), date(2024, 1, 3))
    assert days == [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)]


def test_aggregate_trades_respects_aggressor_side() -> None:
    trades = pd.DataFrame(
        {
            "price": [100.0, 101.0, 99.0],
            "qty": [2.0, 3.0, 1.0],
            "time": [1704067200123, 1704067200456, 1704067200999],
            "is_buyer_maker": [False, True, False],
        }
    )

    aggregated = aggregate_trades(trades)
    row = aggregated.iloc[0]
    assert row["buy_volume"] == 3.0
    assert row["sell_volume"] == 3.0
    assert row["buy_notional"] == 299.0
    assert row["sell_notional"] == 303.0


def test_merge_book_and_trades_produces_epcm_schema() -> None:
    book_raw = pd.DataFrame(
        {
            "best_bid_price": [100.0, 100.2, 100.4],
            "best_bid_qty": [10.0, 11.0, 12.0],
            "best_ask_price": [100.1, 100.3, 100.5],
            "best_ask_qty": [8.0, 9.0, 10.0],
            "event_time": [1704067200000, 1704067201000, 1704067202000],
        }
    )
    book_1s = aggregate_book_ticker(book_raw)

    trades_1s = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([1704067200000, 1704067202000], unit="ms", utc=True),
            "buy_volume": [2.0, 4.0],
            "sell_volume": [1.0, 0.0],
            "buy_vwap": [100.05, 100.45],
            "sell_vwap": [100.00, pd.NA],
        }
    )

    merged = merge_book_and_trades(symbol="BTCUSDT", book_1s=book_1s, trades_1s=trades_1s, max_seconds=3)

    assert list(merged.columns) == [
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
    assert len(merged) == 3
    assert merged["symbol"].unique().tolist() == ["BTCUSDT"]


def test_progress_helpers_are_human_readable() -> None:
    assert format_bytes(1536) == "1.5KB"
    line = _render_progress_line(
        filename="BTCUSDT-trades-2024-01-15.zip",
        downloaded_bytes=5120,
        total_bytes=10240,
        elapsed_seconds=2.0,
    )
    assert "50.00%" in line
    assert "at" in line


def test_ensure_zip_file_recovers_from_corrupted_cache(tmp_path, monkeypatch) -> None:
    broken_zip = tmp_path / "broken.zip"
    broken_zip.write_text("not-a-zip", encoding="utf-8")

    def fake_download(url, destination, *, show_progress, verbose):
        del url, show_progress, verbose
        with zipfile.ZipFile(destination, "w") as archive:
            archive.writestr("sample.csv", "a,b\n1,2\n")
        return destination

    monkeypatch.setattr("epcmbot.binance_dataset.download_to_path", fake_download)

    path, downloaded_new = ensure_zip_file(
        url="https://example.com/sample.zip",
        destination=broken_zip,
        show_progress=False,
        verbose=False,
    )
    assert path == broken_zip
    assert downloaded_new is True
    assert is_valid_zip(path)


def test_read_csv_from_zip_without_extract(tmp_path) -> None:
    zip_path = tmp_path / "sample.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("sample.csv", "a,b,c\n1,2,3\n")

    frame = read_csv_from_zip(zip_path, usecols=["a", "c"])
    assert list(frame.columns) == ["a", "c"]
    assert frame.iloc[0]["a"] == 1

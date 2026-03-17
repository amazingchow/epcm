"""Build EPCM-compatible 1-second datasets from Binance public history."""

from __future__ import annotations

import argparse
import time
import zipfile
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

BINANCE_BASE_URL = "https://data.binance.vision"


@dataclass(slots=True)
class BuildDatasetConfig:
    """Configuration for generating a local 1-second research dataset.

    Attributes:
        symbol: Trading symbol, for example `BTCUSDT`.
        start_date: Inclusive start date in UTC.
        end_date: Inclusive end date in UTC.
        output_path: Final CSV/Parquet output path.
        market: Binance futures market segment (`um` or `cm`).
        cache_dir: Directory used for downloaded raw archives.
        max_seconds: Optional cap on output rows to control file size.
        keep_raw: Whether raw files are kept after build.
    """

    symbol: str
    start_date: date
    end_date: date
    output_path: Path
    market: str = "um"
    cache_dir: Path = Path(".cache/binance")
    max_seconds: int | None = None
    keep_raw: bool = False
    verbose: bool = True
    show_progress: bool = True


def log(message: str, *, enabled: bool = True) -> None:
    """Print a human-readable log line with UTC timestamp."""

    if not enabled:
        return
    timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp} UTC] {message}")


def format_bytes(num_bytes: float) -> str:
    """Render byte count into a compact human-readable string."""

    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(num_bytes)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f}{unit}"
        value /= 1024
    return f"{value:.1f}TB"


def _render_progress_line(
    *,
    filename: str,
    downloaded_bytes: int,
    total_bytes: int | None,
    elapsed_seconds: float,
) -> str:
    """Build a one-line progress message for stdout refresh."""

    elapsed = max(elapsed_seconds, 1e-6)
    speed = downloaded_bytes / elapsed
    if total_bytes and total_bytes > 0:
        ratio = min(downloaded_bytes / total_bytes, 1.0)
        bar_width = 24
        filled = int(bar_width * ratio)
        bar = "#" * filled + "-" * (bar_width - filled)
        return (
            f"Downloading {filename} [{bar}] {ratio * 100:6.2f}% "
            f"{format_bytes(downloaded_bytes)}/{format_bytes(total_bytes)} "
            f"at {format_bytes(speed)}/s"
        )
    return f"Downloading {filename} {format_bytes(downloaded_bytes)} at {format_bytes(speed)}/s"


def build_daily_zip_url(symbol: str, market: str, kind: str, day: date) -> str:
    """Build one Binance daily zip URL for `bookTicker` or `trades`."""

    if kind not in {"bookTicker", "trades"}:
        raise ValueError("kind must be either 'bookTicker' or 'trades'")
    return f"{BINANCE_BASE_URL}/data/futures/{market}/daily/{kind}/{symbol}/{symbol}-{kind}-{day.isoformat()}.zip"


def date_range(start_date: date, end_date: date) -> list[date]:
    """Return inclusive date range."""

    if end_date < start_date:
        raise ValueError("end_date must be greater than or equal to start_date")
    days = (end_date - start_date).days
    return [start_date + timedelta(days=offset) for offset in range(days + 1)]


def download_to_path(url: str, destination: Path, *, show_progress: bool = True, verbose: bool = True) -> Path:
    """Download a URL to destination path."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    log(f"Downloading: {url}", enabled=verbose)
    chunk_size = 1024 * 1024
    with urlopen(url) as response, destination.open("wb") as handle:  # nosec: B310
        header_size = response.headers.get("Content-Length")
        total_bytes = int(header_size) if header_size else None
        downloaded_bytes = 0
        start_time = time.time()
        last_refresh_time = 0.0

        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            handle.write(chunk)
            downloaded_bytes += len(chunk)

            if show_progress:
                now = time.time()
                if now - last_refresh_time >= 0.1:
                    progress_line = _render_progress_line(
                        filename=destination.name,
                        downloaded_bytes=downloaded_bytes,
                        total_bytes=total_bytes,
                        elapsed_seconds=now - start_time,
                    )
                    print(f"\r{progress_line}", end="", flush=True)
                    last_refresh_time = now

        if show_progress:
            final_line = _render_progress_line(
                filename=destination.name,
                downloaded_bytes=downloaded_bytes,
                total_bytes=total_bytes,
                elapsed_seconds=time.time() - start_time,
            )
            print(f"\r{final_line}")
    log(f"Saved: {destination}", enabled=verbose)
    return destination


def is_valid_zip(path: Path) -> bool:
    """Return whether a local file exists and is a valid zip archive."""

    return path.exists() and zipfile.is_zipfile(path)


def ensure_zip_file(
    *,
    url: str,
    destination: Path,
    show_progress: bool,
    verbose: bool,
) -> tuple[Path, bool]:
    """Ensure a valid zip file exists locally.

    Returns:
        Tuple of `(path, downloaded_new)` where `downloaded_new` indicates
        whether this call actually downloaded a new archive.
    """

    if destination.exists():
        if is_valid_zip(destination):
            log(f"Using cached file: {destination}", enabled=verbose)
            return destination, False
        log(f"Detected corrupted cache, re-downloading: {destination}", enabled=verbose)
        destination.unlink(missing_ok=True)

    download_to_path(url, destination, show_progress=show_progress, verbose=verbose)
    if not is_valid_zip(destination):
        destination.unlink(missing_ok=True)
        raise ValueError(f"Downloaded file is not a valid zip archive: {destination}")
    return destination, True


def read_csv_from_zip(zip_path: Path, *, usecols: list[str]) -> pd.DataFrame:
    """Read one CSV file directly from a zip archive without extracting to disk."""

    with zipfile.ZipFile(zip_path) as archive:
        csv_members = [member for member in archive.namelist() if member.endswith(".csv")]
        if not csv_members:
            raise ValueError(f"No CSV found in archive: {zip_path}")
        csv_name = csv_members[0]
        with archive.open(csv_name, "r") as csv_stream:
            return pd.read_csv(csv_stream, usecols=usecols)


def aggregate_book_ticker(book_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw book ticker updates to one row per second."""

    frame = book_df.copy()
    frame["timestamp"] = pd.to_datetime(frame["event_time"], unit="ms", utc=True).dt.floor("s")
    aggregated = (
        frame.sort_values("event_time")
        .groupby("timestamp", as_index=False)
        .last()[["timestamp", "best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty"]]
    )
    return aggregated


def aggregate_trades(trades_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw trades to one row per second with side-specific VWAP."""

    frame = trades_df.copy()
    frame["timestamp"] = pd.to_datetime(frame["time"], unit="ms", utc=True).dt.floor("s")
    frame["buy_qty"] = frame["qty"].where(~frame["is_buyer_maker"], 0.0)
    frame["sell_qty"] = frame["qty"].where(frame["is_buyer_maker"], 0.0)
    frame["buy_notional"] = (frame["price"] * frame["qty"]).where(~frame["is_buyer_maker"], 0.0)
    frame["sell_notional"] = (frame["price"] * frame["qty"]).where(frame["is_buyer_maker"], 0.0)

    aggregated = frame.groupby("timestamp", as_index=False).agg(
        buy_volume=("buy_qty", "sum"),
        sell_volume=("sell_qty", "sum"),
        buy_notional=("buy_notional", "sum"),
        sell_notional=("sell_notional", "sum"),
    )
    return aggregated[["timestamp", "buy_volume", "sell_volume", "buy_notional", "sell_notional"]]


def merge_book_and_trades(
    *,
    symbol: str,
    book_1s: pd.DataFrame,
    trades_1s: pd.DataFrame,
    max_seconds: int | None = None,
) -> pd.DataFrame:
    """Merge aggregated book and trade tables into EPCM schema."""

    if book_1s.empty or trades_1s.empty:
        raise ValueError("book_1s and trades_1s must be non-empty")

    start_time = max(book_1s["timestamp"].min(), trades_1s["timestamp"].min())
    end_time = min(book_1s["timestamp"].max(), trades_1s["timestamp"].max())
    if max_seconds is not None:
        end_time = min(end_time, start_time + timedelta(seconds=max_seconds - 1))

    timeline = pd.DataFrame({"timestamp": pd.date_range(start=start_time, end=end_time, freq="s", tz="UTC")})
    merged = timeline.merge(book_1s, on="timestamp", how="left").merge(trades_1s, on="timestamp", how="left")
    merged[["best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty"]] = merged[
        ["best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty"]
    ].ffill()
    merged[["buy_volume", "sell_volume"]] = merged[["buy_volume", "sell_volume"]].fillna(0.0)

    mid_price = (merged["best_bid_price"] + merged["best_ask_price"]) / 2.0
    merged["buy_vwap"] = merged["buy_vwap"].fillna(mid_price)
    merged["sell_vwap"] = merged["sell_vwap"].fillna(mid_price)

    merged["symbol"] = symbol
    merged = merged.rename(
        columns={
            "best_bid_price": "bid_price",
            "best_bid_qty": "bid_size",
            "best_ask_price": "ask_price",
            "best_ask_qty": "ask_size",
        }
    )

    output = merged[
        [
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
    ].copy()
    output["timestamp"] = output["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return output


def build_dataset(config: BuildDatasetConfig) -> pd.DataFrame:
    """Build an EPCM-compatible 1-second dataset from Binance history."""

    symbol = config.symbol.upper()
    all_books: list[pd.DataFrame] = []
    all_trades: list[pd.DataFrame] = []
    new_downloads: list[Path] = []
    days = date_range(config.start_date, config.end_date)
    log(
        (
            f"Start dataset build: symbol={symbol}, market={config.market}, "
            f"range={config.start_date}..{config.end_date}, days={len(days)}"
        ),
        enabled=config.verbose,
    )

    for index, day in enumerate(days, start=1):
        log(f"[{index}/{len(days)}] Processing {day.isoformat()}", enabled=config.verbose)
        book_url = build_daily_zip_url(symbol, config.market, "bookTicker", day)
        trades_url = build_daily_zip_url(symbol, config.market, "trades", day)

        book_zip = config.cache_dir / f"{symbol}-bookTicker-{day.isoformat()}.zip"
        trades_zip = config.cache_dir / f"{symbol}-trades-{day.isoformat()}.zip"

        _, downloaded_book = ensure_zip_file(
            url=book_url,
            destination=book_zip,
            show_progress=config.show_progress,
            verbose=config.verbose,
        )
        if downloaded_book:
            new_downloads.append(book_zip)

        _, downloaded_trades = ensure_zip_file(
            url=trades_url,
            destination=trades_zip,
            show_progress=config.show_progress,
            verbose=config.verbose,
        )
        if downloaded_trades:
            new_downloads.append(trades_zip)

        # Read directly from zip streams to avoid large temp extraction files.
        book_df = read_csv_from_zip(
            book_zip,
            usecols=["best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty", "event_time"],
        )
        trades_df = read_csv_from_zip(trades_zip, usecols=["price", "qty", "time", "is_buyer_maker"])
        log(
            f"Loaded raw rows: bookTicker={len(book_df)}, trades={len(trades_df)} for {day.isoformat()}",
            enabled=config.verbose,
        )

        all_books.append(aggregate_book_ticker(book_df))
        all_trades.append(aggregate_trades(trades_df))

    log("Merging daily aggregates into a continuous 1-second dataset", enabled=config.verbose)
    book_1s = pd.concat(all_books, ignore_index=True).drop_duplicates(subset=["timestamp"], keep="last")
    trades_1s = pd.concat(all_trades, ignore_index=True).groupby("timestamp", as_index=False).sum(numeric_only=True)
    trades_1s["buy_vwap"] = trades_1s["buy_notional"] / trades_1s["buy_volume"].replace(0.0, pd.NA)
    trades_1s["sell_vwap"] = trades_1s["sell_notional"] / trades_1s["sell_volume"].replace(0.0, pd.NA)
    trades_1s = trades_1s[["timestamp", "buy_volume", "sell_volume", "buy_vwap", "sell_vwap"]]

    output_df = merge_book_and_trades(
        symbol=symbol,
        book_1s=book_1s,
        trades_1s=trades_1s,
        max_seconds=config.max_seconds,
    )

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    if config.output_path.suffix == ".parquet":
        output_df.to_parquet(config.output_path, index=False)
    else:
        output_df.to_csv(config.output_path, index=False)
    log(f"Output saved: {config.output_path} (rows={len(output_df)})", enabled=config.verbose)

    if not config.keep_raw:
        for raw_path in new_downloads:
            if raw_path.exists():
                raw_path.unlink()
                log(f"Removed temporary cache file: {raw_path}", enabled=config.verbose)
    elif new_downloads:
        log(f"Kept {len(new_downloads)} downloaded raw archives under {config.cache_dir}", enabled=config.verbose)

    return output_df


def parse_date(value: str) -> date:
    """Parse ISO date argument."""

    return datetime.strptime(value, "%Y-%m-%d").date()


def build_parser() -> argparse.ArgumentParser:
    """Build command parser for dataset generation."""

    parser = argparse.ArgumentParser(description="Build EPCM-compatible 1-second dataset from Binance raw data.")
    parser.add_argument("--symbol", required=True, help="Trading symbol, for example BTCUSDT")
    parser.add_argument("--start-date", required=True, type=parse_date, help="Start date in YYYY-MM-DD")
    parser.add_argument("--end-date", required=True, type=parse_date, help="End date in YYYY-MM-DD")
    parser.add_argument("--output", required=True, help="Output CSV/Parquet path")
    parser.add_argument("--market", default="um", choices=["um", "cm"], help="Binance futures market segment")
    parser.add_argument("--cache-dir", default=".cache/binance", help="Directory used for raw zip downloads")
    parser.add_argument("--max-seconds", type=int, help="Optional maximum number of seconds kept in output")
    parser.add_argument("--keep-raw", action="store_true", help="Keep downloaded raw zip files")
    parser.add_argument("--quiet", action="store_true", help="Suppress non-critical logs")
    parser.add_argument("--no-progress", action="store_true", help="Disable download progress refresh")
    return parser


def main() -> None:
    """Entry point for automated Binance dataset generation."""

    args = build_parser().parse_args()
    config = BuildDatasetConfig(
        symbol=args.symbol,
        start_date=args.start_date,
        end_date=args.end_date,
        output_path=Path(args.output),
        market=args.market,
        cache_dir=Path(args.cache_dir),
        max_seconds=args.max_seconds,
        keep_raw=args.keep_raw,
        verbose=not args.quiet,
        show_progress=not args.no_progress,
    )
    output = build_dataset(config)
    print(
        f"Built dataset: rows={len(output)}, symbol={config.symbol.upper()}, "
        f"range={config.start_date}..{config.end_date}, output={config.output_path}"
    )


if __name__ == "__main__":
    main()

# Binance Fixture Provenance

- Source: Binance public historical data at `https://data.binance.vision/`
- Market: `ROSEUSDT` USD-M Futures
- Date: `2024-01-15`
- Raw files used:
  - `ROSEUSDT-bookTicker-2024-01-15.zip`
  - `ROSEUSDT-trades-2024-01-15.zip`
- Transformation:
  - Book ticker updates are aggregated to 1-second bars using the last event in each second.
  - Trades are aggregated to 1-second buy/sell volumes and side-specific VWAPs.
  - The committed fixture keeps the first 420 seconds after midnight UTC and matches the local input schema used by `epcmbot.data.load_market_frame`.

import pandas as pd

from epcmbot.backtest import CombinedBacktester, run_maker_backtest, run_taker_backtest
from epcmbot.schemas import BacktestConfig


def _sample_feature_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=5, freq="s", tz="UTC"),
            "bid_price": [100.0, 101.0, 102.0, 99.0, 98.0],
            "ask_price": [101.0, 102.0, 103.0, 100.0, 99.0],
            "buy_volume": [10.0, 8.0, 6.0, 0.0, 0.0],
            "sell_volume": [0.0, 0.0, 2.0, 12.0, 11.0],
            "buy_vwap": [101.0, 102.0, 103.0, 99.5, 98.5],
            "sell_vwap": [100.0, 101.0, 102.0, 99.0, 98.0],
        }
    )


def test_taker_backtest_rebalances_on_signal_changes() -> None:
    frame = _sample_feature_frame()
    predictions = pd.Series([0.5, 0.4, -0.5, -0.4, 0.0])
    config = BacktestConfig(threshold=0.1, notional=100.0, initial_cash=1_000.0, periods_per_year=252)

    result = run_taker_backtest(frame, predictions, config)

    actions = [trade.action for trade in result.trades]
    assert actions == ["open_long", "close_long", "open_short", "close_short"]
    assert result.equity_curve.iloc[-1]["position_side"] == 0


def test_maker_backtest_and_combined_result() -> None:
    frame = _sample_feature_frame()
    predictions = pd.Series([0.5, 0.5, -0.5, -0.5, 0.0])
    config = BacktestConfig(threshold=0.1, notional=100.0, initial_cash=1_000.0, maker_max_order_wait_steps=1)

    taker = run_taker_backtest(frame, predictions, config)
    maker = run_maker_backtest(frame, predictions, config)
    combined = CombinedBacktester().run(taker, maker)

    assert len(maker.equity_curve) == len(frame)
    assert len(combined.equity_curve) == len(frame)
    assert "equity" in combined.equity_curve.columns

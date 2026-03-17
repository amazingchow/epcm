"""Backtesting engines for taker and maker execution."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from epcmbot.schemas import BacktestConfig, BacktestResult, BacktestTrade


@dataclass(slots=True)
class PendingOrder:
    """Represent a resting passive order in the maker simulator."""

    side: int
    price: float
    units: float
    action: str
    wait_steps: int


class TakerBacktester:
    """Simulate a conservative top-of-book taker strategy."""

    def __init__(self, config: BacktestConfig):
        self.config = config

    def run(self, feature_df: pd.DataFrame, predictions: pd.Series) -> BacktestResult:
        """Run the taker backtest on a feature frame and aligned predictions."""

        frame = feature_df[["timestamp", "bid_price", "ask_price"]].copy()
        frame["prediction"] = predictions.to_numpy()
        frame["signal"] = frame["prediction"].apply(self._signal_from_prediction)

        cash = self.config.initial_cash
        inventory_units = 0.0
        position_side = 0
        equity_rows = []
        trades: list[BacktestTrade] = []

        for row in frame.itertuples(index=False):
            desired_side = int(row.signal)
            if desired_side != position_side:
                cash, inventory_units, position_side = self._rebalance_position(
                    row, cash, inventory_units, position_side, desired_side, trades
                )
            equity_rows.append(
                {
                    "timestamp": row.timestamp,
                    "equity": cash + self._mark_inventory(inventory_units, position_side, row.bid_price, row.ask_price),
                    "position_side": position_side,
                    "prediction": row.prediction,
                    "signal": desired_side,
                }
            )

        equity_curve = pd.DataFrame(equity_rows)
        return BacktestResult(
            strategy_name="taker",
            equity_curve=equity_curve,
            trades=trades,
            signal_frame=frame,
        )

    def _rebalance_position(self, row, cash, inventory_units, position_side, desired_side, trades):
        if position_side == 1:
            fee = inventory_units * row.bid_price * self.config.taker_fee_rate
            cash += inventory_units * row.bid_price - fee
            trades.append(
                BacktestTrade(
                    row.timestamp, "taker", "close_long", -1, float(row.bid_price), float(inventory_units), float(fee)
                )
            )
            inventory_units = 0.0
            position_side = 0
        elif position_side == -1:
            fee = abs(inventory_units) * row.ask_price * self.config.taker_fee_rate
            cash -= abs(inventory_units) * row.ask_price + fee
            trades.append(
                BacktestTrade(
                    row.timestamp,
                    "taker",
                    "close_short",
                    1,
                    float(row.ask_price),
                    float(abs(inventory_units)),
                    float(fee),
                )
            )
            inventory_units = 0.0
            position_side = 0

        if desired_side == 1:
            units = self.config.notional / row.ask_price
            fee = self.config.notional * self.config.taker_fee_rate
            cash -= self.config.notional + fee
            inventory_units = units
            position_side = 1
            trades.append(
                BacktestTrade(row.timestamp, "taker", "open_long", 1, float(row.ask_price), float(units), float(fee))
            )
        elif desired_side == -1:
            units = self.config.notional / row.bid_price
            fee = self.config.notional * self.config.taker_fee_rate
            cash += self.config.notional - fee
            inventory_units = -units
            position_side = -1
            trades.append(
                BacktestTrade(row.timestamp, "taker", "open_short", -1, float(row.bid_price), float(units), float(fee))
            )

        return cash, inventory_units, position_side

    def _mark_inventory(self, inventory_units: float, position_side: int, bid_price: float, ask_price: float) -> float:
        if position_side == 1:
            return inventory_units * bid_price
        if position_side == -1:
            return inventory_units * ask_price
        return 0.0

    def _signal_from_prediction(self, prediction: float) -> int:
        if abs(prediction) <= self.config.threshold:
            return 0
        return 1 if prediction > 0 else -1


class MakerBacktester:
    """Simulate a conservative maker strategy with simple passive fill logic."""

    def __init__(self, config: BacktestConfig):
        self.config = config

    def run(self, feature_df: pd.DataFrame, predictions: pd.Series) -> BacktestResult:
        """Run the maker backtest on a feature frame and aligned predictions."""

        frame = feature_df[
            ["timestamp", "bid_price", "ask_price", "buy_volume", "sell_volume", "buy_vwap", "sell_vwap"]
        ].copy()
        frame["prediction"] = predictions.to_numpy()
        frame["signal"] = frame["prediction"].apply(self._signal_from_prediction)

        cash = self.config.initial_cash
        inventory_units = 0.0
        position_side = 0
        pending_order: PendingOrder | None = None
        trades: list[BacktestTrade] = []
        equity_rows = []

        for row in frame.itertuples(index=False):
            if pending_order is not None:
                if self._should_fill_order(pending_order, row):
                    cash, inventory_units, position_side = self._apply_fill(
                        pending_order, row, cash, inventory_units, position_side, trades
                    )
                    pending_order = None
                else:
                    pending_order.wait_steps -= 1
                    if pending_order.wait_steps < 0:
                        pending_order = None

            desired_side = int(row.signal)
            if pending_order is None:
                pending_order = self._place_order(row, desired_side, position_side, inventory_units)

            equity_rows.append(
                {
                    "timestamp": row.timestamp,
                    "equity": cash + self._mark_inventory(inventory_units, position_side, row.bid_price, row.ask_price),
                    "position_side": position_side,
                    "prediction": row.prediction,
                    "signal": desired_side,
                    "has_pending_order": pending_order is not None,
                }
            )

        equity_curve = pd.DataFrame(equity_rows)
        return BacktestResult(
            strategy_name="maker",
            equity_curve=equity_curve,
            trades=trades,
            signal_frame=frame,
        )

    def _place_order(self, row, desired_side: int, position_side: int, inventory_units: float) -> PendingOrder | None:
        if desired_side == position_side:
            return None
        if position_side == 0 and desired_side == 1:
            return PendingOrder(
                1,
                float(row.bid_price),
                self.config.notional / row.bid_price,
                "open_long",
                self.config.maker_max_order_wait_steps,
            )
        if position_side == 0 and desired_side == -1:
            return PendingOrder(
                -1,
                float(row.ask_price),
                self.config.notional / row.ask_price,
                "open_short",
                self.config.maker_max_order_wait_steps,
            )
        if position_side == 1:
            return PendingOrder(
                -1,
                float(row.ask_price),
                float(abs(inventory_units)),
                "close_long",
                self.config.maker_max_order_wait_steps,
            )
        if position_side == -1:
            return PendingOrder(
                1,
                float(row.bid_price),
                float(abs(inventory_units)),
                "close_short",
                self.config.maker_max_order_wait_steps,
            )
        return None

    def _should_fill_order(self, order: PendingOrder, row) -> bool:
        if order.side == 1:
            return (row.sell_volume > 0) and (row.sell_vwap <= order.price or row.bid_price < order.price)
        return (row.buy_volume > 0) and (row.buy_vwap >= order.price or row.ask_price > order.price)

    def _apply_fill(self, order, row, cash, inventory_units, position_side, trades):
        fee = order.units * order.price * self.config.maker_fee_rate
        if order.action == "open_long":
            cash -= order.units * order.price + fee
            inventory_units = order.units
            position_side = 1
        elif order.action == "open_short":
            cash += order.units * order.price - fee
            inventory_units = -order.units
            position_side = -1
        elif order.action == "close_long":
            cash += order.units * order.price - fee
            inventory_units = 0.0
            position_side = 0
        elif order.action == "close_short":
            cash -= order.units * order.price + fee
            inventory_units = 0.0
            position_side = 0

        trades.append(
            BacktestTrade(
                row.timestamp, "maker", order.action, order.side, float(order.price), float(order.units), float(fee)
            )
        )
        return cash, inventory_units, position_side

    def _mark_inventory(self, inventory_units: float, position_side: int, bid_price: float, ask_price: float) -> float:
        if position_side == 1:
            return inventory_units * bid_price
        if position_side == -1:
            return inventory_units * ask_price
        return 0.0

    def _signal_from_prediction(self, prediction: float) -> int:
        if abs(prediction) <= self.config.threshold:
            return 0
        return 1 if prediction > 0 else -1


class CombinedBacktester:
    """Combine taker and maker equity curves using fixed weights."""

    def __init__(self, taker_weight: float = 0.5, maker_weight: float = 0.5):
        self.taker_weight = taker_weight
        self.maker_weight = maker_weight

    def run(self, taker_result: BacktestResult, maker_result: BacktestResult) -> BacktestResult:
        """Combine two aligned backtest results."""

        combined = taker_result.equity_curve[["timestamp", "equity"]].merge(
            maker_result.equity_curve[["timestamp", "equity"]], on="timestamp", suffixes=("_taker", "_maker")
        )
        combined["equity"] = combined["equity_taker"] * self.taker_weight + combined["equity_maker"] * self.maker_weight
        return BacktestResult(
            strategy_name="combined",
            equity_curve=combined[["timestamp", "equity"]],
            trades=taker_result.trades + maker_result.trades,
            signal_frame=combined,
        )


def run_taker_backtest(feature_df: pd.DataFrame, predictions: pd.Series, config: BacktestConfig) -> BacktestResult:
    """Functional wrapper around the taker engine."""

    return TakerBacktester(config).run(feature_df, predictions)


def run_maker_backtest(feature_df: pd.DataFrame, predictions: pd.Series, config: BacktestConfig) -> BacktestResult:
    """Functional wrapper around the maker engine."""

    return MakerBacktester(config).run(feature_df, predictions)

    return MakerBacktester(config).run(feature_df, predictions)
